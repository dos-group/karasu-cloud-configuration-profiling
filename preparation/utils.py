import os
from typing import Dict, Tuple, List

import numpy as np

from classes.raw_workload import NodeMetricsModel

root_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
machine_name_map: Dict[str, str] = {
    "c3.large": "C3L",
    "c3.xlarge": "C3XL",
    "c3.2xlarge": "C3XXL",
    "c4.large": "C4L",
    "c4.xlarge": "C4XL",
    "c4.2xlarge": "C4XXL",
    "m3.large": "M3L",
    "m3.xlarge": "M3XL",
    "m3.2xlarge": "M3XXL",
    "m4.large": "M4L",
    "m4.xlarge": "M4XL",
    "m4.2xlarge": "M4XXL",
    "r3.large": "R3L",
    "r3.xlarge": "R3XL",
    "r3.2xlarge": "R3XXL",
    "r4.large": "R4L",
    "r4.xlarge": "R4XL",
    "r4.2xlarge": "R4XXL"
}


def _resolve_costs(name: str, num: int, runtime: float):
    """
    Returns the time-dependent price for an EC2 instance type.
    Source: https://ec2pricing.net (31.01.2023)
    Region: us-east-1
    """
    hourly_rates: Dict[str, float] = {
        "C3L": 0.11, "C3XL": 0.21, "C3XXL": 0.42,
        "C4L": 0.10, "C4XL": 0.20, "C4XXL": 0.40,
        "M3L": 0.13, "M3XL": 0.27, "M3XXL": 0.53,
        "M4L": 0.10, "M4XL": 0.20, "M4XXL": 0.40,
        "R3L": 0.17, "R3XL": 0.33, "R3XXL": 0.67,
        "R4L": 0.13, "R4XL": 0.27, "R4XXL": 0.53
    }
    # onDemand costs
    return num * hourly_rates[name] * (runtime / 3600)


def _machine_name_to_power_characteristics(machine_type: str) -> Tuple[float, float]:
    """
    Returns the static and maximum power usage of an EC2 instance type.
    Source: https://engineering.teads.com/sustainability (31.01.2023)
    Region: us-east-1
    """
    try:
        type_, size = machine_type.split("3" if "3" in machine_type else "4")
        generation = "3" if "3" in machine_type else "4"
    except ValueError:
        raise ValueError(f"Unsupported machine_type {machine_type}.")

    # key: type + generation; value: p_static and p_max
    energy_levels_dict: Dict[str, Tuple[float, float]] = {
        "C3": (4.4, 15.7),
        "C4": (5.1, 18.0),
        "M3": (6.1, 21.3),
        "M4": (4.2, 14.2),
        "R3": (6.7, 22.6),
        "R4": (5.6, 18.6),
    }

    energy_factors: dict = {
        "L": 1, "XL": 2, "XXL": 4
    }

    (p_static, p_max), factor = energy_levels_dict.get(type_ + generation, (None, None)), energy_factors.get(size, None)

    if any([v is None for v in [p_static, p_max, factor]]):
        raise ValueError(f"Unsupported machine_type {machine_type}.")

    return p_static * factor, p_max * factor


def _resolve_energy(machine_name: str, node_metrics: Dict[str, NodeMetricsModel]) -> float:
    """Returns the workloads energy usage in Wh."""
    p_static, p_max = _machine_name_to_power_characteristics(machine_name)
    cpu_utilization_values: List[float] = []  # between 0 and 1
    for node_metric in node_metrics.values():
        for record in node_metric.cpu_busy:
            cpu_utilization_values.append(record.value / 100)
    power_usage_values = p_static + np.array(cpu_utilization_values) * (p_max - p_static)  # linear interpolation
    energy_usage_values = power_usage_values * 5 / 3600  # each record covers 5 seconds
    return float(np.sum(energy_usage_values))
