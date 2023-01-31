from __future__ import annotations

from datetime import datetime
from statistics import median

import numpy as np
from typing import List, Dict, Optional, Union
from pydantic import BaseModel, Field, validator


class DataRecordingModel(BaseModel):
    time: datetime
    value: float


class NodeMetricsModel(BaseModel):
    node_name: str
    arrow_metrics: List[float]
    memory_used: List[DataRecordingModel] = Field(default=[])
    cpu_busy: List[DataRecordingModel] = Field(default=[])
    disk_io_util: List[DataRecordingModel] = Field(default=[])
    network_util: List[DataRecordingModel] = Field(default=[])
    swap_used: List[DataRecordingModel] = Field(default=[])
    paging_vmeff: List[DataRecordingModel] = Field(default=[])

    @staticmethod
    def cap(value: Union[int, float], replace_zero_with: Optional[float] = None):
        new_value = min(100, max(0, value))
        if new_value == 0 and replace_zero_with is not None:
            new_value = replace_zero_with
        return new_value

    @validator("memory_used")
    def normalize_memory_used(cls, memory_used):
        return [DataRecordingModel(time=el.time, value=cls.cap(el.value)) for el in memory_used]

    @validator("cpu_busy")
    def normalize_cpu_busy(cls, cpu_busy):
        return [DataRecordingModel(time=el.time, value=cls.cap(el.value)) for el in cpu_busy]

    @validator("disk_io_util")
    def normalize_disk_io_util(cls, disk_io_util):
        return [DataRecordingModel(time=el.time, value=cls.cap(el.value)) for el in disk_io_util]

    @validator("network_util")
    def normalize_network_util(cls, network_util):
        return [DataRecordingModel(time=el.time, value=cls.cap(el.value)) for el in network_util]

    @validator("swap_used")
    def normalize_swap_used(cls, swap_used):
        return [DataRecordingModel(time=el.time, value=cls.cap(el.value)) for el in swap_used]

    @validator("paging_vmeff")
    def normalize_paging_eff(cls, paging_vmeff):
        # "This field is displayed as zero if no pages have been scanned during the interval of time."
        # Small percentage values are "bad"
        # --> treat zeros like 100%
        return [DataRecordingModel(time=el.time, value=cls.cap(el.value, replace_zero_with=100)) for el in paging_vmeff]

    @classmethod
    def merge(cls, models: List[NodeMetricsModel]) -> NodeMetricsModel:
        node_name: str = models[0].node_name
        metrics_dict: Dict[str, List[DataRecordingModel]] = {}
        for metric, data_list in models[0].dict(exclude={'node_name', 'arrow_metrics'}).items():
            metrics_dict[metric] = metrics_dict.get(metric, []) + data_list
        metrics_dict = {k: sorted(v_list, key=lambda v: v["time"]) for k, v_list in metrics_dict.items()}
        return cls(node_name=node_name,
                   arrow_metrics=np.median(np.array([m.arrow_metrics for m in models]), axis=0).reshape(-1).tolist(),
                   **metrics_dict)


class BaseInformationModel(BaseModel):
    origin_name: str
    framework_name: str
    algorithm_name: str
    dataset_name: str


class GenericWorkloadModel(BaseInformationModel):
    workload_name: str

    node_count: int
    machine_name: str
    runtime: float
    cost: Optional[float]
    energy: Optional[float]
    completed: bool
    timeout: bool
    abandon: bool


class RawWorkloadModel(GenericWorkloadModel):
    node_metrics: Dict[str, NodeMetricsModel]
    configuration: Dict[str, str]
    result: Dict[str, str]

    @staticmethod
    def represents_float(s: str) -> bool:
        try:
            float(s)
            return True
        except ValueError:
            return False

    @staticmethod
    def merge_dicts(dict_list: List[Dict[str, str]]) -> Dict[str, str]:
        all_keys: List[str] = list(set(sum([list(el.keys()) for el in dict_list], [])))
        new_dict: Dict[str, str] = {}
        for key in all_keys:
            elements: List[str] = [dicct.get(key, None) for dicct in dict_list if dicct.get(key, None)]
            if all([RawWorkloadModel.represents_float(e) for e in elements]):
                new_dict[key] = str(median([float(s) for s in elements]))
            else:
                new_dict[key] = elements[0]
        return new_dict

    @classmethod
    def reduce_workloads(cls, workloads: List[RawWorkloadModel]):
        # case: there are some abandoned runs, but not all of them -> solution: focus on not abandoned runs
        if any([w.abandon for w in workloads]) and not all([w.abandon for w in workloads]):
            workloads = [w for w in workloads if not w.abandon]

        # case: there are some timed out runs, but not all of them -> solution: focus on runs with no timeout
        if any([w.timeout for w in workloads]) and not all([w.timeout for w in workloads]):
            workloads = [w for w in workloads if not w.timeout]

        if len(workloads) == 0:
            return None

        if len(workloads) == 1:
            return workloads[0]

        result_dict: dict = workloads[0].dict(
            exclude={'runtime', 'cost', 'energy', 'node_metrics', 'configuration', 'result'})
        result_dict["runtime"] = median([w.runtime for w in workloads])

        node_names: List[str] = list(set(sum([list(w.node_metrics.keys()) for w in workloads], [])))
        node_metrics: Dict[str, NodeMetricsModel] = {}
        for node_name in node_names:
            node_metrics[node_name] = NodeMetricsModel.merge([w.node_metrics.get(node_name)
                                                              for w in workloads if node_name in w.node_metrics])

        configuration: Dict[str, str] = RawWorkloadModel.merge_dicts([w.configuration for w in workloads])
        result: Dict[str, str] = RawWorkloadModel.merge_dicts([w.result for w in workloads])

        return cls(node_metrics=node_metrics, configuration=configuration, result=result, **result_dict)

