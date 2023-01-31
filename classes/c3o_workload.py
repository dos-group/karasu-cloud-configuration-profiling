from typing import Optional
import hashlib
from pydantic import BaseModel, Field

from preparation.utils import machine_name_map


class C3OResult(BaseModel):
    runtime: float = Field(..., alias="gross_runtime")
    completed: Optional[bool] = True


class C3OConfiguration(BaseModel):
    slots: Optional[int]
    memory: Optional[int]
    data_size_MB: Optional[int]
    line_length: Optional[int]
    lines: Optional[int]
    p_occurrence: Optional[float]
    features: Optional[int]
    observations: Optional[int]
    k: Optional[int]
    pages: Optional[int]
    links: Optional[int]
    convergence_criterion: Optional[float]
    iterations: Optional[int]


class C3OName(BaseModel):
    workload_name: str
    node_count: int
    machine_name: str
    origin_name: str
    framework_name: str
    algorithm_name: str
    dataset_name: str

    @classmethod
    def parse_name_from_row(cls, algorithm_name: str, row_dict: dict):
        node_count: int = row_dict["instance_count"]
        machine_name: float = row_dict["machine_type"]
        framework_name: str = "spark2.4.4"
        c3o_config: C3OConfiguration = C3OConfiguration(**row_dict)

        cc_dataset_name: str = "+".join([f"{k}={v}" for k, v in c3o_config.dict(exclude={"slots", "memory"}).items()])
        dataset_name: str = hashlib.md5(bytes(cc_dataset_name.encode())).hexdigest()

        machine_name = machine_name_map.get(machine_name, "None")

        return cls(
            workload_name="_".join([str(node_count), machine_name, algorithm_name, framework_name, dataset_name]),
            node_count=node_count,
            machine_name=machine_name,
            origin_name="c3o",
            algorithm_name=algorithm_name,
            framework_name=framework_name,
            dataset_name=dataset_name
        )

