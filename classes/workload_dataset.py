from __future__ import annotations

from typing import List, Dict, Tuple, Optional
from pydantic import BaseModel

from classes.processed_workload import ProcessedWorkloadModel
from classes.raw_workload import BaseInformationModel
from preparation.loader import load_data


class WorkloadTask(BaseInformationModel):
    workloads: List[ProcessedWorkloadModel]
    percentile: Optional[int] = None
    iteration: Optional[int] = None
    runtime_target: Optional[float] = None

    @property
    def identifier(self):
        return f"workloadtask(origin={self.origin_name}, framework={self.framework_name}, " \
               f"algorithm={self.algorithm_name}, dataset={self.dataset_name})"

    @property
    def extended_identifier(self):
        assert all([getattr(self, k) is not None for k in ["percentile", "iteration", "runtime_target"]]),\
            "Extended Identifier can not be generated!"

        extension: str = ", ".join([f"{k}={getattr(self, k)}" for k in ["percentile", "iteration", "runtime_target"]])
        return f"{self.identifier}({extension})"

    @classmethod
    def create(cls, workloads: List[ProcessedWorkloadModel], percentile: Optional[int] = None,
               iteration: Optional[int] = None, runtime_target: Optional[float] = None):
        return cls(workloads=workloads,
                   origin_name=workloads[0].origin_name,
                   framework_name=workloads[0].framework_name,
                   algorithm_name=workloads[0].algorithm_name,
                   dataset_name=workloads[0].dataset_name,
                   percentile=percentile,
                   iteration=iteration,
                   runtime_target=runtime_target)


class WorkloadDataset(BaseModel):
    workloads: List[ProcessedWorkloadModel]
    workload_tasks: Dict[Tuple[str, str, str, str], WorkloadTask]

    @classmethod
    def create_dataset(cls, origin: str, **kwargs):
        all_workloads: List[ProcessedWorkloadModel] = load_data(origin, **kwargs)

        def filter_dataset(o_name: str, f_name: str, alg_name: str, data_name: str):
            return [w for w in all_workloads
                    if w.origin_name == o_name
                    and w.framework_name == f_name
                    and w.algorithm_name == alg_name
                    and w.dataset_name == data_name]

        workload_tasks: Dict[Tuple[str, str, str], WorkloadTask] = {}
        for tup in list(
                set([(w.origin_name, w.framework_name, w.algorithm_name, w.dataset_name) for w in all_workloads])):
            filtered_workloads = filter_dataset(*tup)
            if len(filtered_workloads) and sum([w.completed for w in filtered_workloads]) >= 3:
                task = WorkloadTask.create(filtered_workloads)
                workload_tasks[tup] = task

        remaining_workloads = sum([t.workloads for t in workload_tasks.values()], [])
        print("all workloads:", len(remaining_workloads))
        all_machines: List[str] = list(set([w.machine_name for w in remaining_workloads]))
        print("all machines:", len(all_machines))
        print("distinct workloads:", len(workload_tasks))

        return cls(workload_tasks=workload_tasks,
                   workloads=remaining_workloads)
