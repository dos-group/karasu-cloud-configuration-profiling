import time
from typing import List, Tuple
import os
from pathlib import Path
import tqdm
import pandas as pd
from multiprocessing import Pool
from datetime import datetime
import math

from classes.c3o_workload import C3OConfiguration, C3OResult, C3OName
from classes.processed_workload import ProcessedWorkloadModel
from classes.raw_workload import RawWorkloadModel, NodeMetricsModel, DataRecordingModel
from preparation.processor import process_workload
from preparation.utils import root_dir, _resolve_energy, _resolve_costs


def _fake_node_metrics(runtime: float, node_id: int):
    """
    C3O dataset has no node metrics, but we need to have 'something' for downstream processes.
    This would only lead to problems for multi-objective optimization (which we do not use C3O for).
    In case of arrow metrics, Arrow will simply "ignore" these metrics during learning (as they are not predictive).
    """
    datelist = pd.date_range(datetime(1970, 1, 1, 1, 1), freq="5S", periods=int(math.ceil(runtime / 5))).tolist()

    return NodeMetricsModel(**{
        "node_name": f"node{node_id + 1:02d}",
        "cpu_busy": [DataRecordingModel(time=t, value=0) for t in datelist],
        "memory_used": [DataRecordingModel(time=t, value=0) for t in datelist],
        "disk_io_util": [DataRecordingModel(time=t, value=0) for t in datelist],
        "network_util": [DataRecordingModel(time=t, value=0) for t in datelist],
        "swap_used": [DataRecordingModel(time=t, value=0) for t in datelist],
        "paging_vmeff": [DataRecordingModel(time=t, value=0) for t in datelist],
        "arrow_metrics": [0] * 6  # there are six arrow metrics which we need to fake
    })


def _load_raw_workload(path_to_file: str) -> List[RawWorkloadModel]:
    raw_workloads: List[RawWorkloadModel] = []
    # load data
    algorithm_name = Path(path_to_file).stem
    df: pd.DataFrame = pd.read_csv(path_to_file, sep="\t")
    all_cols_except_runtime = [col for col in list(df.columns) if col != "gross_runtime"]
    df = df.groupby(all_cols_except_runtime, as_index=False).median()
    for row_dict in df.to_dict(orient="records"):
        c3o_config, c3o_result = C3OConfiguration(**row_dict), C3OResult(**row_dict)
        name_model: C3OName = C3OName.parse_name_from_row(algorithm_name, row_dict)

        result_dict: dict = {
            **name_model.dict(),
            "node_metrics": {f"node{i + 1:02d}": _fake_node_metrics(c3o_result.runtime, i) for i in range(name_model.node_count)},
            "configuration": c3o_config.dict(exclude_none=True),
            "result": c3o_result.dict(),
            "runtime": c3o_result.runtime,
            "completed": c3o_result.completed,
            "timeout": False,
            "abandon": False
        }

        workload: RawWorkloadModel = RawWorkloadModel(**result_dict)
        raw_workloads.append(workload)
    return raw_workloads


def _load_processed_workload(tup: Tuple[str]) -> List[ProcessedWorkloadModel]:
    path_to_file: str = tup[0]
    raw_workloads: List[RawWorkloadModel] = _load_raw_workload(path_to_file)

    processed_workloads: List[ProcessedWorkloadModel] = []
    for raw_workload in raw_workloads:
        raw_workload.cost = _resolve_costs(raw_workload.machine_name, raw_workload.node_count, raw_workload.runtime)
        raw_workload.energy = _resolve_energy(raw_workload.machine_name, raw_workload.node_metrics)
        processed_workloads.append(process_workload(raw_workload))
    return processed_workloads


def load_c3o(dataset_name: str, **kwargs) -> List[ProcessedWorkloadModel]:
    verbose: bool = kwargs.get("verbose", False)
    max_parallel: int = kwargs.get("max_parallel", None)
    target_dir: str = os.path.join(root_dir, "data", dataset_name)

    args_list: List[Tuple[str]] = []
    for entry in list(os.listdir(target_dir)):
        # skip irrelevant files
        if not entry.endswith(".tsv"):
            continue
        args_list.append((os.path.join(target_dir, entry),))

    if verbose:
        print("#" * 5, f"[{dataset_name}] Number of files: {len(args_list)}", "#" * 5)

    workloads: List[ProcessedWorkloadModel] = []
    with Pool(processes=max_parallel) as p:
        start = time.time()
        list_in_list = list(tqdm.tqdm(p.imap_unordered(_load_processed_workload, args_list), total=len(args_list)))
        for llist in list_in_list:
            workloads += llist
        workloads = [w for w in workloads if w is not None]
        print(f"Time it took to load data (#workloads={len(workloads)}): {time.time() - start:.2f}s")

    return workloads
