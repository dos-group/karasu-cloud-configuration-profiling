import ast
import copy
import random
import logging
from collections import OrderedDict
from typing import Tuple, Dict, List, Optional, Union
import numpy as np
import pandas as pd
from scipy.stats import stats
from sklearn.preprocessing import MinMaxScaler

from classes.processed_workload import ProcessedWorkloadModel, DataStatisticsModel
from classes.workload_dataset import WorkloadTask
from optimization.methods.baselines.utils_arrow import get_arrow_metrics
from optimization.methods.embedder import SearchSpaceRestrictor
from optimization.methods.optimizer import OptimizerBO
from optimization.methods.karasu.common import CustomModelListGP, AbstractSelectionStrategy, TaskSelectionError
from optimization.methods.karasu.optimizer_task import KarasuOptimizerTASK
from optimization.methods.optimizer_helpers import deterministic_hash


class SelectionStrategy(AbstractSelectionStrategy):
    def __init__(self, path_to_files: Union[str, List[str]], num_tasks: int):
        super().__init__()
        path_to_file_list: List[str] = path_to_files if isinstance(path_to_files, list) else [path_to_files]
        df_list: List[pd.DataFrame] = []
        for path_to_file in sorted(path_to_file_list):
            df: pd.DataFrame = pd.read_csv(path_to_file)
            # we only need data from KarasuOptimizerTASK
            df = df.loc[df.optimizer_strategy == "KarasuOptimizerTASK", :]
            # we only take those rows with final results
            # - we know that data is always attached in blocks with incrementing profiling_counter. We can exploit that
            # - get indices of all "block starting points"
            index = df[df.profiling_counter == 1].index
            # - then shift by one, to get "block ending points" of previous blocks, except for the first appearance
            index = (index - 1).append(df.tail(1).index)
            df = df.iloc[index[index > 0], :]

            df["profiled_workloads"] = df['profiled_workloads'].map(lambda s: [ProcessedWorkloadModel.parse_raw(o)
                                                                               for o in ast.literal_eval(s)])
            df_list.append(df)

        comb_df = pd.concat(df_list, ignore_index=True)
        logging.warning(f"[{self.__class__.__name__}] "
                        f"Data-Sources: {len(path_to_file_list)}, Support-Models in Pool: {len(comb_df)}")

        self.num_tasks: int = num_tasks

        info_dict: [str, Dict[str, List[Tuple[int, int, float, WorkloadTask]]]] = OrderedDict()
        for _, row in comb_df.iterrows():
            workload_task: WorkloadTask = WorkloadTask.create(row["profiled_workloads"],
                                                              percentile=row["percentile"],
                                                              runtime_target=row["runtime_target"],
                                                              iteration=row["iteration"])

            selector: str = row["optimizer_strategy_sub"]
            inner_dict: Dict[str, List[WorkloadTask]] = info_dict.get(selector, OrderedDict())
            inner_dict[workload_task.identifier] = inner_dict.get(workload_task.identifier, []) + [workload_task]
            info_dict[selector] = inner_dict

        # we now create pandas-series for easier usage in downstream tasks
        self.__info_dict__: Dict[str, Dict[str, pd.Series]] = OrderedDict()
        for k, inner_dict in info_dict.items():
            self.__info_dict__[k] = OrderedDict()
            for kk, vv in inner_dict.items():
                self.__info_dict__[k][kk] = pd.Series(data=vv, name="workload_task")

        self.opt_class: Optional[str] = None

        self.rgpe_kwargs: Optional[dict] = None

        self.prior_task_cache: Optional[Tuple[List[CustomModelListGP], MinMaxScaler, SearchSpaceRestrictor]] = None

    @property
    def info_dict(self) -> Dict[str, pd.Series]:
        return self.__info_dict__[self.opt_class]

    @info_dict.setter
    def info_dict(self, value):
        self.__info_dict__[self.opt_class] = value

    def set_root_scope(self, curr_task: WorkloadTask, opt_class: str):
        self.full_task = curr_task
        self.opt_class = opt_class
        self.__info_dict__ = {opt_class: self.info_dict}
        self.info_dict = self.filter_data(curr_task, self.info_dict)
        return self

    def set_hetero_lengths(self):
        seed_val: int = deterministic_hash(self.full_task.extended_identifier)
        random_instance: random.Random = random.Random(seed_val)

        def adapt_workload_task(target_task: WorkloadTask):
            indices = [i for i, w in enumerate(target_task.workloads) if not w.abandon]
            rand_num = random_instance.choice(list(range(3, len(target_task.workloads) + 1)))
            winner = max(indices[2] + 1, rand_num)
            new_task: WorkloadTask = WorkloadTask.create(target_task.workloads[:winner],
                                                         percentile=target_task.percentile,
                                                         runtime_target=target_task.runtime_target,
                                                         iteration=target_task.iteration)
            return new_task

        for k, inner_dict in self.__info_dict__.items():
            for kk, task_series in inner_dict.items():
                mod_task_series = task_series.apply(adapt_workload_task)
                self.__info_dict__[k][kk] = mod_task_series
        return self

    def set_rgpe_scope(self, rgpe_kwargs):
        self.rgpe_kwargs = copy.deepcopy(rgpe_kwargs)
        self.rgpe_kwargs.pop("selection_strategy", None)
        self.rgpe_kwargs.pop("initial_workloads", None)
        self.full_task = self.rgpe_kwargs.pop("full_task", None)
        self.rgpe_kwargs.pop("save_file", None)  # we do not want to write to file
        self.rgpe_kwargs["num_init"] = 0  # no random steps
        return self

    def get_prior_tasks(self, workload_task: WorkloadTask,
                        ref_workloads: Optional[List[ProcessedWorkloadModel]] = None) \
            -> Tuple[List[CustomModelListGP], MinMaxScaler, SearchSpaceRestrictor]:
        """We are using a cache here to allow precomputation (+ associated actions) + later reusage."""
        if ref_workloads is None:
            return self.prior_task_cache

        candidates: List[Tuple[Optional[float], float, WorkloadTask]] = self.__get_candidates__(workload_task)
        candidates: List[Tuple[float, WorkloadTask]] = [c[1:] for c in candidates][:self.num_tasks]

        self.selected_tasks = copy.deepcopy([tup[1] for tup in candidates])

        if len(list(set([t.extended_identifier for t in self.selected_tasks]))) != self.num_tasks:
            raise TaskSelectionError()

        comb_workloads = sum([copy.deepcopy(tup[1].workloads) for tup in candidates],
                             copy.deepcopy(workload_task.workloads))
        _, root_scaler = get_arrow_metrics(comb_workloads)
        root_restrictor: SearchSpaceRestrictor = SearchSpaceRestrictor.from_workloads(comb_workloads + ref_workloads)

        result_list: List[CustomModelListGP] = []
        for rt_target, cand in candidates:
            optimizer: OptimizerBO = KarasuOptimizerTASK(cand, rt_target, len(cand.workloads),
                                                         root_scaler=root_scaler,
                                                         root_restrictor=root_restrictor,
                                                         ref_task=self.full_task,
                                                         initial_workloads=cand.workloads, **self.rgpe_kwargs)
            optimizer.run()
            result_list.append(optimizer.best_model)
        self.prior_task_cache = (result_list, root_scaler, root_restrictor)
        return result_list, root_scaler, root_restrictor

    def __get_candidates__(self, workload_task: WorkloadTask) -> List[Tuple[Optional[float], float, WorkloadTask]]:
        raise NotImplementedError

    def filter_data(self, curr_task: WorkloadTask, info_dict: Dict[str, pd.Series]):
        new_info_dict: Dict[str, pd.Series] = OrderedDict()

        # depending on selection strategy, we might want to prefilter first
        mod_info_dict = self.filter_data_dict(curr_task, info_dict)

        for identifier, task_series in mod_info_dict.items():
            mod_task_series: pd.Series = self.task_selection_condition(curr_task, task_series)
            if len(mod_task_series):
                new_info_dict[identifier] = mod_task_series

        return new_info_dict

    def filter_data_dict(self, curr_task: WorkloadTask, info_dict: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """Prefilter the data dictionary, in case not all entries are needed."""
        raise NotImplementedError

    def task_selection_condition(self, curr_task: WorkloadTask, task_series: pd.Series):
        """Condition for filtering a DataFrame that includes workload tasks."""
        raise NotImplementedError


class AbstractSameWorkloadSelectionStrategy(SelectionStrategy):
    """Return tasks from the same workload, but different runtime target (percentile) or iteration."""

    def min_required_profilings(self) -> int:
        return 1

    def filter_data_dict(self, curr_task: WorkloadTask, info_dict: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """For this concrete selection strategy, we only consider elements from one specific entry."""
        return {curr_task.identifier: info_dict[curr_task.identifier]}

    def __get_candidates__(self, curr_task: WorkloadTask) -> List[Tuple[Optional[float], float, WorkloadTask]]:
        task_series: pd.Series = self.info_dict[curr_task.identifier]
        # assert that task does not support itself
        assert task_series.apply(lambda t: curr_task.extended_identifier != t.extended_identifier).all(), \
            "Task will support itself!"
        # shuffle pandas-series, so that we output a random order
        indices = list(range(len(task_series)))
        random.Random(curr_task.extended_identifier).shuffle(indices)
        shuffled_task_series: pd.Series = task_series.iloc[indices]
        # now: return the candidates
        # score (here: None), runtime_target, task
        candidates: List[Tuple[Optional[float], float, WorkloadTask]] = [
            (None, t.runtime_target, t) for t in shuffled_task_series
        ]
        return candidates


class AlmostExactSameWorkloadSelectionStrategy(AbstractSameWorkloadSelectionStrategy):

    def task_selection_condition(self, curr_task: WorkloadTask, task_series: pd.Series):
        def get_mask(cand_task: WorkloadTask):
            return curr_task.origin_name == cand_task.origin_name and \
                curr_task.framework_name == cand_task.framework_name and \
                curr_task.algorithm_name == cand_task.algorithm_name and \
                curr_task.dataset_name == cand_task.dataset_name and \
                curr_task.identifier == cand_task.identifier and \
                curr_task.percentile != cand_task.percentile and \
                curr_task.iteration != cand_task.iteration and \
                curr_task.extended_identifier != cand_task.extended_identifier

        mask = task_series.apply(get_mask)
        return task_series[mask].copy()


class AbstractSimilarWorkloadSelectionStrategy(SelectionStrategy):
    """Return tasks from presumably similar workloads, based on metrics."""

    def min_required_profilings(self) -> int:
        return 1

    def filter_data_dict(self, curr_task: WorkloadTask, info_dict: Dict[str, pd.Series]) -> Dict[str, pd.Series]:
        """For reasons of compatibility."""
        return info_dict

    @staticmethod
    def ranking(candidates: List[Tuple[float, int, float, WorkloadTask]]) -> List[Tuple[float, float, WorkloadTask]]:
        df: pd.DataFrame = pd.DataFrame(candidates,
                                        columns=["similarity_score", "num_matches", "runtime_target", "workload_task"])
        df["num_workloads"] = df["workload_task"].apply(lambda t: len([w for w in t.workloads if not w.abandon]))
        # sort by similarity score and number of profiled workloads
        df = df.sort_values(by=['similarity_score', 'num_workloads', 'num_matches'], ascending=[False, False, False])
        return df[["similarity_score", "runtime_target", "workload_task"]].to_records(index=False).tolist()

    @staticmethod
    def get_metric_vector(metrics: Dict[str, DataStatisticsModel]):
        metric_vector = sum([[e.percentile_dict[perc] / 100.0 for perc in [10, 50, 90]] for e in metrics.values()], [])
        return metric_vector

    @staticmethod
    def calculate_corrcoef(a_list: List[float], b_list: List[float]) -> float:
        a_array = np.array(a_list)
        b_array = np.array(b_list)
        corrcoef, _ = stats.pearsonr(a_array, b_array)
        corrcoef = (corrcoef + 1) / 2  # boundaries [-1, 1] -> [0, 1]
        return corrcoef

    @staticmethod
    def calculate_score(w1: ProcessedWorkloadModel, w2: ProcessedWorkloadModel) -> Tuple[float, float, bool]:
        w1_list = AbstractSimilarWorkloadSelectionStrategy.get_metric_vector(w1.metrics)
        w2_list = AbstractSimilarWorkloadSelectionStrategy.get_metric_vector(w2.metrics)
        corrcoef: float = AbstractSimilarWorkloadSelectionStrategy.calculate_corrcoef(w1_list, w2_list)
        log_diff: float = abs(np.log2(w1.node_count) - np.log2(w2.node_count))
        return corrcoef, 1 / (2 ** log_diff), log_diff == 0

    def __get_candidates__(self, curr_task: WorkloadTask) -> List[Tuple[float, float, WorkloadTask]]:
        def compute_similarity_score(cand_task: WorkloadTask) -> Tuple[float, int, float, WorkloadTask]:
            weighted_score: float = 0.5  # uncorrelated
            scores: List[float] = []
            weights: List[float] = []
            matches: List[bool] = []
            for curr_w in [w for w in curr_task.workloads
                           if not w.abandon]:
                for cand_w in [w for w in cand_task.workloads
                               if curr_w.machine_name == w.machine_name and not w.abandon]:
                    score, weight, is_match = self.calculate_score(curr_w, cand_w)
                    scores.append(score)
                    weights.append(weight)
                    matches.append(is_match)
            if len(scores) and len(weights):
                scores_arr: np.ndarray = np.array(scores)
                weights_arr: np.ndarray = np.array(weights) / sum(weights)
                weighted_score = round(float(np.sum(np.multiply(weights_arr, scores_arr))), 2)

            return weighted_score, sum(matches), cand_task.runtime_target, cand_task

        # similarity_score, num_matches, rt_target, task
        candidates: List[Tuple[float, int, float, WorkloadTask]] = []
        for identifier, task_series in self.info_dict.items():
            # assert that task does not support itself
            assert task_series.apply(lambda t: curr_task.extended_identifier != t.extended_identifier).all(), \
                "Task will support itself!"
            # compute weighted similarity score for each candidate task
            candidates += task_series.apply(compute_similarity_score).tolist()

        sorted_candidates: List[Tuple[float, float, WorkloadTask]] = self.ranking(candidates)
        return sorted_candidates


class SimilarWorkloadSelectionStrategy0(AbstractSimilarWorkloadSelectionStrategy):
    """Same framework, algorithm, and dataset."""
    def task_selection_condition(self, curr_task: WorkloadTask, task_series: pd.Series):
        def get_mask(cand_task: WorkloadTask):
            return curr_task.origin_name == cand_task.origin_name and \
                curr_task.framework_name == cand_task.framework_name and \
                curr_task.algorithm_name == cand_task.algorithm_name and \
                curr_task.dataset_name == cand_task.dataset_name and \
                curr_task.identifier == cand_task.identifier and \
                curr_task.percentile != cand_task.percentile and \
                curr_task.iteration != cand_task.iteration and \
                curr_task.extended_identifier != cand_task.extended_identifier

        mask = task_series.apply(get_mask)
        return task_series[mask].copy()


class SimilarWorkloadSelectionStrategy1(AbstractSimilarWorkloadSelectionStrategy):
    """Same framework and algorithm, but unlike dataset."""

    def task_selection_condition(self, curr_task: WorkloadTask, task_series: pd.Series):
        def get_mask(cand_task: WorkloadTask):
            return curr_task.origin_name == cand_task.origin_name and \
                curr_task.framework_name == cand_task.framework_name and \
                curr_task.algorithm_name == cand_task.algorithm_name and \
                curr_task.dataset_name != cand_task.dataset_name and \
                curr_task.identifier != cand_task.identifier and \
                curr_task.extended_identifier != cand_task.extended_identifier

        mask = task_series.apply(get_mask)
        return task_series[mask].copy()


class SimilarWorkloadSelectionStrategy2(AbstractSimilarWorkloadSelectionStrategy):
    """Same framework, but unlike algorithm and dataset."""

    def task_selection_condition(self, curr_task: WorkloadTask, task_series: pd.Series):
        def get_mask(cand_task: WorkloadTask):
            return curr_task.origin_name == cand_task.origin_name and \
                curr_task.framework_name == cand_task.framework_name and \
                curr_task.algorithm_name != cand_task.algorithm_name and \
                curr_task.dataset_name != cand_task.dataset_name and \
                curr_task.identifier != cand_task.identifier and \
                curr_task.extended_identifier != cand_task.extended_identifier

        mask = task_series.apply(get_mask)
        return task_series[mask].copy()


class SimilarWorkloadSelectionStrategy3(AbstractSimilarWorkloadSelectionStrategy):
    """Unlike framework, algorithm, and dataset."""

    def task_selection_condition(self, curr_task: WorkloadTask, task_series: pd.Series):
        def get_mask(cand_task: WorkloadTask):
            return curr_task.origin_name == cand_task.origin_name and \
                curr_task.framework_name != cand_task.framework_name and \
                curr_task.algorithm_name != cand_task.algorithm_name and \
                curr_task.dataset_name != cand_task.dataset_name and \
                curr_task.identifier != cand_task.identifier and \
                curr_task.extended_identifier != cand_task.extended_identifier

        mask = task_series.apply(get_mask)
        return task_series[mask].copy()
