import copy
from typing import List, Tuple
import pandas as pd
import torch.multiprocessing as torch_mp
import os

import numpy as np

from classes.workload_dataset import WorkloadTask
from evaluation.experiment import Experiment, ExperimentConfig, Configurator
from optimization.methods.karasu.optimizer_rgpe import KarasuOptimizerRGPE
from optimization.methods.karasu.selection_strategies import SimilarWorkloadSelectionStrategy0, \
    SimilarWorkloadSelectionStrategy1, SimilarWorkloadSelectionStrategy2, SimilarWorkloadSelectionStrategy3


class SooRGPEStrategiesConfigurator(Configurator):
    def extract_tuples(self, *args, **kwargs) -> List[tuple]:
        if os.path.exists(self.save_file):
            cols = ["percentile", "iteration", "origin_name", "framework_name", "algorithm_name", "dataset_name",
                    "optimizer_strategy", "selection_strategy", "optimizer_strategy_sub", "num_tasks"]
            temp_df: pd.DataFrame = pd.read_csv(self.save_file, usecols=cols)
            temp_df = temp_df[cols]
            return list(set([tuple(my_list) for my_list in temp_df.values.tolist()]))
        else:
            return []

    def filter_tuples(self, all_tuples: List[tuple], existing_tuples: List[tuple]) -> List[tuple]:
        opt_specs_list: List[tuple] = []
        for tup in all_tuples:
            (_, task_obj), iteration, percentile, selection_strategy, (optimizer_class, optimizer_class_sub) = tup
            if (percentile, iteration, task_obj.origin_name, task_obj.framework_name,
                task_obj.algorithm_name, task_obj.dataset_name,
                optimizer_class.__name__, selection_strategy.__class__.__name__,
                optimizer_class_sub, selection_strategy.num_tasks) not in existing_tuples:
                opt_specs_list.append(tup)
        return opt_specs_list

    def finalize_configuration(self, conf_args: tuple) -> Tuple[any, tuple, dict]:
        (_, task_obj), iteration, percentile, selection_strategy, (optimizer_class, optimizer_class_sub) = conf_args

        completed_workloads = [w for w in task_obj.workloads if w.completed]

        rt_target: float = np.percentile([w.runtime for w in completed_workloads], percentile)
        task_obj = WorkloadTask.create(task_obj.workloads, percentile=percentile,
                                       iteration=iteration, runtime_target=rt_target)

        my_selection_strategy = copy.deepcopy(selection_strategy).set_root_scope(task_obj,
                                                                                 optimizer_class_sub)

        my_selection_strategy = my_selection_strategy.set_hetero_lengths()

        workloads_valid = [w for w in completed_workloads if w.runtime <= rt_target]
        best_cost: float = min([w.cost for w in completed_workloads if w.runtime <= rt_target])
        best_energy: float = min([w.energy for w in completed_workloads if w.runtime <= rt_target])

        exp_config: dict = {
            "full_task": copy.deepcopy(task_obj),
            "selection_strategy": my_selection_strategy,
            "exp_config": self.optimizer_config.dict(),
            "num_objectives": 1,
            "num_init": selection_strategy.min_required_profilings(),
            "normalize": True,
            "save_file": self.save_file,
            "base_entry": {
                "#all_candidates": len(task_obj.workloads),
                "#valid_candidates": len(workloads_valid),
                "origin_name": task_obj.origin_name,
                "framework_name": task_obj.framework_name,
                "algorithm_name": task_obj.algorithm_name,
                "dataset_name": task_obj.dataset_name,
                "percentile": percentile,
                "iteration": iteration,
                "runtime_target": rt_target,
                "best_cost": best_cost,
                "best_energy": best_energy,
                "optimizer_strategy": optimizer_class.__name__,
                "optimizer_strategy_sub": optimizer_class_sub,
                "selection_strategy": selection_strategy.__class__.__name__,
                "num_tasks": my_selection_strategy.num_tasks
            }}

        return optimizer_class, (task_obj, rt_target, self.experiment_config.num_profilings), exp_config


if __name__ == '__main__':
    torch_mp.set_sharing_strategy('file_system')
    torch_mp.set_start_method('spawn')

    for num_tasks in [3]:
        for opt_class, opt_name in [
            (KarasuOptimizerRGPE, "CherryPick"),
            (KarasuOptimizerRGPE, "Arrow")
        ]:
            for origin in [
                "scout_multiple"
            ]:
                artifact_source_path: str = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                         "artifacts",
                                                         f"RQ0_{opt_name.lower()}",
                                                         f"{origin}_soo_{opt_name.lower()}.csv")

                strategies = [strategy_cls([artifact_source_path], num_tasks)
                              for strategy_cls in [SimilarWorkloadSelectionStrategy0,
                                                   SimilarWorkloadSelectionStrategy1,
                                                   SimilarWorkloadSelectionStrategy2,
                                                   SimilarWorkloadSelectionStrategy3]]

                experiment: Experiment = Experiment(
                    origin, experiment_config=ExperimentConfig(
                        iterations=list(range(1, 6))), suffix=f"RQ2_hetero_{opt_name.lower()}") \
                    .set_experiment_name(f"{origin}_soo_rgpe_strategies_hetero_{opt_name.lower()}_num_tasks={num_tasks}") \
                    .set_selection_strategies(strategies) \
                    .set_optimization_classes([(opt_class, opt_name)]) \
                    .set_configurator(SooRGPEStrategiesConfigurator)
                experiment.run()
