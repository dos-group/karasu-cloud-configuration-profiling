import os
import warnings
from typing import List, Optional, Tuple, Type

import itertools
from pydantic import BaseModel, conlist
import logging

# silence warnings, e.g. from sklearn
warnings.filterwarnings("ignore")

import torch
import torch.multiprocessing as torch_mp
import concurrent.futures
import tqdm

from optimization.methods.karasu.common import RankingWeightsError, TaskSelectionError
from optimization.methods.karasu.selection_strategies import SelectionStrategy
from optimization.methods.optimizer import OptimizerBO

torch.set_default_dtype(torch.float64)

from classes.workload_dataset import WorkloadDataset
from logging_utils import init_logging


class DatasetConfig(BaseModel):
    max_parallel: int = 8
    verbose: bool = True
    overwrite: bool = False


class ExperimentConfig(BaseModel):
    percentiles: conlist(int, min_items=1, unique_items=True) = [10, 30, 50, 70, 90]
    iterations: conlist(int, min_items=1, unique_items=True) = list(range(1, 11))
    num_profilings: int = 20
    num_initial_random_points: int = 3


class OptimizationConfig(BaseModel):
    model_kwargs: dict = {
        "fit_out_of_design": True,
        "torch_dtype": torch.double,
        "torch_device": torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    }
    acquisition_options: dict = {
        "cache_root": False
    }


class Configurator:
    def __init__(self, experiment_config: ExperimentConfig, optimization_config: OptimizationConfig, save_file: str):
        self.experiment_config: ExperimentConfig = experiment_config
        self.optimizer_config: OptimizationConfig = optimization_config
        self.save_file: str = save_file

    def extract_tuples(self, *args, **kwargs) -> List[tuple]:
        raise NotImplementedError

    def filter_tuples(self, all_tuples: List[tuple], existing_tuples: List[tuple]) -> List[tuple]:
        raise NotImplementedError

    def finalize_configuration(self, conf_args: tuple) -> Tuple[any, tuple, dict]:
        raise NotImplementedError


class Experiment:
    def __init__(self, origin: str,
                 dataset_config: DatasetConfig = DatasetConfig(),
                 experiment_config: ExperimentConfig = ExperimentConfig(),
                 optimization_config: OptimizationConfig = OptimizationConfig(),
                 log_level: str = "INFO", suffix: str = ""):

        self.dataset: WorkloadDataset = WorkloadDataset.create_dataset(origin, **dataset_config.dict())
        self.dataset_config: DatasetConfig = dataset_config
        self.experiment_config: ExperimentConfig = experiment_config
        self.optimizer_config: OptimizationConfig = optimization_config
        self.log_level: str = log_level

        self.root_dir: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts", suffix)

        try:
            os.makedirs(self.root_dir)
        except:
            pass

        self.log_file: Optional[str] = None
        self.save_file: Optional[str] = None

        self.experiment_name: Optional[str] = None
        self.selection_strategies: List[Optional[SelectionStrategy]] = [None]
        self.optimization_classes: List[Tuple[Optional[OptimizerBO], Optional[str]]] = [(None, None)]
        self.configurator: Optional[Configurator] = None

    def set_experiment_name(self, exp_name: str):
        self.experiment_name = exp_name
        self.log_file = os.path.join(self.root_dir, f"{self.experiment_name}.log")
        self.save_file = os.path.join(self.root_dir, f"{self.experiment_name}.csv")
        return self

    def set_selection_strategies(self, selection_strategies: List[SelectionStrategy]):
        self.selection_strategies = selection_strategies if len(selection_strategies) else [None]
        return self

    def set_optimization_classes(self, optimization_classes: List[Tuple[OptimizerBO, str]]):
        self.optimization_classes = optimization_classes if len(optimization_classes) else [(None, None)]
        return self

    def set_configurator(self, configurator_class: Type[Configurator]):
        self.configurator = configurator_class(self.experiment_config, self.optimizer_config, self.save_file)
        return self

    def run(self):
        init_logging(self.log_level, self.log_file)

        logging.warning(f"Experiment config: {self.experiment_config}")
        logging.warning(f"Optimizer config: {self.optimizer_config}")

        existing_tuples: List[tuple] = self.configurator.extract_tuples()
        logging.warning(f"Number of existing tuples: {len(existing_tuples)}")

        all_tuples = list(itertools.product(
            sorted(self.dataset.workload_tasks.items(), key=lambda t: t[0]),
            self.experiment_config.iterations,
            self.experiment_config.percentiles,
            self.selection_strategies,
            self.optimization_classes
        ))

        opt_specs_list: List[tuple] = self.configurator.filter_tuples(all_tuples, existing_tuples)
        if len(opt_specs_list):
            with torch_mp.Manager() as man:
                lock = man.Lock()

                torch.set_num_threads(1)
                pbar = tqdm.tqdm(total=len(opt_specs_list))
                new_opt_spec_list = [(lock, self.configurator) + opt_specs for
                                     opt_specs in opt_specs_list]
                with torch_mp.get_context('spawn').Pool(self.dataset_config.max_parallel,
                                                        initializer=self.pool_init) as pool:
                    for _ in pool.imap_unordered(self.run_optimizer, new_opt_spec_list):
                        pbar.update(1)

    @staticmethod
    def pool_init():
        torch.set_num_threads(1)
        torch.manual_seed(os.getpid())

    @staticmethod
    def run_optimizer(args):
        return concurrent.futures.ThreadPoolExecutor().submit(Experiment.run_optimizer_internal, args).result()

    @staticmethod
    def run_optimizer_internal(args):
        lock, configurator = args[0], args[1]
        opt_class, opt_args, opt_kwargs = configurator.finalize_configuration(args[2:])

        try:
            optimizer = opt_class(*opt_args, **opt_kwargs)
            optimizer.run(lock)
        except Exception as err:
            logging.error(f"Error: {err}")
            if not isinstance(err, (RankingWeightsError, TaskSelectionError)):
                raise err
        return None
