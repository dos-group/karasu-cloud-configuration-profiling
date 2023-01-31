import copy
import logging
import time
from typing import List, Optional, Tuple, Dict
import pandas as pd
import os
import numpy as np
import random

from ax.core import ObservationFeatures
from ax.modelbridge.modelbridge_utils import extract_search_space_digest, extract_outcome_constraints, \
    extract_objective_weights, extract_objective_thresholds
from ax.modelbridge.random import RandomModelBridge
from ax.service.ax_client import AxClient

from classes.processed_workload import ProcessedWorkloadModel
from classes.workload_dataset import WorkloadTask
from optimization.methods.embedder import EmbedderBO, SearchSpaceRestrictor
from optimization.methods.evaluator import EvaluatorBO
from optimization.methods.karasu.common import AbstractSelectionStrategy
from optimization.methods.optimizer_helpers import update_and_refit_model, manually_attach_trials, deterministic_hash


class OptimizerBO:
    logger = logging.getLogger(__name__)

    def __init__(self, task: WorkloadTask, runtime_target: float, profile_num: int, **kwargs):
        self.runtime_target = runtime_target
        self.profile_num = profile_num
        self.profile_counter = 0
        self.profiled_workloads: List[ProcessedWorkloadModel] = []

        self.best_model = None

        self.task = task

        self.exp_config: dict = kwargs.get("exp_config", {})
        self.normalize: bool = kwargs.get("normalize", True)
        self.num_objectives: int = kwargs.get("num_objectives", 1)

        self.seed: int = deterministic_hash(self.task.extended_identifier)
        np.random.seed(self.seed)

        self.num_init = kwargs.get("num_init", 3)
        self.base_entry = kwargs.get("base_entry", {})
        self.save_file = kwargs.get("save_file", None)
        self.optimizer_strategy_sub = self.base_entry.get("optimizer_strategy_sub", None)

        self.dict_list: List[dict] = []

        # they will all be set in the respective subclasses
        self.ax_client: Optional[AxClient] = None
        self.restrictor: Optional[SearchSpaceRestrictor] = None
        self.embedder: Optional[EmbedderBO] = None
        self.evaluator: Optional[EvaluatorBO] = None
        self.selection_strategy: Optional[AbstractSelectionStrategy] = None

    def init(self):
        # TODO: it makes no sense here to use real SOBOL as we do not want to assume similar search spaces
        actually_sobol: bool = False
        random_instance: random.Random = random.Random(self.seed)

        try:
            self.ax_client = update_and_refit_model(self.ax_client)
        except BaseException as err:
            self.logger.debug(err)
        # for some randomly chosen initial workloads, train the model initially
        while len([w for w in self.profiled_workloads if not w.abandon]) < self.num_init:
            assert isinstance(self.ax_client.generation_strategy.model, RandomModelBridge), \
                "Generation strategy for initialization is not random!"

            trial_index: Optional[int] = None
            parametrization: Optional[Dict] = None
            dist: Optional[float] = None

            if actually_sobol:
                parametrization, trial_index = self.ax_client.get_next_trial()
                f_list = self.embedder.reconstruct(parametrization)
                # start search for closest valid candidate in search space
                candidates: Tuple[float, ProcessedWorkloadModel] = [(self.embedder.compute_dist(f_list, w), w)
                                                                    for w in self.task.workloads if
                                                                    not self.already_seen_config(w)]
                dist, workload = sorted(candidates, key=lambda tup: tup[0]).pop(0)
            else:
                workload = random_instance.choice([w for w in self.task.workloads if not self.already_seen_config(w)])

            # end search
            if actually_sobol and (dist > 0 or workload.abandon):
                self.ax_client.abandon_trial(trial_index=trial_index, reason="did not complete (timeout / failure)")
            else:
                if actually_sobol and dist == 0:  # perfect match, the config exists, we complete it
                    self.ax_client.complete_trial(trial_index=trial_index, raw_data=self.evaluator(parametrization))
                else:  # manually attach trial for closest valid candidate, ignore random trial
                    self.ax_client = manually_attach_trials(self.ax_client, [workload], self.embedder, self.evaluator)

            self.profile(workload, optional_properties={
                "generation_strategy": self.ax_client.generation_strategy.model.model.__class__.__name__,
                "actually_sobol": actually_sobol
            })
        self.ax_client = self.setup_optimizer()
        self.logger.info(f"{self.__class__.__name__} has been setup after initial random profiling points.")

    def profile(self, workload: ProcessedWorkloadModel, optional_properties: Optional[dict] = None):
        if optional_properties is None:
            optional_properties = {}

        self.profiled_workloads.append(workload)
        self.profile_counter += 1
        self.dict_list.append({
            **self.base_entry,
            "seed": self.seed,
            "num_init": self.num_init,
            "normalize": self.normalize,
            "num_objectives": self.num_objectives,
            "profiling_counter": self.profile_counter,
            "profiled_workloads": [w.json() for w in self.profiled_workloads],
            "selected_tasks": [t.json(exclude={"workloads"}) for t in self.selection_strategy.selected_tasks]
            if self.selection_strategy is not None else [],
            **optional_properties
        })
        # assert no duplicates
        num_workloads: int = len(set([w.workload_name for w in self.profiled_workloads]))
        num_profilings: int = len(self.profiled_workloads)
        assert num_workloads == num_profilings, "Duplicate workload has been profiled!"

    def already_seen_config(self, workload: ProcessedWorkloadModel):
        return any([workload.workload_name == w.workload_name for w in self.profiled_workloads])

    def setup_optimizer(self, *args, **kwargs) -> AxClient:
        """Requires implementation in respective sub-classes."""
        raise NotImplementedError

    def _apply_updates(self):
        # in case of selection strategy, search space etc. might dynamically change, hence we need some magic
        if self.selection_strategy is not None:
            workload_task: WorkloadTask = WorkloadTask.create(copy.deepcopy(self.profiled_workloads),
                                                              percentile=self.selection_strategy.full_task.percentile,
                                                              iteration=self.selection_strategy.full_task.iteration,
                                                              runtime_target=self.runtime_target)
            _, _, root_restrictor = self.selection_strategy.get_prior_tasks(workload_task, self.task.workloads)
            # re-init search space and experiment, based on new boundaries
            self.ax_client = self.setup_optimizer(root_restrictor=root_restrictor)
        self.ax_client = update_and_refit_model(self.ax_client)
        self.logger.info(f"{self.__class__.__name__} has been setup considering prospective new search-space.")

    def run(self, lock=None):
        while self.profile_counter < self.profile_num and self.profile_counter < len(self.task.workloads):
            self._run()

        df: pd.DataFrame = pd.DataFrame(self.dict_list)
        if self.save_file is not None and lock is not None:
            with lock:
                write_header: bool = not os.path.exists(self.save_file)
                df.to_csv(self.save_file, mode="a", index=False, header=write_header)
        self._apply_updates()
        self.best_model = copy.deepcopy(self.ax_client.generation_strategy.model.model.surrogate.model)

    def _run(self):
        self._apply_updates()

        assert not isinstance(self.ax_client.generation_strategy.model, RandomModelBridge), \
            "Generation strategy has not transitioned!"

        start_eval_time = time.time()
        # need to deepcopy ax_client, so it doesn't change underlying parameter bounds
        ax_client_copy = copy.deepcopy(self.ax_client)

        model_bridge = ax_client_copy.generation_strategy.model
        transformed_gen_args = model_bridge._get_transformed_gen_args(
            search_space=ax_client_copy.experiment.search_space,
        )
        search_space_digest = extract_search_space_digest(
            search_space=transformed_gen_args.search_space,
            param_names=model_bridge.parameters,
        )
        objective_weights = extract_objective_weights(
            objective=ax_client_copy.experiment.optimization_config.objective,
            outcomes=model_bridge.outcomes,
        )
        objective_thresholds = None
        if hasattr(ax_client_copy.experiment.optimization_config, "objective_thresholds"):
            objective_thresholds = extract_objective_thresholds(
                objective_thresholds=ax_client_copy.experiment.optimization_config.objective_thresholds,
                objective=ax_client_copy.experiment.optimization_config.objective,
                outcomes=model_bridge.outcomes
            )
        outcome_constraints = extract_outcome_constraints(
            outcome_constraints=ax_client_copy.experiment.optimization_config.outcome_constraints,
            outcomes=model_bridge.outcomes
        )

        # evaluate list of valid candidates. Exclude those which we already inspected
        rest_features, rest_workloads = zip(*[(self.embedder.vectorize(w), w)
                                              for w in self.task.workloads if not self.already_seen_config(w)])
        # assert unique encoding for each rest workload
        num_rest_encodings: int = len([list(x) for x in set(tuple(x) for x in list(rest_features))])
        num_rest_workloads: int = len(list(rest_workloads))
        assert num_rest_encodings == num_rest_workloads, "Rest Workloads are not uniquely encoded!"

        observation_features = [ObservationFeatures(self.embedder.construct(rf)) for rf in list(rest_features)]
        # due to a current "bug" in implementation, only one value is returned, so input each observation individually
        acq_options = copy.deepcopy(model_bridge.model.acquisition_options)
        acqf_values = [
            model_bridge.evaluate_acquisition_function(
                # Each `ObservationFeatures` below represents one point in experiment (untransformed) search space:
                observation_features=[observation_feature],
                search_space_digest=search_space_digest,
                objective_weights=objective_weights,
                objective_thresholds=objective_thresholds,
                outcome_constraints=outcome_constraints,
                acq_options=acq_options
            )
            for observation_feature in observation_features
        ]
        acqf_values = sum([[v] if isinstance(v, float) else v for v in acqf_values], [])
        # determine max acq_value
        max_value = max(acqf_values)
        # get index of max value. In case there are multiple, choice randomly one from them
        max_index = random.choice([idx for idx, val in enumerate(acqf_values) if val == max_value])
        # get associated observation / experiment / trial
        next_observation = observation_features[max_index]
        next_experiment = next_observation.parameters

        # get workload associated with encoding (features)
        f_list = self.embedder.reconstruct(next_experiment)
        workload = next((w for w in self.task.workloads if self.embedder.vectorize(w) == f_list))
        # add new trial to ax experiment, according to observation with highest acq_value (expected improvement)
        self.ax_client = manually_attach_trials(self.ax_client, [workload], self.embedder, self.evaluator)
        # actually profile this configuration, i.e. add it to list of profiled workloads
        self.profile(workload, optional_properties={
            "acqf_value": max_value,
            "acqf_class": self.ax_client.generation_strategy._curr.model_kwargs["botorch_acqf_class"].__name__,
            "generation_strategy": self.ax_client.generation_strategy.model.model.__class__.__name__,
            "fit_time": self.ax_client.generation_strategy.model.fit_time,
            "predict_time": time.time() - start_eval_time
        })
