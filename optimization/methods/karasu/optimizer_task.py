import copy
from typing import List, Optional
from ax import Models
from ax.modelbridge.generation_node import GenerationStep
from ax.modelbridge.generation_strategy import GenerationStrategy
from ax.modelbridge.registry import Cont_X_trans, Y_trans
from gpytorch.mlls import SumMarginalLogLikelihood
from sklearn.preprocessing import MinMaxScaler

from classes.processed_workload import ProcessedWorkloadModel
from classes.workload_dataset import WorkloadTask
from optimization.methods.embedder import EmbedderBO, CherryPickEmbedderBO, ArrowEmbedderBO, SearchSpaceRestrictor
from optimization.methods.evaluator import EvaluatorBO
from optimization.methods.karasu.models import task_resolver
from optimization.methods.optimizer import OptimizerBO
from optimization.methods.optimizer_helpers import setup_moo_experiment, manually_attach_trials, \
    create_sobol_generation_step, setup_soo_experiment
from optimization.methods.karasu.common import CustomSurrogate


class KarasuOptimizerTASK(OptimizerBO):

    def __init__(self, task: WorkloadTask, rt_target: float, num_profilings: int, **kwargs):
        super().__init__(task, rt_target, num_profilings, **kwargs)

        self.opt_task_setup_kwargs: dict = {key: kwargs.get(key, None) for key in ["root_restrictor", "root_scaler"]}

        initial_workloads: List[ProcessedWorkloadModel] = kwargs.get("initial_workloads", [])

        self.ax_client = self.setup_optimizer()
        self.logger.info(f"{self.__class__.__name__} has been setup for the first time.")

        if len(initial_workloads):
            for workload in initial_workloads:
                if not self.already_seen_config(workload):
                    self.profile(workload, optional_properties={"generation_strategy": "Historical"})
            self.ax_client = self.setup_optimizer()
            self.logger.info(f"{self.__class__.__name__} has been setup after attaching historical profiling points.")

        # will do nothing if at least self.num_init workloads have actually been attached in the previous step
        self.init()

    def setup_optimizer(self, *args, **kwargs):
        return self.__setup_optimizer__(**self.opt_task_setup_kwargs)

    def __setup_optimizer__(self,
                            root_restrictor: Optional[SearchSpaceRestrictor] = None,
                            root_scaler: Optional[MinMaxScaler] = None):
        """Create generation strategies and the experiment (e.g. search space, objectives, boundaries, etc.)"""

        task_class, acqf_class, opt_type = task_resolver[self.num_objectives]

        # restrictor, vectorizer, and evaluator
        embedder_class = ArrowEmbedderBO if self.optimizer_strategy_sub == "Arrow" else CherryPickEmbedderBO
        self.restrictor: SearchSpaceRestrictor = root_restrictor or SearchSpaceRestrictor.from_workloads(
            self.task.workloads)
        self.embedder: EmbedderBO = embedder_class(self.restrictor)
        self.evaluator: EvaluatorBO = EvaluatorBO(self.runtime_target, self.task.workloads, self.embedder, opt_type)

        transforms = Cont_X_trans if self.normalize else Cont_X_trans + Y_trans
        # setup experiment, get initial starting points
        gen_stra: GenerationStrategy = GenerationStrategy(
            steps=[gs for gs in [
                # quasi-random generation of initial points
                create_sobol_generation_step(self.profiled_workloads, self.num_init, self.seed),
                GenerationStep(
                    model=Models.BOTORCH_MODULAR if opt_type == "SOO" else Models.MOO_MODULAR,
                    num_trials=-1,
                    enforce_num_trials=True,
                    max_parallelism=1,  # sequential evaluation
                    model_gen_kwargs=self.exp_config.get("model_gen_kwargs", None),
                    model_kwargs={
                        **self.exp_config.get("model_kwargs", {}),
                        "transforms": transforms,
                        # Wrap MOOModel with CustomSurrogate
                        "surrogate": CustomSurrogate(botorch_model_class=task_class,
                                                     model_options={
                                                         "normalize": self.normalize,
                                                         "opt_class": self.optimizer_strategy_sub,
                                                         # this is an important ref-link! DO NOT REMOVE
                                                         "profiled_workloads": self.profiled_workloads,
                                                         "root_scaler": root_scaler
                                                     },
                                                     mll_class=SumMarginalLogLikelihood),
                        # MC-based batch Noisy Expected (HyperVolume) Improvement
                        "botorch_acqf_class": acqf_class,
                        "acquisition_options": self.exp_config.get("acquisition_options", None)
                    }
                ),
            ] if gs is not None]
        )

        if opt_type == "SOO":
            exp_name: str = "karasu_experiment_soo"
            self.ax_client = setup_soo_experiment(exp_name, gen_stra, self.restrictor, self.embedder, self.evaluator)
        else:
            exp_name: str = "karasu_experiment_moo"
            self.ax_client = setup_moo_experiment(exp_name, gen_stra, self.restrictor, self.embedder, self.evaluator)

        for workload in self.profiled_workloads:
            self.ax_client = manually_attach_trials(self.ax_client, [workload], self.embedder, self.evaluator)

        return self.ax_client
