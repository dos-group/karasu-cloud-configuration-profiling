from typing import List
import hashlib

from ax import Models
from ax.modelbridge.generation_node import GenerationStep
from ax.modelbridge.generation_strategy import GenerationStrategy
from ax.service.ax_client import AxClient
import numpy as np
from ax.service.utils.instantiation import ObjectiveProperties

from classes.processed_workload import ProcessedWorkloadModel
from optimization.methods.embedder import SearchSpaceRestrictor
from optimization.methods.evaluator import EvaluatorBO


def deterministic_hash(my_string: str):
    """Return a deterministic integer hash for the input string."""
    sha256 = hashlib.sha256()
    sha256.update(my_string.encode('utf-8'))
    return int.from_bytes(sha256.digest(), byteorder='big', signed=False) % (2**32 - 1)


def create_sobol_generation_step(profiled_workloads: List[ProcessedWorkloadModel], min_trials_observed: int, seed: int):
    sobol_cond: bool = 0 <= len([w for w in profiled_workloads if not w.abandon]) < min_trials_observed
    if sobol_cond:
        return GenerationStep(
            model=Models.SOBOL,
            model_kwargs={"seed": seed},
            max_parallelism=min_trials_observed,
            num_trials=min_trials_observed,
            min_trials_observed=min_trials_observed,
            enforce_num_trials=True,
            should_deduplicate=True
        )
    return None


def manually_attach_trials(ax_client: AxClient, workloads: List[ProcessedWorkloadModel], embedder, evaluator):
    for workload in workloads:
        parametrization = embedder.construct(embedder.vectorize(workload))
        _, trial_index = ax_client.attach_trial(parametrization)
        if not workload.abandon:
            ax_client.complete_trial(trial_index=trial_index, raw_data=evaluator(parametrization))
        else:
            ax_client.abandon_trial(trial_index=trial_index, reason="did not complete (timeout / failure)")
    return ax_client


def update_and_refit_model(ax_client: AxClient):
    # ensure ax_client.generation_strategy.model gets assigned
    # this triggers a model-retraining, although we do not really need the trial suggestion
    ax_client.generation_strategy.experiment = ax_client.experiment
    ax_client.generation_strategy._maybe_move_to_next_step()
    ax_client.generation_strategy._fit_or_update_current_model(None)
    return ax_client


def get_moo_objectives(restrictor: SearchSpaceRestrictor, evaluator: EvaluatorBO):
    def threshold_adapter(value: float):
        # The reference point should be set to be slightly worse (10% is reasonable)
        return max(value * 1.1, value + np.amax(np.abs(np.random.normal(0, 0.1, 100000))))

    return {
        "objective_cost": ObjectiveProperties(
            minimize=True,
            # bound: max. theoretical scale-out x max. theoretical unit cost x max runtime
            threshold=threshold_adapter(evaluator.cost_transform(
                restrictor.lower_cost_bound(evaluator.runtime_target)))),
        "objective_energy": ObjectiveProperties(
            minimize=True,
            # worst case, all metrics show the lowest utilization
            threshold=threshold_adapter(evaluator.energy_transform(
                restrictor.lower_energy_bound(evaluator.runtime_target))))
    }


def get_soo_objective(*args, **kwargs):
    return {"objective_cost": ObjectiveProperties(minimize=True)}


def setup_moo_experiment(name: str, gs: GenerationStrategy, restrictor, embedder, evaluator):
    ax_client = AxClient(generation_strategy=gs,
                         verbose_logging=False,
                         enforce_sequential_optimization=True)

    ax_client.create_experiment(
        name=name,
        parameters=embedder.get_search_space_as_list(),
        # must obey to target time
        outcome_constraints=[f"constraint_rt <= {np.log(evaluator.runtime_target)}"],
        objectives=get_moo_objectives(restrictor, evaluator),
        immutable_search_space_and_opt_config=True,
    )
    return ax_client


def setup_soo_experiment(name: str, gs: GenerationStrategy, restrictor, embedder, evaluator):
    ax_client = AxClient(generation_strategy=gs,
                         verbose_logging=False,
                         enforce_sequential_optimization=True)

    ax_client.create_experiment(
        name=name,
        parameters=embedder.get_search_space_as_list(),
        # must obey to target time
        outcome_constraints=[f"constraint_rt <= {np.log(evaluator.runtime_target)}"],
        objectives=get_soo_objective(restrictor, evaluator),
        immutable_search_space_and_opt_config=True,
    )
    return ax_client
