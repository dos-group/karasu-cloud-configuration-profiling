import copy
import inspect
from typing import Tuple, List, Any, Union

import numpy as np
from ax import SearchSpace, Parameter
from ax.core.parameter import PARAMETER_PYTHON_TYPE_MAP, FixedParameter, ChoiceParameter, RangeParameter, \
    _get_parameter_type

from classes.processed_workload import ProcessedWorkloadModel
from optimization.machine_types import aws_machine_specs
from preparation.utils import _resolve_costs, _machine_name_to_power_characteristics


class SearchSpaceRestrictor:
    def __init__(self, node_counts: List[int], machine_names: List[str]):
        self.node_counts: List[int] = list(sorted(list(set(node_counts))))
        self.machine_names: List[str] = list(sorted(list(set(machine_names))))

    @staticmethod
    def from_workloads(workloads: List[ProcessedWorkloadModel]):
        node_counts: List[int] = [w.node_count for w in workloads]
        machine_names: List[str] = [w.machine_name for w in workloads]
        return SearchSpaceRestrictor(node_counts=node_counts, machine_names=machine_names)

    def lower_cost_bound(self, runtime: float):
        max_node_count: int = max(self.node_counts)
        machine_price_tuples: List[Tuple[str, float]] = [(machine_name,
                                                          _resolve_costs(machine_name, 1, 1))
                                                         for machine_name in self.machine_names]
        max_machine, _ = sorted(machine_price_tuples, key=lambda tup: tup[-1], reverse=True).pop(0)
        cost: float = _resolve_costs(max_machine, max_node_count, runtime)
        return ProcessedWorkloadModel.construct(cost=cost, runtime=runtime)

    def lower_energy_bound(self, runtime: float):
        machine_energy_tuples: List[Tuple[str, float]] = [(machine_name,
                                                           _machine_name_to_power_characteristics(machine_name)[-1])
                                                          for machine_name in self.machine_names]
        max_machine, _ = sorted(machine_energy_tuples, key=lambda tup: tup[-1], reverse=True).pop(0)
        _, p_max = _machine_name_to_power_characteristics(max_machine)
        energy: float = p_max * runtime / 3600
        return ProcessedWorkloadModel.construct(energy=energy, runtime=runtime)


class EmbedderBO:
    def __init__(self, restrictor: SearchSpaceRestrictor):
        self.spec_classes: List[Tuple[str, Any]] = [("NodeCount", None)] + list(inspect.getmembers(aws_machine_specs,
                                                                                                   inspect.isclass))
        self.parameters: List[Parameter] = []
        self.restrictor: SearchSpaceRestrictor = restrictor

    def get_parameters(self):
        parameters: List[Union[ChoiceParameter, FixedParameter, RangeParameter]] = []
        for idx, (_, clazz) in enumerate(self.spec_classes):
            parameter: Union[ChoiceParameter, FixedParameter]
            if idx == 0:
                if len(self.restrictor.node_counts) == 1:
                    parameter = FixedParameter(name=f"x{idx}",
                                               parameter_type=_get_parameter_type(int),
                                               value=self.restrictor.node_counts[0])
                else:
                    parameter = ChoiceParameter(name=f"x{idx}",
                                                parameter_type=_get_parameter_type(int),
                                                values=self.restrictor.node_counts,
                                                sort_values=False,
                                                is_ordered=True)
            else:
                val_candidates: List[Any] = [v for k, v in clazz.__dict__.items() if k in self.restrictor.machine_names]
                search_candidates: List[Any] = [c for c in clazz.__dict__.get("ORDER") if c in val_candidates]
                if len(search_candidates) == 1:
                    parameter = FixedParameter(name=f"x{idx}",
                                               parameter_type=_get_parameter_type(type(search_candidates[0])),
                                               value=search_candidates[0])
                else:
                    parameter = ChoiceParameter(name=f"x{idx}",
                                                parameter_type=_get_parameter_type(type(search_candidates[0])),
                                                values=search_candidates,
                                                sort_values=False,
                                                is_ordered=True)
            parameters.append(parameter)
        return parameters

    def vectorize(self, workload: Union[List[Union[int, float, str]], ProcessedWorkloadModel],
                  by_order_index: bool = False) -> List[Union[int, float, str]]:
        if isinstance(workload, ProcessedWorkloadModel):
            if workload.node_count not in self.restrictor.node_counts \
                    or workload.machine_name not in self.restrictor.machine_names:
                raise ValueError("Workload is not part of search space!")

        features: List[Union[int, float, str]] = []
        for i, ((_, clazz), parameter) in enumerate(zip(self.spec_classes, self.parameters)):
            if isinstance(workload, ProcessedWorkloadModel):
                value: Union[int, float, str] = workload.node_count if i == 0 else clazz.__dict__[workload.machine_name]
            else:  # then this is a list of features already, and we do not have to do a lot
                value = workload[i]
            if by_order_index:
                nested_target = getattr(parameter, "value" if isinstance(parameter, FixedParameter) else "values")
                nested_target_list = nested_target if isinstance(nested_target, list) else [nested_target]
                value = nested_target_list.index(value)
            features.append(value)
        if by_order_index:
            assert all(isinstance(item, int) for item in features), "Vectorization via order-index is not correct"
        return features

    def compute_dist(self, w1: ProcessedWorkloadModel, w2: ProcessedWorkloadModel) -> float:
        w1_vector: np.ndarray = np.array(self.vectorize(w1, by_order_index=True))
        w2_vector: np.ndarray = np.array(self.vectorize(w2, by_order_index=True))
        euclidean = np.linalg.norm(w1_vector - w2_vector)
        return euclidean

    def reconstruct(self, source_dict: dict):
        return [source_dict[f"x{idx}"] for idx in range(len(self.parameters))]

    def construct(self, source_list: list):
        return {f"x{idx}": value for idx, value in enumerate(source_list)}

    def get_search_space(self):
        return SearchSpace(parameters=self.parameters)

    def get_search_space_as_list(self):
        map_dict = {"ChoiceParameter": "choice", "FixedParameter": "fixed", "RangeParameter": "range"}

        def _parameter_to_dict(param: Parameter):
            value_dict = copy.deepcopy(param.__dict__)
            value_dict.pop("_sort_values", None)
            if param.__class__.__name__ == "RangeParameter":
                value_dict["_bounds"] = [value_dict["_lower"], value_dict["_upper"]]
                value_dict["_log_scale"] = False
                value_dict.pop("_lower", None)
                value_dict.pop("_logit_scale", None)
                value_dict.pop("_upper", None)

            value_dict["_value_type"] = PARAMETER_PYTHON_TYPE_MAP[value_dict.pop("_parameter_type")].__name__
            value_dict["_type"] = map_dict.get(param.__class__.__name__)
            return {k[1:]: v for k, v in value_dict.items()}

        return [_parameter_to_dict(p) for p in self.parameters]


class CherryPickEmbedderBO(EmbedderBO):
    def __init__(self, restrictor: SearchSpaceRestrictor):
        super().__init__(restrictor)
        self.spec_classes = [(name, el) for (name, el) in self.spec_classes if "CpuType" not in name]
        self.parameters: List[Parameter] = self.get_parameters()


class ArrowEmbedderBO(EmbedderBO):
    def __init__(self, restrictor: SearchSpaceRestrictor):
        super().__init__(restrictor)
        filtered_spec_classes = []
        for key in ["NodeCount", "CpuType", "CoreCount", "RamPerCore", "NetworkCapacity"]:
            element = next(((name, el) for (name, el) in self.spec_classes if key in name))
            filtered_spec_classes.append(element)
        self.spec_classes = filtered_spec_classes
        self.parameters: List[Parameter] = self.get_parameters()
