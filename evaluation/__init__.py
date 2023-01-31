import copy
import os
import warnings

from classes.processed_workload import ProcessedWorkloadModel
import pandas as pd
import numpy as np
import ast

from classes.workload_dataset import WorkloadTask

warnings.filterwarnings("ignore", module="matplotlib\..*")

root_dir = os.path.dirname(os.path.dirname(__file__))
artifacts_dir = os.path.join(root_dir, "artifacts")
data_dir = os.path.join(root_dir, "data")


def threshold_analysis(df, profiling_counter, identifier, threshold):
    x = df.copy()
    x = x[~x["best_cost_found"].isnull()]
    x = x[x["optimizer_strategy_sub"] == "NaiveBO"]
    x = x[x["identifier"] == identifier]
    x = x[x["profiling_counter"] == profiling_counter]
    return f'{sum(x["best_cost_found"] <= threshold) / len(x["best_cost_found"]):.1%}'


def cost_and_time_at_stopping_condition(df, id_, n):
    df_copy = copy.deepcopy(df).sort_values(by="profiling_counter")
    for _, row in df_copy.iterrows():
        if row.acqf_value < 0.1 and (n is None or row.profiling_counter >= n):
            break
    return {
        id_: row[id_],
        "timeout": row.profiling_counter_not_completed_not_abandon / row.profiling_counter,
        "total_search_cost": row.total_search_cost,
        "total_search_time": row.total_search_time,
        "best_cost_found": row.best_cost_found,
    }


def cost_and_time_df(g, id_, n=None):
    result = []
    for name, group in g:
        result.append(cost_and_time_at_stopping_condition(group, id_, n))
    return pd.DataFrame(result)


def get_workload_cost_valid(workload: ProcessedWorkloadModel, rt_target: float):
    return workload.cost if workload.completed and workload.runtime <= rt_target else np.nan


def get_workload_energy_valid(workload: ProcessedWorkloadModel, rt_target: float):
    return workload.energy if workload.completed and workload.runtime <= rt_target else np.nan


def eval_objective(my_df: pd.DataFrame, target_col: str, ref_col: str, cond):
    my_df[target_col] = my_df[['runtime_target', 'profiled_workloads']].apply(cond, axis=1)
    mask = pd.isna(my_df[target_col])
    my_df.loc[~mask, f"{target_col}_logdiff"] = np.log(my_df.loc[~mask, target_col]) - np.log(my_df.loc[~mask, ref_col])
    my_df.loc[~mask, target_col] = my_df.loc[~mask, target_col] / my_df.loc[~mask, ref_col]
    return my_df


def load_and_prepare(path_to_file: str, drop: bool = True):
    path_to_processed_file: str = path_to_file.replace(".csv", "_processed.csv")
    if os.path.exists(path_to_processed_file):
        with open(path_to_processed_file, "r") as file:
            df = pd.read_csv(file)
            if drop:
                df = df.drop(columns=['profiled_workloads', 'selected_tasks'])
            else:
                df["profiled_workloads"] = df['profiled_workloads'].map(lambda s: [ProcessedWorkloadModel.parse_raw(o)
                                                                                   for o in ast.literal_eval(s)])
                df["selected_tasks"] = df['selected_tasks'].map(lambda s: [WorkloadTask.parse_raw(o)
                                                                           for o in ast.literal_eval(s)])
            if "num_tasks" in list(df.columns):
                df["num_tasks"] = df["num_tasks"].astype('Int64')
            else:
                df["num_tasks"] = None
            print(f"after (drop={drop})", df.shape, path_to_processed_file)
            return df

    df = pd.read_csv(path_to_file)
    print("before", df.shape, path_to_file)

    if "selection_strategy" not in list(df.columns):
        df["selection_strategy"] = ""

    df["optimizer_strategy_sub"] = "NaiveBO" if "cherrypick" in path_to_file else "AugmentedBO"

    cols = ['optimizer_strategy', 'selection_strategy']
    df['identifier'] = df[cols].apply(lambda x: '-'.join([str(e) for e in x.tolist() if len(str(e))]), axis=1)

    df["profiled_workloads"] = df['profiled_workloads'].map(lambda s: [ProcessedWorkloadModel.parse_raw(o)
                                                                       for o in ast.literal_eval(s)])

    df = eval_objective(df, "best_cost_found", "best_cost",
                        lambda row: min([get_workload_cost_valid(w, row.to_list()[0]) for w in row.to_list()[1]]))
    df = eval_objective(df, "best_energy_found", "best_energy",
                        lambda row: min([get_workload_energy_valid(w, row.to_list()[0]) for w in row.to_list()[1]]))
    df = eval_objective(df, "total_search_cost", "best_cost", lambda row: sum([w.cost for w in row.to_list()[1]]))
    df["total_search_time"] = df["profiled_workloads"].map(lambda pw: sum([e.runtime for e in pw]))
    df["total_search_cost"] = df["profiled_workloads"].map(lambda pw: sum([e.cost for e in pw]))
    df["total_search_energy"] = df["profiled_workloads"].map(lambda pw: sum([e.energy for e in pw]))
    df["profiling_counter_completed"] = df["profiled_workloads"].map(lambda pw: sum([e.completed for e in pw]))
    df["profiling_counter_not_completed_not_abandon"] = df["profiled_workloads"].map(
        lambda pw: sum([(not e.completed and not e.abandon) for e in pw]))

    if "num_tasks" in list(df.columns):
        df["num_tasks"] = df["num_tasks"].astype('Int64')
    else:
        df["num_tasks"] = None

    if "selected_tasks" in list(df.columns):
        df["selected_tasks"] = df['selected_tasks'].map(lambda s: [WorkloadTask.parse_raw(o[:-1] + ', "workloads": []}')
                                                                   for o in ast.literal_eval(s)])
    else:
        df["selected_tasks"] = []

    with open(path_to_processed_file, "w") as file:
        df2 = copy.deepcopy(df)
        df2["profiled_workloads"] = df2['profiled_workloads'].map(lambda w_list: [w.json() for w in w_list])
        df2["selected_tasks"] = df2['selected_tasks'].map(lambda w_list: [w.json() for w in w_list])
        df2.to_csv(file, mode="w", index=False)

    if drop:
        df = df.drop(columns=['profiled_workloads', 'selected_tasks'])
    print(f"after (drop={drop})", df.shape, path_to_file)
    return df
