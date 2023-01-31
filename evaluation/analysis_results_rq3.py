import os

import matplotlib.pyplot as plt
import seaborn as sns

from evaluation import load_and_prepare, artifacts_dir


def filter_rows(df, workload=None):
    if workload:
        framework_name, algorithm_name, dataset_name = workload
        df = df[(df["framework_name"] == framework_name) & (df["algorithm_name"] == algorithm_name) & (
                df["dataset_name"] == dataset_name)]
    df = df[
        (df["iteration"] == 1) |
        (df["iteration"] == 2) |
        (df["iteration"] == 3) |
        (df["iteration"] == 4) |
        (df["iteration"] == 5)
        ]
    return df[["percentile", "iteration", "profiling_counter",
               "best_cost_found", "best_energy_found", "best_cost", "best_energy"]]


def mmo_plot_df(df):
    df = df[df["profiling_counter"] <= 10]
    df = df.groupby(["profiling_counter"]).mean()
    return df[["best_cost_found", "best_energy_found", "best_cost", "best_energy"]]


sns.set_style("ticks")
source: str = "scout_multiple"

rq2_cherrypick_k3 = load_and_prepare(os.path.join(artifacts_dir, "RQ2_cherrypick",
                                                  f"{source}_soo_rgpe_strategies_cherrypick_num_tasks=3.csv"))
rq3_moo_cherrypick = load_and_prepare(os.path.join(artifacts_dir, "RQ3_cherrypick",
                                                   f"{source}_moo_cherrypick.csv"))
rq3_moo_cherrypick_k3 = load_and_prepare(os.path.join(artifacts_dir, "RQ3_cherrypick",
                                                      f"{source}_moo_rgpe_strategies_cherrypick_num_tasks=3.csv"))

filter_by_policy = lambda df: df[df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy0"]
rq2_cherrypick_k3 = filter_by_policy(rq2_cherrypick_k3)
rq3_moo_cherrypick_k3 = filter_by_policy(rq3_moo_cherrypick_k3)


def rq3_soo_vs_moo(f, ax):
    soo = mmo_plot_df(filter_rows(rq2_cherrypick_k3, workload=("hadoop", "terasort", "bigdata")))
    moo = mmo_plot_df(filter_rows(rq3_moo_cherrypick_k3, workload=("hadoop", "terasort", "bigdata")))

    best_cost = 0.371218
    best_energy = 33.384828

    ax.plot(soo.best_cost_found * best_cost, soo.best_energy_found * best_energy, "-o", label="SOO NaiveBO\nw/ Karasu",
            color="#1481BA")
    ax.plot(moo.best_cost_found * best_cost, moo.best_energy_found * best_energy, "-o", label="MOO NaiveBO\nw/ Karasu",
            color="#FC7A57")

    # label points on the plot
    for i, x, y in zip(range(1, 11), soo.best_cost_found * best_cost, soo.best_energy_found * best_energy):
        if i in [4, 5, 7, 8, 9]:
            continue
        x_pad = 0.014 if i != 10 else 0.018
        ax.text(x=x - x_pad,
                y=y - 0.35,
                s='{:.0f}'.format(i),
                color='black')

    for i, x, y in zip(range(1, 11), moo.best_cost_found * best_cost, moo.best_energy_found * best_energy):
        if i in [4, 5, 7, 8, 9]:
            continue
        ax.text(x=x + 0.005,
                y=y - 0.35,
                s='{:.0f}'.format(i),
                color='black')

    ax.text(x=0.49,
            y=36,
            s="1...10\nprofiling runs",
            color='black')

    ax.set_ylim((34, 49.5))
    ax.set_xlim((0.36, 0.615))

    ax.set_xlabel("Cost ($)")
    ax.set_ylabel("Energy (Wh)")

    handles, labels = ax.get_legend_handles_labels()
    f.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.07, 0.945), frameon=False)


def rq3_baseline_vs_karasu(f, ax):
    baseline = mmo_plot_df(filter_rows(rq3_moo_cherrypick))
    karasu = mmo_plot_df(filter_rows(rq3_moo_cherrypick_k3))
    ax.plot(baseline.best_cost_found, baseline.best_energy_found, "-o", label="MOO NaiveBO", color="#827873")
    ax.plot(karasu.best_cost_found, karasu.best_energy_found, "-o", label="MOO NaiveBO\nw/ Karasu", color="#FC7A57")

    # label points on the plot
    for i, x, y in zip(range(1, 11), baseline.best_cost_found, baseline.best_energy_found):
        if i in [4, 6, 7, 8, 9]:
            continue
        x_pad = 0.09 if i != 10 else 0.12
        ax.text(x=x - x_pad,
                y=y - 0.025,
                s='{:.0f}'.format(i),
                color='black')

    for i, x, y in zip(range(1, 11), karasu.best_cost_found, karasu.best_energy_found):
        if i in [3, 4, 5, 6, 7, 8, 9]:
            continue
        ax.text(x=x + 0.05,
                y=y - 0.03,
                s='{:.0f}'.format(i),
                color='black')

    ax.text(x=1.60,
            y=1.10,
            s="1...10\nprofiling runs",
            color='black')

    minmax = (1, 2.20)
    ax.set_ylim(minmax)
    ax.set_xlim(minmax)

    ax.set_xlabel("Difference to optimal cost")
    ax.set_xticks([1.20, 1.60, 2.0])
    ax.set_xticklabels(["20%", "60%", "100%"])
    ax.set_ylabel("Difference to optimal energy usage")
    ax.set_yticks([1.20, 1.60, 2.0])
    ax.set_yticklabels(["20%", "60%", "100%"])

    handles, labels = ax.get_legend_handles_labels()
    f.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.58, 0.945), frameon=False)


f, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(5.8, 2.8))
f.tight_layout(w_pad=3)
rq3_soo_vs_moo(f, ax1)
rq3_baseline_vs_karasu(f, ax2)
plt.savefig(os.path.join(artifacts_dir, f"{source}_moo_rq3.pdf"), dpi=300, bbox_inches='tight')
