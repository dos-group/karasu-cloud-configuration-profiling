import copy
import os
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from evaluation import load_and_prepare, artifacts_dir, cost_and_time_df


def extend_by_num_tasks(df, num_tasks):
    temp_df = copy.deepcopy(df)
    temp_df["num_tasks"] = num_tasks
    temp_df["num_tasks"] = temp_df["num_tasks"].astype('int')
    return temp_df


def hatched_plot(elements):
    # Loop over the elements
    for i, element in enumerate(elements[1:]):
        # Set a different hatch for each bar
        if i % 2 == 1:
            element.set_hatch("//")
            element.set_alpha(.99)  # fix for pdf rendering (https://stackoverflow.com/a/59389823/2161490)


def reset_labels(ax):
    new_yticks = [t - 0.5 for i, t in enumerate(ax.get_yticks()) if i % 2 == 0]
    new_yticks[0] = 0
    new_yticklabels = [t for i, t in enumerate(ax.get_yticklabels()) if i % 2 == 0]
    ax.set_yticks(new_yticks)
    ax.set_yticklabels(new_yticklabels)


sns.set_style("whitegrid")
source: str = "scout_multiple_soo"
num_tasks: int = 3

cherrypick = load_and_prepare(os.path.join(artifacts_dir, "RQ0_cherrypick", f"{source}_cherrypick.csv"))
arrow = load_and_prepare(os.path.join(artifacts_dir, "RQ0_arrow", f"{source}_arrow.csv"))

rq2_cherrypick = load_and_prepare(os.path.join(artifacts_dir, "RQ2_cherrypick",
                                               f"{source}_rgpe_strategies_cherrypick_num_tasks={num_tasks}.csv"))
rq2_cherrypick_hetero = load_and_prepare(os.path.join(artifacts_dir, "RQ2_hetero_cherrypick",
                                                      f"{source}_rgpe_strategies_hetero_cherrypick_num_tasks={num_tasks}.csv"))
rq2_cherrypick_hetero["identifier"] = rq2_cherrypick_hetero["identifier"].apply(lambda x: f"{x}-Hetero")
rq2_arrow = load_and_prepare(os.path.join(artifacts_dir, "RQ2_arrow",
                                          f"{source}_rgpe_strategies_arrow_num_tasks={num_tasks}.csv"))
rq2_arrow_hetero = load_and_prepare(os.path.join(artifacts_dir, "RQ2_hetero_arrow",
                                                 f"{source}_rgpe_strategies_hetero_arrow_num_tasks={num_tasks}.csv"))
rq2_arrow_hetero["identifier"] = rq2_arrow_hetero["identifier"].apply(lambda x: f"{x}-Hetero")

df = pd.concat((
    pd.concat((extend_by_num_tasks(cherrypick, num) for num in [num_tasks]), axis=0, ignore_index=True),
    pd.concat((extend_by_num_tasks(arrow, num) for num in [num_tasks]), axis=0, ignore_index=True),
    rq2_cherrypick,
    rq2_cherrypick_hetero,
    rq2_arrow,
    rq2_arrow_hetero
), axis=0, ignore_index=True)

df = df[
    (df["iteration"] == 1) |
    (df["iteration"] == 2) |
    (df["iteration"] == 3) |
    (df["iteration"] == 4) |
    (df["iteration"] == 5)
    ]

df = df[df["num_tasks"] == num_tasks]

print("concat", "before", df.shape)
seed_counts = df["seed"].value_counts()
complete_seeds = seed_counts[seed_counts == seed_counts.max()].index
df = df[df["seed"].isin(complete_seeds)]
print("concat", "after", df.shape)

df.loc[df.identifier == "KarasuOptimizerTASK", "identifier"] = "w/o Karasu"
df.loc[df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy0", "identifier"] = "Karasu (Case D)"
df.loc[df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy1", "identifier"] = "Karasu (Case C)"
df.loc[df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy2", "identifier"] = "Karasu (Case B)"
df.loc[df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy3", "identifier"] = "Karasu (Case A)"
df.loc[
    df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy0-Hetero", "identifier"] = " Karasu (Case D)"
df.loc[
    df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy1-Hetero", "identifier"] = " Karasu (Case C)"
df.loc[
    df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy2-Hetero", "identifier"] = " Karasu (Case B)"
df.loc[
    df.identifier == "KarasuOptimizerRGPE-SimilarWorkloadSelectionStrategy3-Hetero", "identifier"] = " Karasu (Case A)"

df["identifier"] = pd.Categorical(df["identifier"],
                                  categories=["w/o Karasu",
                                              "Karasu (Case A)", "Karasu (Case B)", "Karasu (Case C)", "Karasu (Case D)",
                                              " Karasu (Case A)", " Karasu (Case B)", " Karasu (Case C)", " Karasu (Case D)"
                                              ])
df = df.sort_values(by="identifier")
df["identifier"] = df["identifier"].astype(str)

f, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharey=True, figsize=(5, 5))
f.tight_layout(h_pad=2.5, w_pad=0)

sns.barplot(data=df[(df["optimizer_strategy_sub"] == "NaiveBO") & (~df["identifier"].str.startswith(" "))],
            x="profiling_counter", y="best_cost_found",
            hue="identifier", ax=ax1, errorbar=None,
            palette=["#968D88", *sns.color_palette("crest")[:4]])
sns.barplot(data=df[(df["optimizer_strategy_sub"] == "AugmentedBO") & (~df["identifier"].str.startswith(" "))],
            x="profiling_counter", y="best_cost_found",
            hue="identifier", ax=ax2, errorbar=None,
            palette=["#968D88", *sns.color_palette("crest")[:4]])

xlim = (-0.5, 9.5)
ylim = (1, 2.25)

ax1.set_xlim(xlim)
ax1.set_ylim(ylim)
ax1.get_legend().remove()
ax1.set_ylabel("Difference to optimal cost")
ax1.set_yticks([1, 1.25, 1.5, 1.75, 2, 2.25])
ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%", "125%"])
ax1.set_xlabel("")
ax1.set_title("NaiveBO (CherryPick)")

ax2.set_xlim(xlim)
ax2.set_ylim(ylim)
ax2.get_legend().remove()
ax2.set_ylabel("Difference to optimal cost")
ax2.set_xlabel("Number of profiling runs")
ax2.set_title("AugmentedBO (Arrow)")

handles, labels = ax1.get_legend_handles_labels()
f.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.96, 0.97), framealpha=1, edgecolor="white")

plt.savefig(os.path.join(artifacts_dir, f"{source}_rq2_{num_tasks}models.pdf"), dpi=300, bbox_inches='tight')

df2 = df[(df["optimizer_strategy_sub"] == "NaiveBO")]
g = df2.groupby(by=["framework_name", "algorithm_name", "dataset_name", "percentile", "iteration", "identifier"])
y = cost_and_time_df(g, "identifier", n=6)

f, (ax1, ax2, ax3, ax4) = plt.subplots(nrows=4, ncols=1, sharey=True, figsize=(5, 7))
f.tight_layout(h_pad=2, w_pad=0)

ax1 = sns.barplot(data=y, y="identifier", x="total_search_time", ax=ax1,
                  order=["w/o Karasu",
                         "Karasu (Case A)", " Karasu (Case A)",
                         "Karasu (Case B)", " Karasu (Case B)",
                         "Karasu (Case C)", " Karasu (Case C)",
                         "Karasu (Case D)", " Karasu (Case D)"],
                  errorbar=None, palette=["#968D88", *sum([[el, el] for el in sns.color_palette("crest")[:4]], [])])
hatched_plot(ax1.patches)
reset_labels(ax1)

ax2 = sns.barplot(data=y, y="identifier", x="total_search_cost", ax=ax2,
                  order=["w/o Karasu",
                         "Karasu (Case A)", " Karasu (Case A)",
                         "Karasu (Case B)", " Karasu (Case B)",
                         "Karasu (Case C)", " Karasu (Case C)",
                         "Karasu (Case D)", " Karasu (Case D)"],
                  errorbar=None, palette=["#968D88", *sum([[el, el] for el in sns.color_palette("crest")[:4]], [])])
hatched_plot(ax2.patches)
reset_labels(ax2)

ax3 = sns.barplot(data=y, y="identifier", x="best_cost_found", ax=ax3,
                  order=["w/o Karasu",
                         "Karasu (Case A)", " Karasu (Case A)",
                         "Karasu (Case B)", " Karasu (Case B)",
                         "Karasu (Case C)", " Karasu (Case C)",
                         "Karasu (Case D)", " Karasu (Case D)"],
                  errorbar=None, palette=["#968D88", *sum([[el, el] for el in sns.color_palette("crest")[:4]], [])])
hatched_plot(ax3.patches)
reset_labels(ax3)

ax4 = sns.barplot(data=y, y="identifier", x="timeout", ax=ax4,
                  order=["w/o Karasu",
                         "Karasu (Case A)", " Karasu (Case A)",
                         "Karasu (Case B)", " Karasu (Case B)",
                         "Karasu (Case C)", " Karasu (Case C)",
                         "Karasu (Case D)", " Karasu (Case D)"],
                  errorbar=None, palette=["#968D88", *sum([[el, el] for el in sns.color_palette("crest")[:4]], [])])
hatched_plot(ax4.patches)
reset_labels(ax4)

ax1.set_ylabel("")
ax1.set_xlabel("Total search time (hours)")
ax1.set_xlim((0, 3.75 * 3600))
ax1.set_xticks([3600 * i for i in range(4)])
ax1.set_xticklabels([f"{i}" for i in range(4)])

ax2.set_ylabel("")
ax2.set_xlabel("Total search cost ($)")
ax2.set_xlim((0, 6))

ax3.set_ylabel("")
ax3.set_xlabel("Best cost (normalized)")
ax3.set_xlim((1, 1.37))

ax4.set_ylabel("")
ax4.set_xlabel("Percentage of profiling runs with timeout")  # timeout
ax4.set_xlim((0, 0.055))
ax4.set_xticks([0, .01, .02, .03, .04, .05])
ax4.set_xticklabels(["0%", "1%", "2%", "3%", "4%", "5%"])

plt.savefig(os.path.join(artifacts_dir, f"{source}_rq2_{num_tasks}models_total_cost.pdf"), dpi=300, bbox_inches='tight')
