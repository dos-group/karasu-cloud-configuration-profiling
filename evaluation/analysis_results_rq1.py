import os

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from evaluation import load_and_prepare, artifacts_dir, cost_and_time_df, threshold_analysis

sns.set_style("whitegrid")
source: str = "scout_multiple_soo"

cherrypick = load_and_prepare(os.path.join(artifacts_dir, "RQ0_cherrypick", f"{source}_cherrypick.csv"))
arrow = load_and_prepare(os.path.join(artifacts_dir, "RQ0_arrow", f"{source}_arrow.csv"))

rq1_cherrypick_k1 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_cherrypick",
                                                  f"{source}_rgpe_strategies_cherrypick_num_tasks=1.csv"))
rq1_cherrypick_k3 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_cherrypick",
                                                  f"{source}_rgpe_strategies_cherrypick_num_tasks=3.csv"))
rq1_cherrypick_k5 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_cherrypick",
                                                  f"{source}_rgpe_strategies_cherrypick_num_tasks=5.csv"))
rq1_cherrypick_k7 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_cherrypick",
                                                  f"{source}_rgpe_strategies_cherrypick_num_tasks=7.csv"))
rq1_cherrypick_k9 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_cherrypick",
                                                  f"{source}_rgpe_strategies_cherrypick_num_tasks=9.csv"))
rq1_arrow_k1 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_arrow",
                                             f"{source}_rgpe_strategies_arrow_num_tasks=1.csv"))
rq1_arrow_k3 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_arrow",
                                             f"{source}_rgpe_strategies_arrow_num_tasks=3.csv"))
rq1_arrow_k5 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_arrow",
                                             f"{source}_rgpe_strategies_arrow_num_tasks=5.csv"))
rq1_arrow_k7 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_arrow",
                                             f"{source}_rgpe_strategies_arrow_num_tasks=7.csv"))
rq1_arrow_k9 = load_and_prepare(os.path.join(artifacts_dir, "RQ1_arrow",
                                             f"{source}_rgpe_strategies_arrow_num_tasks=9.csv"))

df = pd.concat((
    cherrypick,
    arrow,
    rq1_cherrypick_k1,
    rq1_cherrypick_k3,
    rq1_cherrypick_k5,
    rq1_cherrypick_k7,
    rq1_cherrypick_k9,
    rq1_arrow_k1,
    rq1_arrow_k3,
    rq1_arrow_k5,
    rq1_arrow_k7,
    rq1_arrow_k9,
), axis=0, ignore_index=True)

df = df[
    (df["iteration"] == 1) |
    (df["iteration"] == 2) |
    (df["iteration"] == 3) |
    (df["iteration"] == 4) |
    (df["iteration"] == 5)
    ]

print("concat", "before", df.shape)
seed_counts = df["seed"].value_counts()
complete_seeds = seed_counts[seed_counts == seed_counts.max()].index
df = df[df["seed"].isin(complete_seeds)]
print("concat", "after", df.shape)

df.loc[df.identifier == "KarasuOptimizerTASK", "identifier"] = "w/o Karasu"
df.loc[(df[
            "identifier"] == "KarasuOptimizerRGPE-AlmostExactSameWorkloadSelectionStrategy"), "identifier"] = "Karasu (#Models=" + \
                                                                                                            df[
                                                                                                                "num_tasks"].astype(
                                                                                                                str) + ")"

df["identifier"] = pd.Categorical(df["identifier"],
                                  categories=["w/o Karasu",
                                              "Karasu (#Models=1)", "Karasu (#Models=3)", "Karasu (#Models=5)",
                                              "Karasu (#Models=7)", "Karasu (#Models=9)"])
df = df.sort_values(by="identifier")
df["identifier"] = df["identifier"].astype(str)

f, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, sharey=True, figsize=(5, 5))
f.tight_layout(h_pad=2.5, w_pad=0)

sns.barplot(data=df[df["optimizer_strategy_sub"] == "NaiveBO"], x="profiling_counter", y="best_cost_found",
            hue="identifier", ax=ax1, errorbar=None,
            palette=["#968D88", *sns.color_palette("flare")[:5]])
sns.barplot(data=df[df["optimizer_strategy_sub"] == "AugmentedBO"], x="profiling_counter", y="best_cost_found",
            hue="identifier", ax=ax2, errorbar=None,
            palette=["#968D88", *sns.color_palette("flare")[:5]])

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

plt.savefig(os.path.join(artifacts_dir, f"{source}_rq1.pdf"), dpi=300, bbox_inches='tight')

df2 = df[(df["optimizer_strategy_sub"] == "NaiveBO")]
g = df2.groupby(by=["framework_name", "algorithm_name", "dataset_name", "percentile", "iteration", "identifier"])
y = cost_and_time_df(g, "identifier", n=6)

f, (ax1, ax2, ax3, ax4) = plt.subplots(nrows=4, ncols=1, sharey=True, figsize=(5, 7))
f.tight_layout(h_pad=2, w_pad=0)

sns.barplot(data=y, y="identifier", x="total_search_time", ax=ax1,
            order=["w/o Karasu", "Karasu (#Models=1)", "Karasu (#Models=3)", "Karasu (#Models=5)",
                   "Karasu (#Models=7)", "Karasu (#Models=9)"],
            errorbar=None, palette=["#968D88", *sns.color_palette("flare")[:5]])

sns.barplot(data=y, y="identifier", x="total_search_cost", ax=ax2,
            order=["w/o Karasu", "Karasu (#Models=1)", "Karasu (#Models=3)", "Karasu (#Models=5)",
                   "Karasu (#Models=7)", "Karasu (#Models=9)"],
            errorbar=None, palette=["#968D88", *sns.color_palette("flare")[:5]])

sns.barplot(data=y, y="identifier", x="best_cost_found", ax=ax3,
            order=["w/o Karasu", "Karasu (#Models=1)", "Karasu (#Models=3)", "Karasu (#Models=5)",
                   "Karasu (#Models=7)", "Karasu (#Models=9)"],
            errorbar=None, palette=["#968D88", *sns.color_palette("flare")[:5]])

sns.barplot(data=y, y="identifier", x="timeout", ax=ax4,
            order=["w/o Karasu", "Karasu (#Models=1)", "Karasu (#Models=3)", "Karasu (#Models=5)",
                   "Karasu (#Models=7)", "Karasu (#Models=9)"],
            errorbar=None, palette=["#968D88", *sns.color_palette("flare")[:5]])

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

plt.savefig(os.path.join(artifacts_dir, f"{source}_rq1_total_cost.pdf"), dpi=300, bbox_inches='tight')

print("#" * 50, "NativeBO: Percentage of best cost found after n profilings", "#" * 50)
print()

for profiling_counter in range(1, 11):
    print(f"--- Profiling {profiling_counter} ---")
    for approach in sorted(set(df["identifier"])):
        print(f"{approach:<20} {threshold_analysis(df, profiling_counter, approach, threshold=1)}")
    print()

print("#" * 50, "NativeBO: Percentage of best cost within 25% after n profilings", "#" * 50)
print()

for profiling_counter in range(1, 11):
    print(f"--- Profiling {profiling_counter} ---")
    for approach in sorted(set(df["identifier"])):
        print(f"{approach:<20} {threshold_analysis(df, profiling_counter, approach, threshold=1.25)}")
    print()

