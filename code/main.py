# main.py
# Runs the whole project:
#   1) fixed time traffic light (baseline)
#   2) fuzzy controller with our hand-made MFs
#   3) GA tunes the MFs -> fuzzy + GA controller
# then tests all 3 on new traffic data and saves the plots in results/

import os
import numpy as np
import matplotlib.pyplot as plt

from traffic_sim import simulate, make_arrivals, fixed_time_controller, arrival_rate, SIM_TIME
from fuzzy_controller import (FuzzyTrafficController, DEFAULT_PARAMS, fuzzify_queue,
                              output_sets, G_UNIVERSE)
from ga_tuning import GA

TEST_SEEDS = [10, 11, 12, 13, 14]    # different from training seeds
OUT = "results"

# plot style
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#94A3B8", "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.prop_cycle": plt.cycler(color=["#3B82F6", "#F59E0B", "#10B981"]),
    "legend.frameon": False, "lines.linewidth": 2,
})
COLORS = {"Fixed time (30 s)": "#94A3B8", "Fuzzy": "#3B82F6", "Fuzzy + GA": "#10B981"}
os.makedirs(OUT, exist_ok=True)


def plot_mfs(params, title, fname):
    a1, b1, a2, b2, s, m, l = params
    q = np.linspace(0, 40, 400)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for k, (a, b, name) in enumerate([(a1, b1, "Queue on green side (cars)"),
                                      (a2, b2, "Queue on red side (cars)")]):
        vals = [fuzzify_queue(x, a, b) for x in q]
        for term, lab in [("L", "Low"), ("M", "Medium"), ("H", "High")]:
            ax[k].plot(q, [v[term] for v in vals], label=lab)
        ax[k].set_xlabel(name)
        ax[k].set_ylabel("membership")
        ax[k].legend()
    out = output_sets(s, m, l)
    for term, lab in [("S", "Short"), ("M", "Medium"), ("L", "Long")]:
        ax[2].plot(G_UNIVERSE, out[term], label=lab)
    ax[2].set_xlabel("Green time (s)")
    ax[2].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def test(ctrl):
    return [simulate(ctrl, make_arrivals(s))["avg_wait"] for s in TEST_SEEDS]


def main():
    # traffic demand plot
    t = np.arange(SIM_TIME)
    plt.figure(figsize=(7, 3.5))
    plt.plot(t / 60, [arrival_rate(x, 0) * 60 for x in t], label="North-South")
    plt.plot(t / 60, [arrival_rate(x, 1) * 60 for x in t], label="East-West")
    plt.xlabel("time (min)")
    plt.ylabel("cars / min")
    plt.title("Simulated traffic demand")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "traffic_demand.png"), dpi=150)
    plt.close()

    plot_mfs(DEFAULT_PARAMS, "Membership functions (before GA)", "mf_before.png")

    print("Running GA ...")
    ga = GA(seed=0)
    best, best_wait = ga.run()
    print("best params:", np.round(best, 2))
    plot_mfs(best, "Membership functions (after GA)", "mf_after.png")

    plt.figure(figsize=(7, 3.5))
    plt.plot(ga.best_history, "o-", label="best")
    plt.plot(ga.avg_history, "s--", label="population average")
    plt.xlabel("generation")
    plt.ylabel("avg waiting time (s)")
    plt.title("GA convergence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ga_convergence.png"), dpi=150)
    plt.close()

    # ---- testing on new data ----
    controllers = {
        "Fixed time (30 s)": fixed_time_controller(30),
        "Fuzzy": FuzzyTrafficController(DEFAULT_PARAMS),
        "Fuzzy + GA": FuzzyTrafficController(best),
    }
    results = {name: test(c) for name, c in controllers.items()}

    lines = ["Average waiting time per car (seconds) on test scenarios", ""]
    lines.append("controller".ljust(20) + "".join(f"seed{s}".rjust(9) for s in TEST_SEEDS) + "     mean")
    for name, w in results.items():
        lines.append(name.ljust(20) + "".join(f"{x:9.2f}" for x in w) + f"{np.mean(w):9.2f}")
    base = np.mean(results["Fixed time (30 s)"])
    lines.append("")
    for name in ["Fuzzy", "Fuzzy + GA"]:
        imp = 100 * (base - np.mean(results[name])) / base
        lines.append(f"{name} improvement over fixed time: {imp:.1f} %")
    lines.append("")
    lines.append("GA best params [a1 b1 a2 b2 s m l]: " + str(np.round(best, 2).tolist()))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "results.txt"), "w") as f:
        f.write(text)

    # bar chart
    names = list(results.keys())
    means = [np.mean(results[n]) for n in names]
    plt.figure(figsize=(6, 3.8))
    bars = plt.bar(names, means, color=[COLORS[n] for n in names], width=0.6)
    for b, v in zip(bars, means):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f} s", ha="center", fontweight="bold")
    plt.ylabel("avg waiting time (s)")
    plt.title("Comparison on test data")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "comparison.png"), dpi=150)
    plt.close()

    # queue length over time for one test scenario
    arr = make_arrivals(TEST_SEEDS[0])
    plt.figure(figsize=(8, 3.8))
    for name, c in controllers.items():
        h = simulate(c, arr, keep_history=True)["history"]
        plt.plot(h[:, 0] / 60, h[:, 1] + h[:, 2], label=name, lw=1.2, color=COLORS[name])
    plt.xlabel("time (min)")
    plt.ylabel("total cars waiting")
    plt.title("Queue length during the hour (test seed 10)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "queue_time.png"), dpi=150)
    plt.close()

    # one example of the Mamdani steps (18 cars on green side, 6 on red side)
    ctrl = FuzzyTrafficController(best)
    g, fg, fr, w, agg = ctrl.infer(18, 6, details=True)
    plt.figure(figsize=(6, 3.5))
    for term, lab in [("S", "Short"), ("M", "Medium"), ("L", "Long")]:
        plt.plot(G_UNIVERSE, ctrl.out[term], "--", lw=1, label=lab)
    plt.fill_between(G_UNIVERSE, agg, alpha=0.35, color="#10B981", label="aggregated output")
    plt.axvline(g, color="#EF4444", label=f"COG = {g:.1f} s")
    plt.xlabel("green time (s)")
    plt.ylabel("membership")
    plt.title("Example: q_green = 18, q_red = 6")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "mamdani_example.png"), dpi=150)
    plt.close()

    np.save(os.path.join(OUT, "best_params.npy"), best)
    print("plots saved in", OUT)


if __name__ == "__main__":
    main()
