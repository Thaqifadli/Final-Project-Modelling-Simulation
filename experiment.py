"""
experiment.py - run the models many times WITHOUT graphics (like NetLogo BehaviorSpace).

Three experiments, each changing ONE thing and keeping everything else fixed.
Every setting uses the same seeds (1..runs), so every condition faces the
exact same earthquake scenarios - a fair comparison.

  1. drones   - swarm size 2/4/6/8 drones, ABM vs CA          -> scalability
  2. radio    - ABM radio range off/5/10/20 (CA needs no radio) -> communication robustness
  3. failures - drone breakdown rate 0 / 0.0005 / 0.001, ABM vs CA -> hardware robustness

    python experiment.py                    # all three, 20 runs per setting
    python experiment.py --exp drones       # just one experiment
    python experiment.py --runs 5           # quick test

Output in results/:  <exp>_runs.csv (one row per run), <exp>_summary.csv, <exp>.png
"""
import argparse
import csv
import math
import os
import time

from sim import Simulation
from sim_ca import CASimulation


def radio(v):
    return {"comm_active": False} if v == 0 else {"comm_range": v}


# each line = (model class, function: x value -> parameter changes)
EXPERIMENTS = {
    "drones": dict(
        title="Experiment 1: swarm size",
        x_label="Number of drones", xs=[2, 4, 6, 8],
        lines={"ABM": (Simulation, lambda v: {"DRONE_COUNT": v}),
               "CA": (CASimulation, lambda v: {"DRONE_COUNT": v})},
        charts=[("coverage90", "Ticks to sweep 90% (lower = better)"),
                ("all_located", "Ticks until every survivor found (lower = better)")],
    ),
    "radio": dict(
        title="Experiment 2: radio range (communication quality)",
        x_label="Radio range in patches (0 = radio off)", xs=[0, 5, 10, 20],
        lines={"ABM": (Simulation, radio),
               "CA (no radio needed)": (CASimulation, lambda v: {})},   # same every x: reference line
        charts=[("coverage90", "Ticks to sweep 90% (lower = better)"),
                ("redundancy", "Redundant search % (lower = better)")],
    ),
    "failures": dict(
        title="Experiment 3: drone breakdown rate (hardware robustness)",
        x_label="Breakdown chance per drone per tick", xs=[0.0, 0.0005, 0.001],
        lines={"ABM": (Simulation, lambda v: {"failure_chance": v}),
               "CA": (CASimulation, lambda v: {"failure_chance": v})},
        charts=[("rescued", "Survivors rescued (of 20, higher = better)"),
                ("swarm_lost_pct", "% of missions where every drone was lost")],
    ),
}

FIELDS = ["experiment", "model", "x", "seed", "ticks", "status", "found", "rescued", "lost",
          "critical_lost", "coverage", "coverage90", "all_located", "redundancy",
          "drone_failures", "swarm_lost"]


def run_experiment(key, runs):
    exp = EXPERIMENTS[key]
    rows, cache = [], {}
    t0 = time.time()
    for line, (model, make) in exp["lines"].items():
        for x in exp["xs"]:
            params = make(x)
            for seed in range(1, runs + 1):
                ck = (model, tuple(sorted(params.items())), seed)
                if ck not in cache:                       # the CA reference line repeats - reuse it
                    cache[ck] = model(params, seed).run()
                s = cache[ck]
                m = s.m
                rows.append({
                    "experiment": key, "model": line, "x": x, "seed": seed, "ticks": s.tick,
                    "status": s.status, "found": m["found"], "rescued": m["rescued"], "lost": m["lost"],
                    "critical_lost": m["critical_lost"], "coverage": round(m["coverage"], 2),
                    # -1 means "never reached" -> blank, so it isn't averaged as a number
                    "coverage90": m["coverage90"] if m["coverage90"] >= 0 else "",
                    "all_located": m["all_located"] if m["all_located"] >= 0 else "",
                    "redundancy": round(m["redundancy"], 2), "drone_failures": m["drone_failures"],
                    "swarm_lost": int("All Drones Lost" in s.status),
                })
            print(f"  {line:<22} x={x:<7} done ({time.time() - t0:.0f}s)")
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", f"{key}_runs.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"  saved {len(rows)} runs -> {path}")
    return path


def summarise(key, path):
    try:
        import pandas as pd
    except ImportError:
        print("  (install pandas + matplotlib for the summary table and chart)")
        return
    exp = EXPERIMENTS[key]
    df = pd.read_csv(path)
    g = df.groupby(["model", "x"], sort=False)
    summary = g.agg(runs=("seed", "count"), rescued=("rescued", "mean"), lost=("lost", "mean"),
                    found=("found", "mean"), coverage90=("coverage90", "mean"),
                    reached_90pct=("coverage90", "count"), all_located=("all_located", "mean"),
                    redundancy=("redundancy", "mean"), swarm_lost_pct=("swarm_lost", "mean"))
    summary["swarm_lost_pct"] *= 100
    summary = summary.round(2)
    out = os.path.join("results", f"{key}_summary.csv")
    summary.to_csv(out)
    print("\n" + exp["title"])
    print(summary.to_string())
    print(f"  saved -> {out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colours = {"ABM": "#1f9bd1", "CA": "#8b6fd6", "CA (no radio needed)": "#8b6fd6"}
    fig, axes = plt.subplots(1, len(exp["charts"]), figsize=(6 * len(exp["charts"]), 4.3))
    df["swarm_lost_pct"] = df["swarm_lost"] * 100
    for ax, (metric, label) in zip(axes, exp["charts"]):
        for line in exp["lines"]:
            sub = df[df["model"] == line].groupby("x")[metric]
            mean, sem = sub.mean(), sub.sem().fillna(0)    # error bars = standard error of the mean
            dashed = "no radio" in line
            ax.errorbar(mean.index.astype(str), mean.values, yerr=sem.values, label=line, marker="o",
                        capsize=4, lw=2.2, color=colours.get(line, "#444"), ls="--" if dashed else "-")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel(exp["x_label"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False)
    fig.suptitle(exp["title"], fontsize=13, fontweight="bold")
    fig.tight_layout()
    png = os.path.join("results", f"{key}.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"  chart -> {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20, help="runs (seeds) per setting")
    ap.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], default="all")
    args = ap.parse_args()
    keys = list(EXPERIMENTS) if args.exp == "all" else [args.exp]
    for k in keys:
        print(f"\n=== {EXPERIMENTS[k]['title']} ({args.runs} runs per setting) ===")
        summarise(k, run_experiment(k, args.runs))


if __name__ == "__main__":
    main()
