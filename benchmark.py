"""Reproduce every number and chart in the README. Takes about 15 minutes.

    python benchmark.py          # run experiments, then draw charts
    python benchmark.py --plot   # redraw charts from results/benchmark.json
"""
import json
import sys
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scheduler import qubo, solvers
from scheduler.problem import load_day

OUT = Path(__file__).parent / "results"
DAYS = [(1, 16), (3, 13), (5, 15), (9, 18), (10, 9), (11, 13)]   # Wednesdays, all seasons
SIZES = [3, 5, 7, 9, None]                                      # busiest N aircraft; None = all
STRENGTHS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0]
READS, SWEEPS, LIMIT, BEST = 500, 2000, 20, 0.8


def qubits(bqm, timeout=30):
    """Physical qubits needed on a defect-free Zephyr Z12 chip (Advantage2 layout)."""
    import dwave_networkx as dnx
    import minorminer
    emb = minorminer.find_embedding(list(bqm.quadratic), dnx.zephyr_graph(12).edges,
                                    random_seed=1, timeout=timeout)
    return (sum(map(len, emb.values())), max(map(len, emb.values()))) if emb else (None, None)


def run():
    scaling, sweep = [], []
    for day in DAYS:
        for size in SIZES:
            p = load_day(*day, max_aircraft=size)
            ref, g = solvers.exact(p, LIMIT), solvers.greedy(p)
            sa = solvers.simulated(p, READS, SWEEPS, BEST)
            bqm = qubo.build(p, BEST)
            used, chain = qubits(bqm)
            row = dict(day=day, size=size, flights=len(p.flights), aircraft=len(p.aircraft),
                       variables=bqm.num_variables, couplings=bqm.num_interactions,
                       exact=ref.cost, proven=ref.proven, exact_s=ref.seconds,
                       greedy=g.cost, annealed=sa.cost, sa_s=sa.seconds, valid=sa.valid,
                       hits=sum(c <= ref.cost for c in sa.costs), reads=sa.reads,
                       qubits=used, longest_chain=chain,
                       late=p.late_minutes(sa.assign) if sa.assign else None)
            scaling.append(row)
            print(row, flush=True)
            if size in (7, None):
                for s in STRENGTHS:
                    r = solvers.simulated(p, 200, SWEEPS, s)
                    sweep.append(dict(day=day, size=size, strength=s, valid=r.valid, reads=r.reads,
                                      gap=r.cost and r.cost / ref.cost - 1))
    (OUT / "benchmark.json").write_text(
        json.dumps(dict(scaling=scaling, sweep=sweep), indent=1))


BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
    "ytick.color": GREY, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 160, "savefig.bbox": "tight"})


def plot_penalty(sweep):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    for size, color, label in ((None, BLUE, "Whole fleet"), (7, ORANGE, "7 busiest aircraft only")):
        rows = [r for r in sweep if r["size"] == size]
        valid = [100 * median(r["valid"] / r["reads"] for r in rows if r["strength"] == s)
                 for s in STRENGTHS]
        a.plot(STRENGTHS, valid, color=color, lw=2, marker="o", ms=6, label=label)
        # Cost is only comparable where every day produced a valid schedule.
        gaps = [(s, [100 * r["gap"] for r in rows if r["strength"] == s and r["gap"] is not None])
                for s in STRENGTHS]
        b.plot(*zip(*[(s, median(g)) for s, g in gaps if len(g) == len(DAYS)]),
               color=color, lw=2, marker="o", ms=6)
    a.set(title="Too weak: schedules break the rules", xlabel="Penalty strength",
          ylabel="Valid reads, median day (%)", ylim=(-3, 105))
    b.set(title="Too strong: real costs get drowned out", xlabel="Penalty strength",
          ylabel="Median extra cost (%)", xlim=a.get_xlim())
    b.set_ylim(bottom=0)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "penalty_strength.png")


def plot_scaling(rows):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    a.scatter([r["variables"] for r in rows], [100 * r["hits"] / r["reads"] for r in rows],
              s=45, color=BLUE, edgecolor="white", lw=1)
    a.set(title="Bigger days are harder to solve exactly", xlabel="QUBO variables",
          ylabel="Reads matching the reference (%)")
    a.set_ylim(bottom=-2)
    fit = [r for r in rows if r["qubits"]]
    b.scatter([r["variables"] for r in fit], [r["qubits"] for r in fit],
              s=45, color=BLUE, edgecolor="white", lw=1)
    b.axhline(4800, color=GREY, lw=1, ls="--")
    b.text(5, 4740, "Whole chip: 4,800 qubits", color=GREY, va="top", fontsize=9)
    b.set(title="Physical qubits needed", xlabel="QUBO variables", ylabel="Qubits",
          ylim=(0, 5400), xlim=(0, a.get_xlim()[1]))
    fig.savefig(OUT / "scaling.png")


def plot_schedule():
    p = load_day(9, 18)
    r = solvers.simulated(p, READS, SWEEPS, BEST)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True, layout="constrained")
    order = sorted(range(len(p.aircraft)), key=lambda a: (p.aircraft[a][1], p.aircraft[a][0]))
    colors = {"E190": ORANGE, "A319": BLUE}
    for ax, title, assign in ((axes[0], "Flown by the airline", p.actual),
                              (axes[1], "Found by annealing", r.assign)):
        for f, a in assign.items():
            fl = p.flights[f]
            ax.barh(order.index(a), (fl.back - fl.dep) / 60, left=fl.dep / 60, height=0.62,
                    color=colors[p.aircraft[a][1]], edgecolor="white", lw=1)
            ax.text((fl.dep + fl.back) / 120, order.index(a), fl.name[:3], color="white",
                    ha="center", va="center", fontsize=7.5)
        ax.set(title=title, xlabel="Hour of day",
               xticks=range(6, 25, 3))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), [" ".join(p.aircraft[a]) for a in order])
    axes[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()],
               [f"{k} ({s} seats)" for k, s in (("E190", 99), ("A319", 124))],
               loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "schedule.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if "--plot" not in sys.argv:
        run()
    data = json.loads((OUT / "benchmark.json").read_text())
    plot_penalty(data["sweep"])
    plot_scaling(data["scaling"])
    plot_schedule()
