"""Simulated annealing against simulated *quantum* annealing on the benchmark days.

Both get the same QUBO, the same number of reads and the same number of sweeps.

    python compare_annealers.py          # about 30 minutes on two cores
    python compare_annealers.py --plot   # redraw from results/annealers.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from benchmark import BEST, BLUE, DAYS, ORANGE   # also applies the chart style
from scheduler import solvers
from scheduler.problem import load_day

OUT = Path(__file__).parent / "results"
SIZES, READS, SWEEPS = [3, 5, 7, None], 100, 1000


def trial(job):
    day, size = job
    p = load_day(*day, max_aircraft=size)
    ref = solvers.exact(p, 20)
    row = dict(day=day, size=size, variables=len(p.cost), reference=ref.cost, proven=ref.proven)
    for name, solve in (("sa", solvers.simulated), ("sqa", solvers.simulated_quantum)):
        r = solve(p, reads=READS, sweeps=SWEEPS, strength=BEST)
        row[name] = dict(valid=r.valid, best=r.cost, seconds=r.seconds, costs=r.costs)
    return row


def run():
    rows = []
    with Pool(2) as pool:
        for row in pool.imap_unordered(trial, [(d, s) for s in SIZES for d in DAYS]):
            rows.append(row)
            print({k: {a: b for a, b in v.items() if a != "costs"} if isinstance(v, dict) else v
                   for k, v in row.items()}, flush=True)
            (OUT / "annealers.json").write_text(json.dumps(rows, indent=1))


def plot(rows):
    names = ["3 busiest", "5 busiest", "7 busiest", "Whole fleet"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
    for ax, title, ylab, stat in (
            (axes[0], "Reads that follow every rule", "Median day (%)",
             lambda r, n: 100 * r[n]["valid"] / READS),
            (axes[1], "Typical cost of a valid read", "Above reference, median day (%)",
             lambda r, n: 100 * (median(r[n]["costs"]) / r["reference"] - 1)
             if r[n]["costs"] else None)):
        for k, (n, color, label) in enumerate((("sa", BLUE, "Simulated annealing"),
                                               ("sqa", ORANGE, "Simulated quantum annealing"))):
            for i, size in enumerate(SIZES):
                v = [stat(r, n) for r in rows if r["size"] == size]
                v = [x for x in v if x is not None]
                if v:
                    ax.bar(i + (k - 0.5) * 0.36, median(v), width=0.33, color=color,
                           label=label if ax is axes[0] and i == 0 else None)
                    ax.scatter([i + (k - 0.5) * 0.36] * len(v), v, s=12, color="#191919",
                               alpha=0.55, lw=0, zorder=3)
        ax.set(title=title, ylabel=ylab, xlabel="Aircraft kept", ylim=(0, None))
        ax.set_xticks(range(len(SIZES)), names)
        ax.grid(axis="x", visible=False)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(OUT / "annealers.png")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot(json.loads((OUT / "annealers.json").read_text()))
