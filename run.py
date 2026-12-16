"""Schedule one real day of the 2013 US Airways Shuttle.

    python run.py                                  # simulated annealing, 18 Sept 2013
    python run.py --date 11-13 --aircraft 5        # smaller problem: 5 busiest aircraft
    python run.py --ground N767UW                  # an aircraft breaks down
    python run.py --solver sqa --aircraft 5        # simulated quantum annealing (slow)
    python run.py --solver qpu --aircraft 3        # real D-Wave hardware (needs `dwave setup`)
"""
import argparse
import json
import time
from pathlib import Path

from scheduler import solvers
from scheduler.problem import load_day


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="09-18", help="MM-DD in 2013")
    p.add_argument("--aircraft", type=int, help="keep only the N busiest aircraft")
    p.add_argument("--ground", nargs="+", default=[], metavar="TAIL")
    p.add_argument("--solver", choices=["sim", "sqa", "qpu", "hybrid"], default="sim")
    p.add_argument("--reads", type=int, help="default 500, or 100 for sqa")
    p.add_argument("--strength", type=float, default=0.8, help="penalty strength")
    o = p.parse_args()

    try:
        prob = load_day(*map(int, o.date.split("-")), o.aircraft, o.ground)
    except ValueError as e:
        p.error(str(e))
    print(f"{len(prob.flights)} flights, {len(prob.aircraft)} aircraft, "
          f"{len(prob.cost)} QUBO variables\n")
    if o.solver == "qpu":
        res, raw = solvers.quantum(prob, o.reads or 500, strength=o.strength)
        path = Path("results") / f"qpu_{o.date}_{time.strftime('%Y%m%dT%H%M%S')}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(raw.to_serializable(), default=str))
        print(f"Raw hardware data saved to {path}")
    elif o.solver == "sqa":
        res = solvers.simulated_quantum(prob, o.reads or 100, strength=o.strength)
    elif o.solver == "hybrid":
        res = solvers.hybrid(prob, o.strength)
    else:
        res = solvers.simulated(prob, o.reads or 500, strength=o.strength)

    ref, greedy = solvers.exact(prob), solvers.greedy(prob)
    rows = [("Greedy", greedy), ("CP-SAT" + (" (proven optimal)" if ref.proven else ""), ref),
            (f"Annealing ({o.solver}, {res.valid}/{res.reads} reads valid)", res)]
    for name, r in rows:
        cost = f"${r.cost:,}" if r.assign else "no valid schedule"
        print(f"{name:<44}{cost:>18}{r.seconds:>9.2f}s")
    if not res.assign:
        return
    print(f"\nBest annealed schedule, {prob.late_minutes(res.assign)} min late in total:")
    for a, (tail, kind) in enumerate(prob.aircraft):
        legs = [prob.flights[f] for f in sorted(res.assign) if res.assign[f] == a]
        print(f"  {tail} {kind}  " + ("  ".join(
            f"{x.dep // 60:02d}:{x.dep % 60:02d} {x.name}" for x in legs) or "spare"))


if __name__ == "__main__":
    main()
