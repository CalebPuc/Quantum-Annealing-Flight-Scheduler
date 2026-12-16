"""Annealers (simulated, simulated quantum, D-Wave QPU, D-Wave hybrid) and two
classical baselines."""
import time
from dataclasses import dataclass

import numpy as np

from . import qubo
from .problem import DELAY_COST


@dataclass
class Result:
    assign: dict | None    # best valid schedule, or None
    cost: float | None
    seconds: float
    valid: int = 0         # annealing reads that gave a valid schedule
    reads: int = 0
    costs: tuple = ()      # cost of every valid read
    proven: bool = False   # exact solver proved this optimal


def rate(problem, sampleset, seconds):
    """Score every read against the original problem, not the QUBO energy."""
    best, best_cost, valid, reads, costs = None, None, 0, 0, []
    for d in sampleset.data(["sample", "num_occurrences"]):
        reads += int(d.num_occurrences)
        assign, doubled = qubo.decode(d.sample)
        cost, bad = problem.score(assign)
        if doubled or bad:
            continue
        valid += int(d.num_occurrences)
        costs += [cost] * int(d.num_occurrences)
        if best is None or cost < best_cost:
            best, best_cost = assign, cost
    return Result(best, best_cost, seconds, valid, reads, tuple(costs))


def simulated(problem, reads=500, sweeps=2000, strength=1.0, seed=0):
    from dwave.samplers import SimulatedAnnealingSampler
    bqm = qubo.build(problem, strength)
    t = time.perf_counter()
    ss = SimulatedAnnealingSampler().sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    return rate(problem, ss, time.perf_counter() - t)


def simulated_quantum(problem, reads=100, sweeps=1000, strength=0.8, seed=0,
                      beta=20.0, gamma=0.5):
    """Simulated *quantum* annealing: path-integral Monte Carlo on an ordinary computer.

    Models qubits in a transverse field, the quantum term that lets them flip. As on a
    quantum annealer, temperature stays fixed while that field ramps from full to zero
    and the problem ramps from zero to full. It reproduces the equilibrium behavior of
    the quantum system, not its exact real-time dynamics, and has no hardware noise.

    beta (inverse temperature) and gamma (starting field) are relative to the largest
    coupling. They were tuned on 12 June 2013, which is not a benchmark day.
    """
    from dwave.samplers import PathIntegralAnnealingSampler
    bqm = qubo.build(problem, strength).change_vartype("SPIN", inplace=False)
    # Same scaling idea as D-Wave hardware: fields may be 4x larger than couplings.
    scale = max(max(map(abs, bqm.quadratic.values())), max(map(abs, bqm.linear.values())) / 4)
    u = np.linspace(0, 1, sweeps)
    t = time.perf_counter()
    ss = PathIntegralAnnealingSampler().sample(
        bqm, num_reads=reads, seed=seed, beta_schedule_type="custom", num_sweeps_per_beta=1,
        Hp_field=beta * u / scale, Hd_field=beta * gamma * (1 - u))
    ss = ss.change_vartype("BINARY", inplace=False)
    return rate(problem, ss, time.perf_counter() - t)


def quantum(problem, reads=1000, anneal_us=100, strength=1.0, sampler=None):
    """Run on a D-Wave QPU. Needs Leap API access and `dwave setup`.
    Returns (Result, raw sampleset) so the hardware data can be archived."""
    from dwave.system import DWaveSampler, EmbeddingComposite
    bqm = qubo.build(problem, strength)
    t = time.perf_counter()
    ss = EmbeddingComposite(sampler or DWaveSampler()).sample(
        bqm, num_reads=reads, annealing_time=anneal_us,
        label="flight scheduler", return_embedding=True)
    ss.resolve()
    return rate(problem, ss, time.perf_counter() - t), ss


def hybrid(problem, strength=1.0):
    from dwave.system import LeapHybridSampler
    t = time.perf_counter()
    ss = LeapHybridSampler().sample(qubo.build(problem, strength), label="flight scheduler")
    ss.resolve()
    return rate(problem, ss, time.perf_counter() - t)


def greedy(problem):
    """Give each flight, in departure order, the aircraft that adds least cost."""
    t = time.perf_counter()
    assign = {}
    for f in range(len(problem.flights)):
        best = None
        for a in range(len(problem.aircraft)):
            late = [problem.pairs.get((e, f), 0) for e, b in assign.items() if b == a]
            if None in late:
                continue
            add = problem.cost[f, a] + sum(late) * DELAY_COST
            if best is None or add < best[0]:
                best = add, a
        if best is None:
            return Result(None, None, time.perf_counter() - t)
        assign[f] = best[1]
    return Result(assign, problem.score(assign)[0], time.perf_counter() - t)


def exact(problem, limit=30):
    """Google OR-Tools CP-SAT: the reference every annealer is measured against."""
    from ortools.sat.python import cp_model
    t = time.perf_counter()
    m = cp_model.CpModel()
    x = {k: m.new_bool_var("") for k in problem.cost}
    A = range(len(problem.aircraft))
    terms = [c * x[k] for k, c in problem.cost.items()]
    for f in range(len(problem.flights)):
        m.add_exactly_one(x[f, a] for a in A)
    # Same-type aircraft are interchangeable: only use the next one once the
    # previous one is flying. Cuts out mirrored copies of the same schedule.
    by_type = {}
    for a in A:
        by_type.setdefault(problem.aircraft[a][1], []).append(a)
    for group in by_type.values():
        for a, b in zip(group, group[1:]):
            for f in range(len(problem.flights)):
                m.add(sum(x[e, a] for e in range(f)) >= x[f, b])
    for (f, g), late in problem.pairs.items():
        if late is None:
            for a in A:
                m.add_at_most_one(x[f, a], x[g, a])
        else:
            same = m.new_bool_var("")
            for a in A:
                m.add(same >= x[f, a] + x[g, a] - 1)
            terms.append(late * DELAY_COST * same)
    m.minimize(sum(terms))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = limit
    status = s.solve(m)
    sec = time.perf_counter() - t
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Result(None, None, sec, proven=status == cp_model.INFEASIBLE)
    assign = {f: a for (f, a), v in x.items() if s.value(v)}
    return Result(assign, problem.score(assign)[0], sec, proven=status == cp_model.OPTIMAL)
