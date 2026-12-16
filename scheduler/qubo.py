"""Problem <-> QUBO. Variable (f, a) is 1 when aircraft a flies flight f."""
from itertools import combinations

import dimod

from .problem import DELAY_COST


def build(problem, strength=1.0):
    """Penalties are sized per flight and scaled by `strength`.

    Only each flight's extra cost over its cheapest aircraft goes into the QUBO;
    the common part is a constant offset. That keeps the energy scale small, so
    real cost differences are not drowned out by the penalties.
    """
    F, A = range(len(problem.flights)), range(len(problem.aircraft))
    base = {f: min(problem.cost[f, a] for a in A) for f in F}
    spread = {f: max(problem.cost[f, a] for a in A) - base[f] for f in F}
    worst_delay = max((m or 0 for m in problem.pairs.values()), default=0) * DELAY_COST
    cover = {f: strength * (spread[f] + worst_delay + 1) for f in F}

    bqm = dimod.BinaryQuadraticModel("BINARY")
    for f in F:
        # cover * (1 - sum_a x[f,a])^2
        for a in A:
            bqm.add_linear((f, a), problem.cost[f, a] - base[f] - cover[f])
        for a, b in combinations(A, 2):
            bqm.add_quadratic((f, a), (f, b), 2 * cover[f])
        bqm.offset += cover[f] + base[f]
    for (f, g), late in problem.pairs.items():
        # An overlap must cost more than leaving either flight uncovered.
        w = 1.1 * min(cover[f], cover[g]) if late is None else late * DELAY_COST
        for a in A:
            bqm.add_quadratic((f, a), (g, a), w)
    return bqm


def decode(sample):
    """{flight: aircraft}, plus the flights given more than one aircraft."""
    assign, doubled = {}, []
    for (f, a), on in sample.items():
        if on:
            if f in assign:
                doubled.append(f)
            assign[f] = a
    return assign, doubled
