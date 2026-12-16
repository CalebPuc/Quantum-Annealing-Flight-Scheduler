import csv
from itertools import product

import dimod
import numpy as np
import pytest

from scheduler import qubo, solvers
from scheduler.problem import CSV, Flight, Problem, load_day

DAY = (9, 18)


@pytest.mark.parametrize("day", [1, 7, 8, 14, 15, 21, 22, 28])
def test_qubo_minimum_is_the_best_schedule(day):
    """Brute force every assignment and every bitstring on small real cases."""
    p = load_day(1, day, max_aircraft=3)
    p = Problem(p.flights[:6], p.aircraft, {})
    n_f, n_a = len(p.flights), len(p.aircraft)
    scored = (p.score(dict(enumerate(c))) for c in product(range(n_a), repeat=n_f))
    brute = min((cost for cost, bad in scored if not bad), default=None)
    assert brute is not None
    best = dimod.ExactSolver().sample(qubo.build(p)).first
    assign, doubled = qubo.decode(best.sample)
    assert not doubled and p.score(assign) == (brute, [])
    assert best.energy == pytest.approx(brute)
    assert solvers.exact(p).cost == brute


def test_energy_equals_cost_for_valid_schedule():
    p = load_day(*DAY)
    sample = {(f, a): int(p.actual[f] == a) for f, a in p.cost}
    assert qubo.build(p).energy(sample) == pytest.approx(p.score(p.actual)[0])


def test_airline_schedules_are_feasible_in_the_model():
    """The model's timing rules should accept what the airline really flew."""
    with open(CSV) as fh:
        days = sorted({(int(r["month"]), int(r["day"])) for r in csv.DictReader(fh)})
    problems = [load_day(*d) for d in days]
    ok = sum(not p.score(p.actual)[1] for p in problems)
    assert ok / len(days) > 0.9


def test_violations_are_caught():
    flights = [Flight("X1", 600, 70, 90), Flight("X2", 610, 70, 90)]
    p = Problem(flights, [("N1", "E190")], {})
    assert p.score({0: 0})[1] == ["X2 not covered"]
    assert p.score({0: 0, 1: 0})[1] == ["X1/X2 overlap"]


def test_knock_on_delay():
    # X1 is ready again at 800, so X2 (790) leaves 10 late and is ready at 1000,
    # which makes X3 (990) 10 late too.
    flights = [Flight("X1", 600, 70, 90), Flight("X2", 790, 70, 90), Flight("X3", 990, 70, 90)]
    p = Problem(flights, [("N1", "E190")], {})
    assert p.late_minutes({0: 0, 1: 0, 2: 0}) == 10 + 10


def test_grounding_an_aircraft_keeps_its_flights():
    p = load_day(*DAY)
    q = load_day(*DAY, grounded=[p.aircraft[0][0]])
    assert len(q.flights) == len(p.flights) and len(q.aircraft) == len(p.aircraft) - 1


def test_quantum_path_with_mock_hardware():
    """Exercises embedding, submission and decoding without a D-Wave account."""
    from dwave.system.testing import MockDWaveSampler
    p = load_day(1, 8, max_aircraft=2)
    p = Problem(p.flights[:4], p.aircraft, {})
    result, raw = solvers.quantum(p, reads=20, sampler=MockDWaveSampler())
    assert result.reads == 20 and len(raw.variables) == len(p.cost)


@pytest.mark.parametrize("field", [0.5, 1.5])
def test_quantum_simulation_matches_exact_physics(field):
    """Three qubits are few enough to solve the quantum equations exactly."""
    from dwave.samplers import PathIntegralAnnealingSampler
    h, J = {0: 0.4, 1: -0.3, 2: 0.1}, {(0, 1): 0.7, (1, 2): -0.5, (0, 2): 0.3}
    z, x = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])

    def op(m, i):
        return np.kron(np.kron(*(m if k == i else np.eye(2) for k in (0, 1))),
                       m if i == 2 else np.eye(2))

    H = (sum(v * op(z, i) for i, v in h.items())
         + sum(v * op(z, i) @ op(z, j) for (i, j), v in J.items())
         - field * sum(op(x, i) for i in range(3)))
    energy, states = np.linalg.eigh(H)
    prob = states**2 @ np.exp(-energy)
    exact = [prob @ np.diag(op(z, i)) / prob.sum() for i in range(3)]

    ss = PathIntegralAnnealingSampler().sample_ising(
        h, J, num_reads=20000, seed=1, beta_schedule_type="custom",
        Hp_field=[1.0], Hd_field=[field], num_sweeps_per_beta=200)
    col = [list(ss.variables).index(i) for i in range(3)]
    assert ss.record.sample[:, col].mean(axis=0) == pytest.approx(exact, abs=0.03)
