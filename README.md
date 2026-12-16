# Quantum Annealing Flight Scheduler

Assigns aircraft to a day of real airline flights by writing the problem as a QUBO and
solving it with annealing, then checks the answer against an exact classical solver.

![Schedules for 18 September 2013](results/schedule.png)

The test case is the 2013 **US Airways Shuttle** from New York LaGuardia to Boston and
Washington: about 30 round trips on a weekday, flown by 9 to 14 aircraft. Real tail
numbers flew out and back all day, so the problem is realistic but small enough for
today's annealing hardware.

## Results

30 test problems: six Wednesdays, five fleet sizes each, 500 annealing reads per problem.

- **Annealing found the optimum in all 22 problems where the optimum is proven.** In the
  other 8, where CP-SAT ran out of its 20 seconds, it came within 0.7% of CP-SAT's best.
- **Penalty strength makes or breaks it.** Too weak and every schedule breaks the rules;
  too strong and the annealer stops caring about cost. The best setting depends on how
  tight the day is, so one value does not suit every day.

  ![Effect of penalty strength](results/penalty_strength.png)

- **There is no quantum advantage here.** CP-SAT was as good or better on cost every time.
  As problems grow, very few reads hit the best schedule.
- **Qubit cost grows fast.** 279 variables need about 2,200 physical qubits on an ideal
  Advantage2-style chip, because each variable becomes a chain of up to 18 qubits. Above
  300 variables, no layout was found within 30 seconds.

  ![Scaling](results/scaling.png)

The results above use *simulated* annealing, a classical algorithm.

### Adding a quantum simulation

The same flights were also solved with *simulated quantum annealing* (path-integral Monte
Carlo). It runs on an ordinary computer but models qubits in a transverse field, the
effect a quantum annealer relies on. A test checks the simulator against the exact
quantum solution for three qubits.

![Simulated against simulated quantum annealing](results/annealers.png)

With equal reads and sweeps (100 and 1,000) on 24 problems:

- **Valid reads were cheaper with the quantum simulation**: typically 1.7% above the
  reference for the whole fleet, against 2.3%. Its best schedule was better on 8 problems,
  equal on 13 and worse on 3.
- **But fewer of its reads were valid**: a median of 94% against 100% for the whole fleet.
- **And it ran 57 to 206 times slower.** Simulated annealing with more reads and sweeps
  (500 and 2,000) took about 7 seconds at most, and matched or beat it on all 24.

So this is no evidence of quantum speedup. The simulation reproduces equilibrium quantum
behavior, not the real-time dynamics or noise of a physical chip, and its run time says
nothing about how fast hardware would be.

**Not done yet:** the D-Wave hardware path is written and tested against D-Wave's mock
sampler, but has not been run on a real quantum computer.

## Formulation

`x[f,a] = 1` if aircraft `a` flies round trip `f`.

```
minimize   Σ extra_cost[f,a] · x[f,a]          flying cost + passengers left behind
         + Σ late[f,g] · x[f,a] · x[g,a]       tight turnaround, so g leaves late
         + Σ P[f] · (1 − Σₐ x[f,a])²           every flight gets exactly one aircraft
         + Σ 1.1·min(P[f],P[g]) · x[f,a]·x[g,a]   overlapping flights need two aircraft
```

Two choices that helped:

- Only the *extra* cost over each flight's cheapest aircraft enters the QUBO. The rest is
  a constant, so energy differences stay large relative to the penalties.
- `P[f]` is set per flight from its own cost range, not one global worst case.

Every annealing read is scored against the original problem, never by QUBO energy alone.

## Run it

```
pip install -r requirements.txt
python run.py                       # schedule 18 Sept 2013
python run.py --ground N767UW       # an aircraft breaks down; cover its flights
python run.py --solver sqa --aircraft 5   # simulated quantum annealing (slow)
python -m pytest                    # tests
python benchmark.py                 # regenerate all results (about 15 min)
python compare_annealers.py         # simulated vs simulated quantum (about 30 min)
```

On real hardware, with D-Wave Leap API access:

```
dwave setup
python run.py --solver qpu --aircraft 3    # start small: 36 variables, about 50 qubits
```

Raw hardware output is saved to `results/`.

## What is real and what is assumed

| | Source |
|---|---|
| Flights, times, tail numbers, aircraft types | Real: US BTS on-time data, via the CC0 `nycflights13` package |
| Seats per type | US Airways' 2013 cabin layouts |
| Return time to LaGuardia | Estimated: twice the scheduled flight time, plus 30 minutes at the far end |
| Passenger counts | **Synthetic**; not public per flight |
| Hourly, delay and lost-seat costs | **Illustrative** |

Because demand and costs are made up, the dollar totals only compare solvers with each
other. They say nothing about how well the airline did.

The timing rules do hold up: they accept the schedule the airline really flew on 359 of
364 days, and predict no turnaround delay on 324.

**Limits:** crews, maintenance and gates are ignored. The optimizer sees delays between
pairs of flights; knock-on delay across a whole day is simulated afterwards as a check.
The default penalty (0.8) was chosen on the same days used in the benchmark. The quantum
simulation's own settings were tuned on a separate day (12 June 2013).

## Layout

```
scheduler/problem.py    data loading, costs, scoring
scheduler/qubo.py       QUBO construction and decoding
scheduler/solvers.py    simulated, simulated quantum, QPU and hybrid annealing;
                        CP-SAT; greedy
run.py                  command line
benchmark.py  compare_annealers.py    experiments
tests/                  includes a brute-force check of the QUBO on small cases
```
