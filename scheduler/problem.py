"""The scheduling problem: real US Airways Shuttle days, and how a schedule is scored."""
import csv
import zlib
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from pathlib import Path

import numpy as np

CSV = Path(__file__).parent.parent / "data" / "us_shuttle_2013.csv"

AWAY_TURN = 30     # minutes on the ground at BOS/DCA before flying back
HUB_TURN = 30      # minutes on the ground at LGA before the next departure
MAX_DELAY = 45     # a turnaround that would run later than this is not allowed
DELAY_COST = 75    # $ per minute late             (illustrative)
SPILL_COST = 150   # $ per passenger without a seat (illustrative)

# type: (seats in US Airways service, $ per block hour). Hourly costs are illustrative.
FLEET = {"E190": (99, 3000), "A319": (124, 3900), "A320": (150, 4200), "A321": (187, 4900)}


def aircraft_type(model):
    if model.startswith("ERJ 190"):
        return "E190"
    return model[:4] if model[:4] in FLEET else None


@dataclass(frozen=True)
class Flight:
    name: str
    dep: int      # minutes after midnight, leaving LGA
    block: int    # scheduled gate-to-gate minutes, one way
    pax: int      # synthetic demand

    @property
    def back(self):
        """When the aircraft is back at LGA after the round trip."""
        return self.dep + 2 * self.block + AWAY_TURN


@dataclass
class Problem:
    flights: list     # [Flight], in departure order
    aircraft: list    # [(tail number, type)]
    actual: dict      # flight index -> aircraft index the airline really used

    @cached_property
    def cost(self):
        """cost[f, a]: flying the round trip plus passengers who do not fit."""
        c = {}
        for f, fl in enumerate(self.flights):
            for a, (_, kind) in enumerate(self.aircraft):
                seats, hourly = FLEET[kind]
                c[f, a] = round(2 * fl.block / 60 * hourly
                                + max(0, fl.pax - seats) * SPILL_COST)
        return c

    @cached_property
    def pairs(self):
        """pairs[f, g]: minutes late if one aircraft flies f then g, None if impossible.
        Pairs that do not interact are left out."""
        out = {}
        for (f, a), (g, b) in combinations(enumerate(self.flights), 2):
            late = max(0, a.back + HUB_TURN - b.dep)
            if late:
                out[f, g] = late if late <= MAX_DELAY else None
        return out

    def score(self, assign):
        """(cost, violations) for {flight: aircraft}, computed without the QUBO."""
        bad = [f"{fl.name} not covered" for f, fl in enumerate(self.flights) if f not in assign]
        total = sum(self.cost[f, a] for f, a in assign.items())
        for (f, g), late in self.pairs.items():
            if f in assign and assign[f] == assign.get(g):
                if late is None:
                    bad.append(f"{self.flights[f].name}/{self.flights[g].name} overlap")
                else:
                    total += late * DELAY_COST
        return total, bad

    def late_minutes(self, assign):
        """Total minutes late with knock-on delays simulated leg by leg.
        The optimizer only sees flight pairs, so this checks that approximation."""
        ready, total = {}, 0
        for f in sorted(assign, key=lambda f: self.flights[f].dep):
            fl, a = self.flights[f], assign[f]
            late = max(0, ready.get(a, 0) - fl.dep)
            ready[a] = fl.back + late + HUB_TURN
            total += late
        return total


def load_day(month, day, max_aircraft=None, grounded=()):
    """One real day. `max_aircraft` keeps only the N busiest aircraft and their flights;
    `grounded` removes tail numbers but keeps their flights, which others must cover."""
    with open(CSV) as fh:
        rows = [r for r in csv.DictReader(fh)
                if int(r["month"]) == month and int(r["day"]) == day and aircraft_type(r["model"])]
    if not rows:
        raise ValueError(f"no shuttle flights on {month}/{day}")
    use = Counter(r["tailnum"] for r in rows)
    tails = sorted(use, key=lambda t: (-use[t], t))[:max_aircraft]
    kind = {r["tailnum"]: aircraft_type(r["model"]) for r in rows}
    # Passenger counts are not public per flight, so they are drawn at random
    # (fixed per day), independent of which aircraft the airline used.
    rng = np.random.default_rng(zlib.crc32(f"{month}-{day}".encode()))
    flights, flown = [], []
    for r in rows:
        dep = int(r["dep"])
        peak = 25 if dep < 600 or 960 <= dep < 1140 else 0
        pax = int(np.clip(rng.normal(85 + peak, 25), 20, 187))
        if r["tailnum"] in tails:
            flights.append(Flight(f"{r['dest']}{r['flight']}", dep, int(r["block"]), pax))
            flown.append(r["tailnum"])
    missing = set(grounded) - set(tails)
    if missing:
        raise ValueError(f"not flying that day: {', '.join(sorted(missing))}")
    aircraft = [(t, kind[t]) for t in tails if t not in grounded]
    index = {t: a for a, (t, _) in enumerate(aircraft)}
    actual = {f: index[t] for f, t in enumerate(flown) if t in index}
    return Problem(flights, aircraft, actual)
