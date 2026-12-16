"""Rebuild us_shuttle_2013.csv from the CC0 `nycflights13` package (US BTS on-time data).

    pip install nycflights13 pandas && python data/extract.py
"""
from pathlib import Path

import nycflights13 as nyc

f = nyc.flights
f = f[(f.carrier == "US") & (f.origin == "LGA") & f.dest.isin(["BOS", "DCA"])]
f = f.dropna(subset=["tailnum"]).merge(nyc.planes[["tailnum", "model"]], on="tailnum")


def minutes(hhmm):
    return hhmm // 100 * 60 + hhmm % 100


# LGA, BOS and DCA share a time zone, so scheduled times subtract directly.
out = f[["month", "day", "tailnum", "model", "flight", "dest"]].copy()
out["dep"] = minutes(f.sched_dep_time)
out["block"] = (minutes(f.sched_arr_time) - out.dep) % 1440
out = out.sort_values(["month", "day", "dep", "flight"])
out.to_csv(Path(__file__).with_name("us_shuttle_2013.csv"), index=False)
print(len(out), "flights")
