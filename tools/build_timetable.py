"""Extract real bus timetables for a region from the Dutch national GTFS feed (OVapi, gtfs-nl.zip).

Usage:  python -I build_timetable.py <gtfs-nl.zip> <out.json> [region]

Picks one representative weekday (the first Tuesday in the feed's validity) and keeps, for every bus
trip that serves at least two stops in the region, the ordered list of (stop_id, departure seconds).
The result is matched to the OpenStreetMap routes by build_region.py.
"""
import csv
import datetime
import io
import json
import sys
import zipfile
from collections import defaultdict

REGIONS = {"haarlem": (52.352, 4.585, 52.418, 4.690), "haarlem15": (52.245, 4.416, 52.517, 4.858),
           "noordholland": (52.16, 4.48, 53.21, 5.36)}


def rows(z, name):
    with z.open(name) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))


def secs(t):
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def main():
    src, out = sys.argv[1], sys.argv[2]
    region = sys.argv[3] if len(sys.argv) > 3 else "haarlem"
    s, w, n, e = REGIONS[region]
    z = zipfile.ZipFile(src)
    stops = {}
    for r in rows(z, "stops.txt"):
        try:
            la, lo = float(r["stop_lat"]), float(r["stop_lon"])
        except ValueError:
            continue
        if s - 0.002 <= la <= n + 0.002 and w - 0.003 <= lo <= e + 0.003:
            stops[r["stop_id"]] = [la, lo, r["stop_name"]]
    print("stops in region", len(stops))
    routes = {}
    agencies = {r["agency_id"]: r["agency_name"] for r in rows(z, "agency.txt")}
    for r in rows(z, "routes.txt"):
        if r.get("route_type") in ("3", "700", "702", "704", "715"):
            routes[r["route_id"]] = (r["route_short_name"], agencies.get(r.get("agency_id", ""), ""))
    # service dates: pick the first Tuesday that has services
    dates = defaultdict(set)
    for r in rows(z, "calendar_dates.txt"):
        if r["exception_type"] == "1":
            dates[r["date"]].add(r["service_id"])
    day = None
    for d in sorted(dates):
        dt = datetime.datetime.strptime(d, "%Y%m%d")
        if dt.weekday() == 1 and len(dates[d]) > 100:
            day = d
            break
    day = day or max(dates, key=lambda d: len(dates[d]))
    services = dates[day]
    print("timetable day", day, "services", len(services))
    trips = {}
    for r in rows(z, "trips.txt"):
        if r["route_id"] in routes and r["service_id"] in services:
            trips[r["trip_id"]] = routes[r["route_id"]][0]
    print("bus trips that day", len(trips))
    seq = defaultdict(list)
    for r in rows(z, "stop_times.txt"):
        if r["stop_id"] in stops and r["trip_id"] in trips:
            t = r["departure_time"] or r["arrival_time"]
            if t:
                seq[r["trip_id"]].append((int(r["stop_sequence"]), r["stop_id"], secs(t)))
    lines = defaultdict(list)
    for tid, lst in seq.items():
        if len(lst) < 2:
            continue
        lst.sort()
        lines[trips[tid]].append([[sid, sec] for _, sid, sec in lst])
    used = {sid for ls in lines.values() for t in ls for sid, _ in t}
    ops = sorted({a for _, a in routes.values() if a})
    info = f"GTFS OVapi {day[:4]}-{day[4:6]}-{day[6:]}"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"info": info, "stops": {k: v for k, v in stops.items() if k in used}, "lines": lines}, f)
    print("lines", len(lines), "trips", sum(len(v) for v in lines.values()))


if __name__ == "__main__":
    main()
