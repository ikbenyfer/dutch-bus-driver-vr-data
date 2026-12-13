"""Extract one playable region from a Geofabrik OpenStreetMap extract (.osm.pbf).

Usage:  python -I extract_osm.py <a.osm.pbf[,b.osm.pbf]> <out.json> [region]

Map data (c) OpenStreetMap contributors, ODbL 1.0.
Output (JSON):
  points  - tagged nodes in the box (signals, crossings, stops, trees, lamps ...)
  ways    - highway / railway / waterway / barrier ways with node ids + coordinates
  areas   - polygons (buildings, landuse, water, parks ...) incl. multipolygon relations
  routes  - route=bus relations touching the box, with ordered members
"""
import json
import sys

import osmium

REGIONS = {
    # south, west, north, east
    "haarlem": (52.352, 4.585, 52.418, 4.690),
    # 15 km around Haarlem centre (52.381, 4.637); build_region.py clips to the circle
    "haarlem15": (52.245, 4.416, 52.517, 4.858),
    # the whole province of Noord-Holland (the PBF only contains NH, so the box may overlap neighbours)
    "noordholland": (52.16, 4.48, 53.21, 5.36),
}
MARGIN = 0.03  # degrees: route member ways a bit outside the box are kept (for trimming later)

KEEP_TAGS = {
    "highway", "name", "ref", "oneway", "junction", "lanes", "lanes:forward", "lanes:backward", "maxspeed",
    "bridge", "tunnel", "layer", "psv", "bus", "access", "motor_vehicle", "lit", "surface", "service",
    "busway", "busway:left", "busway:right", "cycleway", "sidewalk", "crossing", "crossing:markings",
    "railway", "waterway", "building", "building:levels", "height", "roof:shape", "roof:levels", "min_height",
    "building:min_level", "building:colour", "building:material", "roof:colour", "landuse", "natural",
    "leisure", "amenity", "man_made", "area:highway", "place", "public_transport", "bench", "shelter", "bin",
    "route", "from", "to", "operator", "network", "colour", "type", "width", "area", "water", "traffic_signals",
    "direction", "traffic_signals:direction", "local_ref", "ref_name", "ref:IFOPT", "tactile_paving",
    "wheelchair", "departures_board", "passenger_information_display", "covered", "leaf_type", "denotation",
    "parking", "barrier", "highway:conditional", "zone:traffic", "maxspeed:type", "source:maxspeed",
}

POINT_KEYS = {"highway", "public_transport", "natural", "crossing", "railway", "traffic_signals", "barrier"}
WAY_KEYS = {"highway", "railway", "waterway", "barrier"}
AREA_KEYS = {"building", "landuse", "natural", "leisure", "amenity", "man_made", "area:highway", "place", "waterway", "water"}


def ftags(tags):
    return {t.k: t.v for t in tags if t.k in KEEP_TAGS}


class Handler(osmium.SimpleHandler):
    def __init__(self, box):
        super().__init__()
        self.s, self.w, self.n, self.e = box
        self.points, self.ways, self.areas, self.routes = [], [], [], []

    def inbox(self, lat, lon, m=0.0):
        return self.s - m <= lat <= self.n + m and self.w - m <= lon <= self.e + m

    def node(self, n):
        if not n.tags or not n.location.valid():
            return
        if not any(k in n.tags for k in POINT_KEYS):
            return
        if not self.inbox(n.location.lat, n.location.lon):
            return
        self.points.append({"id": n.id, "lat": n.location.lat, "lon": n.location.lon, "tags": ftags(n.tags)})

    def way(self, w):
        if not any(k in w.tags for k in WAY_KEYS):
            return
        coords, ids, inside = [], [], False
        for nd in w.nodes:
            if not nd.location.valid():
                return
            lat, lon = nd.location.lat, nd.location.lon
            coords.append((round(lat, 7), round(lon, 7)))
            ids.append(nd.ref)
            if not inside and self.inbox(lat, lon, MARGIN if "highway" in w.tags else 0.0):
                inside = True
        if inside:
            self.ways.append({"id": w.id, "tags": ftags(w.tags), "nodes": ids, "coords": coords})

    def area(self, a):
        if not any(k in a.tags for k in AREA_KEYS):
            return
        try:
            polys = []
            for outer in a.outer_rings():
                ring = [(round(p.lat, 7), round(p.lon, 7)) for p in outer]
                inners = [[(round(p.lat, 7), round(p.lon, 7)) for p in inner] for inner in a.inner_rings(outer)]
                polys.append({"outer": ring, "inner": inners})
        except Exception:  # noqa: BLE001 - broken geometry in the source data
            return
        if not polys:
            return
        ok = any(self.inbox(lat, lon) for p in polys for (lat, lon) in p["outer"][::4] + p["outer"][-1:])
        if not ok:
            return
        self.areas.append({"id": a.orig_id(), "rel": not a.from_way(), "tags": ftags(a.tags), "polys": polys})

    def relation(self, r):
        if r.tags.get("type") != "route" or r.tags.get("route") != "bus":
            return
        members = [(m.type, m.ref, m.role) for m in r.members]
        self.routes.append({"id": r.id, "tags": ftags(r.tags), "members": members})


def main():
    src, out = sys.argv[1], sys.argv[2]
    region = sys.argv[3] if len(sys.argv) > 3 else "haarlem"
    box = REGIONS[region]
    h = Handler(box)
    for f in src.split(","):  # several provinces: ways on the border are complete in both, dedupe by id
        h.apply_file(f, locations=True, idx="flex_mem")
        print("read", f)
    def dedupe(lst, key=lambda x: x["id"]):
        seen, out = set(), []
        for x in lst:
            k = key(x)
            if k not in seen:
                seen.add(k)
                out.append(x)
        return out
    h.points = dedupe(h.points)
    h.ways = dedupe(h.ways)
    h.areas = dedupe(h.areas, lambda a: (a["id"], a["rel"]))
    h.routes = dedupe(h.routes)
    # keep only routes that have at least one member way or stop inside the region
    way_ids = {w["id"] for w in h.ways}
    pt_ids = {p["id"] for p in h.points}
    s, w, n, e = box
    inside_ways = {wy["id"] for wy in h.ways if any(s <= la <= n and w <= lo <= e for la, lo in wy["coords"])}
    routes = [r for r in h.routes if any((t == "w" and ref in inside_ways) or (t == "n" and ref in pt_ids) for t, ref, _ in r["members"])]
    print(f"points {len(h.points)}  ways {len(h.ways)}  areas {len(h.areas)}  bus routes {len(routes)} (of {len(h.routes)} in file)")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"region": region, "bbox": box, "points": h.points, "ways": h.ways, "areas": h.areas, "routes": routes}, f)


if __name__ == "__main__":
    main()
