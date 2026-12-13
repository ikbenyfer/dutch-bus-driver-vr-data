"""Build the offline region pack for Dutch Bus Driver VR from extracted OpenStreetMap data.

Usage:  python -I build_region.py <osm_region.json> <timetable.json|-> <out_dir>

Writes
  <out_dir>/StreamingAssets/Maps/<region>.ybus  binary pack, tiles gzip-compressed (format: see Assets/Scripts/World/WorldPack.cs)
  <out_dir>/Resources/Maps/<region>_map.png   2D map for the VR map table and the cockpit navigation screen

Everything is derived from real data (OpenStreetMap, ODbL). Where OSM has no value the defaults used
are marked in the pack (e.g. 'maxspeed estimated') so the game never presents a guess as fact.
"""
import gzip
import hashlib
import io
import json
import math
import os
import struct
import sys
from collections import defaultdict

import mapbox_earcut as earcut
import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

TILE = 250.0
CENTRES = {"haarlem15": (52.3810, 4.6370)}
RADIUS = {"haarlem15": 15000.0}
VERSION = 2

# ------------------------------------------------------------------ road classification
ROAD_TYPES = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
              "living_street", "service", "busway", "cycleway", "footway", "pedestrian", "path", "steps", "track"]
RT = {n: i for i, n in enumerate(ROAD_TYPES)}
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
            "living_street", "service", "busway"}
DEFAULT_SPEED = {"motorway": 100, "trunk": 80, "primary": 50, "secondary": 50, "tertiary": 50, "unclassified": 50,
                 "residential": 30, "living_street": 15, "service": 15, "busway": 50}


def road_type(t):
    h = t.get("highway", "")
    if h.endswith("_link"):
        h = h[:-5]
    if h in ("bus_guideway",):
        h = "busway"
    if h == "road":
        h = "unclassified"
    if h in ("bridleway",):
        h = "path"
    return h if h in RT else None


def lanes_of(t, h, oneway):
    try:
        n = int(t.get("lanes", "").split(";")[0])
        if n > 0:
            return min(n, 6)
    except ValueError:
        pass
    if h in ("motorway", "trunk"):
        return 2 if oneway else 4
    if h in ("service", "living_street"):
        return 1 if oneway else 2
    if h == "busway":
        return 1 if oneway else 2
    return 1 if oneway else 2


def width_of(t, h, lanes, oneway):
    try:
        w = float(t.get("width", "").replace("m", "").strip())
        if 1.0 < w < 40:
            return w
    except ValueError:
        pass
    if h in DRIVABLE:
        lane = {"motorway": 3.6, "trunk": 3.5, "primary": 3.3, "secondary": 3.2, "tertiary": 3.1, "busway": 3.4,
                "service": 3.0, "living_street": 2.6, "residential": 2.75, "unclassified": 2.9}[h]
        return lanes * lane + (0.6 if h in ("motorway", "trunk", "primary") else 0.3)
    return {"cycleway": 2.4, "footway": 1.8, "pedestrian": 4.0, "path": 1.6, "steps": 1.5, "track": 3.0}[h]


def speed_of(t, h):
    v = t.get("maxspeed", "")
    try:
        return int(v.split()[0]), False
    except (ValueError, IndexError):
        pass
    if v in ("NL:urban",):
        return 50, False
    if v in ("NL:rural",):
        return 80, False
    if v in ("walk", "NL:walk"):
        return 15, False
    return DEFAULT_SPEED.get(h, 30), True


# ------------------------------------------------------------------ binary helpers
class W:
    def __init__(self):
        self.b = io.BytesIO()

    def i32(self, v): self.b.write(struct.pack("<i", int(v)))
    def u8(self, v): self.b.write(struct.pack("<B", int(v) & 0xFF))
    def i8(self, v): self.b.write(struct.pack("<b", max(-128, min(127, int(v)))))
    def i16(self, v): self.b.write(struct.pack("<h", int(v)))
    def f32(self, v): self.b.write(struct.pack("<f", float(v)))
    def f64(self, v): self.b.write(struct.pack("<d", float(v)))

    def str(self, s):
        data = s.encode("utf-8")
        n = len(data)
        while True:  # .NET BinaryReader 7-bit length prefix
            bt = n & 0x7F
            n >>= 7
            if n:
                self.b.write(bytes([bt | 0x80]))
            else:
                self.b.write(bytes([bt]))
                break
        self.b.write(data)

    def raw(self, data): self.b.write(data)


class Strings:
    def __init__(self):
        self.list, self.idx = [""], {"": 0}

    def get(self, s):
        s = s or ""
        if s not in self.idx:
            self.idx[s] = len(self.list)
            self.list.append(s)
        return self.idx[s]


def hcol(seed, palette):
    h = int(hashlib.md5(str(seed).encode()).hexdigest()[:8], 16)
    c = palette[h % len(palette)]
    jitter = ((h >> 8) % 100) / 100.0 * 0.08 - 0.04
    return tuple(max(0.0, min(1.0, x + jitter)) for x in c)


def hrand(seed):
    return int(hashlib.md5(str(seed).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


# ------------------------------------------------------------------ mesh accumulation per tile
# materials (must match WorldPack.cs)
M_GROUND, M_AREA, M_PATH, M_ROAD, M_MARK, M_FACADE, M_SOLID, M_WATER, M_LAMP, M_GLASS = range(10)


class TileMesh:
    def __init__(self):
        self.sub = defaultdict(lambda: {"v": [], "n": [], "uv": [], "c": [], "t": []})

    def add(self, mat, verts, norms, uvs, cols, tris):
        s = self.sub[mat]
        base = len(s["v"])
        if base + len(verts) > 65000:  # start a new chunk of the same material
            k = mat
            while len(self.sub[k]["v"]) + len(verts) > 65000:
                k += 100
            s = self.sub[k]
            base = len(s["v"])
        s["v"].extend(verts)
        s["n"].extend(norms)
        s["uv"].extend(uvs)
        s["c"].extend(cols)
        s["t"].extend(base + i for i in tris)


class Tiles:
    def __init__(self, minx, minz, maxx, maxz):
        self.minx, self.minz = minx, minz
        self.nx = int(math.ceil((maxx - minx) / TILE))
        self.nz = int(math.ceil((maxz - minz) / TILE))
        self.t = {}

    def key(self, x, z):
        return (int((x - self.minx) // TILE), int((z - self.minz) // TILE))

    def center(self, k):
        return self.minx + (k[0] + 0.5) * TILE, self.minz + (k[1] + 0.5) * TILE

    def get(self, k):
        if k not in self.t:
            self.t[k] = TileMesh()
        return self.t[k]

    def boxes(self):
        for i in range(self.nx):
            for j in range(self.nz):
                x0, z0 = self.minx + i * TILE, self.minz + j * TILE
                yield (i, j), (x0, z0, x0 + TILE, z0 + TILE)


def triangulate(poly):
    """shapely Polygon -> (Nx2 verts, tri indices). Uses earcut with holes."""
    rings = [np.asarray(poly.exterior.coords)[:-1]]
    for r in poly.interiors:
        rings.append(np.asarray(r.coords)[:-1])
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return None, None
    verts = np.vstack(rings).astype(np.float64)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    tris = earcut.triangulate_float64(verts, ends)
    return verts, tris


def safe_union(geoms):
    try:
        return unary_union(geoms)
    except shapely.errors.GEOSException:
        fixed = [shapely.make_valid(g).buffer(0) for g in geoms]
        try:
            return unary_union(fixed)
        except shapely.errors.GEOSException:
            return unary_union([g.buffer(0.01) for g in fixed])


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    if hasattr(g, "geoms"):
        out = []
        for x in g.geoms:
            out += polys_of(x)
        return out
    return []


def add_flat(tm, mat, geom, y, color, uvscale=0.0):
    for p in polys_of(geom):
        if p.area < 0.05:
            continue
        verts, tris = triangulate(p)
        if verts is None or len(tris) == 0:
            continue
        v = [(x, y, z) for x, z in verts]
        n = [(0, 1, 0)] * len(v)
        uv = [(x * uvscale, z * uvscale) for x, z in verts] if uvscale else [(0, 0)] * len(v)
        c = [color] * len(v)
        # earcut gives CCW/CW depending on input; make all triangles face up (+y)
        t = list(tris)
        for i in range(0, len(t), 3):
            a, b, cc = verts[t[i]], verts[t[i + 1]], verts[t[i + 2]]
            cross = (b[0] - a[0]) * (cc[1] - a[1]) - (b[1] - a[1]) * (cc[0] - a[0])
            if cross > 0:  # CCW in x/z (z up on paper) -> seen from +y this is clockwise in Unity's left-handed space
                t[i + 1], t[i + 2] = t[i + 2], t[i + 1]
        tm.add(mat, v, n, uv, c, t)


def add_quad(tm, mat, p0, p1, p2, p3, color, uv=None):
    """p0..p3 in order; normal from (p1-p0)x(p2-p0) in Unity's left-handed convention."""
    a, b, c = np.array(p0), np.array(p1), np.array(p2)
    nrm = np.cross(b - a, c - a)
    ln = np.linalg.norm(nrm)
    nrm = tuple(nrm / ln) if ln > 1e-9 else (0, 1, 0)
    uv = uv or [(0, 0), (0, 1), (1, 1), (1, 0)]
    tm.add(mat, [p0, p1, p2, p3], [nrm] * 4, uv, [color] * 4, [0, 1, 2, 0, 2, 3])


def add_tri(tm, mat, p0, p1, p2, color, uv=None):
    a, b, c = np.array(p0), np.array(p1), np.array(p2)
    nrm = np.cross(b - a, c - a)
    ln = np.linalg.norm(nrm)
    nrm = tuple(nrm / ln) if ln > 1e-9 else (0, 1, 0)
    tm.add(mat, [p0, p1, p2], [nrm] * 3, uv or [(0, 0), (0, 1), (1, 1)], [color] * 3, [0, 1, 2])


def add_box(tm, mat, cx, y0, cz, sx, sy, sz, color, yaw=0.0):
    cs, sn = math.cos(yaw), math.sin(yaw)

    def P(dx, dy, dz):
        return (cx + dx * cs + dz * sn, y0 + dy, cz - dx * sn + dz * cs)
    hx, hz = sx / 2, sz / 2
    c = [P(-hx, 0, -hz), P(hx, 0, -hz), P(hx, 0, hz), P(-hx, 0, hz),
         P(-hx, sy, -hz), P(hx, sy, -hz), P(hx, sy, hz), P(-hx, sy, hz)]
    # faces wound so that the normal (Unity left-handed cross) points outward
    faces = [(4, 7, 6, 5), (0, 1, 2, 3), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    for f in faces:
        add_quad(tm, mat, c[f[0]], c[f[1]], c[f[2]], c[f[3]], color)


# ------------------------------------------------------------------ parallel workers
CLASSES = [
    ("pedestrian", (0.56, 0.46, 0.40)), ("parking", (0.33, 0.33, 0.35)), ("rail", (0.42, 0.38, 0.34)),
    ("beach", (0.80, 0.74, 0.58)), ("pitch", (0.30, 0.52, 0.24)), ("grass", (0.34, 0.50, 0.22)),
    ("wood", (0.22, 0.36, 0.16)), ("farm", (0.44, 0.54, 0.28)), ("industrial", (0.50, 0.50, 0.50)),
    ("commercial", (0.54, 0.52, 0.49)), ("residential", (0.40, 0.45, 0.33)),
]
CHUNK = 8          # tiles per chunk side (2 km) handed to one worker task
WORKERS = max(1, min(24, (os.cpu_count() or 4) - 2))


class Index:
    def __init__(self, geoms):
        self.g = [x for x in geoms if x is not None and not x.is_empty]
        self.t = shapely.STRtree(self.g) if self.g else None

    def query(self, bx):
        if self.t is None:
            return []
        return [self.g[i] for i in self.t.query(bx)]

    def local(self, bx):
        if self.t is None:
            return Polygon()
        idx = self.t.query(bx)
        if len(idx) == 0:
            return Polygon()
        return safe_union([self.g[i] for i in idx]).intersection(bx)


def _plain(tm):
    return {m: dict(v) for m, v in tm.sub.items() if v["v"]}


def _chunk_worker(job):
    """Flat layers, quay walls and trees for the tiles of one chunk. Gets only the geometry near the chunk."""
    tiles_list, g = job
    fw = shapely.from_wkb
    IW, IR, IC, IF, IK, IB = (Index(list(fw(g[n])) if g[n] else []) for n in ("water", "road", "cyc", "foot", "walk", "bld"))
    IA = {cls: Index(list(fw(g["a_" + cls])) if g["a_" + cls] else []) for cls, _ in CLASSES}
    WORLDc = fw(g["world"])
    trees = g["trees"]
    out, mapops, ntrees = [], [], 0
    for k, (x0, z0, x1, z1) in tiles_list:
        tb = box(x0, z0, x1, z1)
        if not WORLDc.intersects(tb):
            continue
        bx = WORLDc.intersection(tb)
        if bx.is_empty or bx.area < 1:
            continue
        tm = TileMesh()
        Wt = IW.local(bx).buffer(0)
        Rt = IR.local(bx)
        Ct = IC.local(bx).difference(Rt)
        Ft = IF.local(bx).difference(Rt).difference(Ct)
        Kt = IK.local(bx).difference(Wt)
        painted = safe_union([Wt, Kt])
        areas_t = [("walk", Kt, (0.58, 0.56, 0.53))]
        for cls, col in CLASSES:
            ga = IA[cls].local(bx)
            if ga.is_empty:
                continue
            ga = ga.difference(painted)
            painted = safe_union([painted, ga])
            areas_t.append((cls, ga, col))
        Gt = bx.difference(Wt)
        add_flat(tm, M_GROUND, Gt, 0.0, (0.36, 0.48, 0.25))
        for cls, ga, col in areas_t:
            add_flat(tm, M_AREA, ga, 0.0, col)
        add_flat(tm, M_PATH, Ct, 0.0, (0.55, 0.24, 0.20))
        add_flat(tm, M_PATH, Ft, 0.0, (0.62, 0.58, 0.54))
        add_flat(tm, M_ROAD, Rt, 0.0, (0.25, 0.25, 0.27))
        add_flat(tm, M_WATER, Wt, -0.8, (0.18, 0.24, 0.24), uvscale=0.05)
        edge = bx.boundary
        for pp in polys_of(Wt):
            for ring in [pp.exterior] + list(pp.interiors):
                c = list(ring.coords)
                for i in range(len(c) - 1):
                    (ax, az), (bx_, bz) = c[i], c[i + 1]
                    L = math.hypot(bx_ - ax, bz - az)
                    if L < 0.05:
                        continue
                    mx, mz = (ax + bx_) / 2, (az + bz) / 2
                    if edge.distance(Point(mx, mz)) < 0.05:
                        continue
                    q = [(ax, 0.0, az), (ax, -0.85, az), (bx_, -0.85, bz), (bx_, 0.0, bz)]
                    nx_, nz_ = -(bz - az) / L, (bx_ - ax) / L
                    if not pp.contains(Point(mx + nx_ * 0.05, mz + nz_ * 0.05)):
                        q = q[::-1]
                    add_quad(tm, M_SOLID, q[0], q[1], q[2], q[3], (0.33, 0.24, 0.20))
        cand = list(trees.get(k, []))
        dens = {"wood": 80.0, "grass": 550.0, "residential": 1300.0}
        for cls, ga, _ in areas_t:
            if cls not in dens or ga.is_empty:
                continue
            nn = int(ga.area / dens[cls])
            if nn == 0:
                continue
            rng = np.random.default_rng((k[0] * 7919 + k[1] * 104729 + len(cls)) % (2 ** 31))
            pts = rng.uniform((x0, z0), (x1, z1), size=(nn * 3, 2))
            ins = shapely.contains_xy(ga, pts[:, 0], pts[:, 1])
            for (x, z) in pts[ins][:nn]:
                cand.append((x, z, int(x * 31 + z * 17)))
        Bt = IB.local(bx)
        if cand:
            blocked = safe_union([Rt, Wt, Bt]).buffer(1.0)
            arr = np.array([(x, z) for x, z, _ in cand])
            okk = ~shapely.contains_xy(blocked, arr[:, 0], arr[:, 1]) & shapely.contains_xy(bx, arr[:, 0], arr[:, 1])
            for (x, z, sd), good in zip(cand, okk):
                if good:
                    hh = 7.0 + hrand(sd) * 9.0
                    tree_mesh(tm, x, z, hh, hh * 0.28, sd)
                    ntrees += 1
        # 2D map drawing operations (same order as MapCanvas.tile)
        ops = []
        for cls, ga, _ in reversed(areas_t):
            ops.append((MapCanvas.CMAP.get(cls, (230, 230, 225)), [np.asarray(pp.exterior.coords) for pp in polys_of(ga) if pp.area >= 4]))
        for gg, col in ((Wt, (156, 192, 226)), (Bt, (205, 196, 188)), (Ft, (238, 236, 232)), (Ct, (226, 170, 160)), (Rt, (255, 255, 255))):
            ops.append((col, [np.asarray(pp.exterior.coords) for pp in polys_of(gg) if pp.area >= 4]))
        mapops.append(ops)
        out.append((k, _plain(tm)))
    return out, mapops, ntrees


def _bld_worker(job):
    minx, minz, maxx, maxz, items = job
    tl = Tiles(minx, minz, maxx, maxz)
    for oid, t, b, wkb in items:
        build_one(tl, oid, t, b, shapely.from_wkb(wkb))
    return [(k, _plain(tm)) for k, tm in tl.t.items()]


def merge_into(tiles, results):
    for k, sub in results:
        tm = tiles.get(k)
        for mat, sv in sub.items():
            tm.add(mat % 100, sv["v"], sv["n"], sv["uv"], sv["c"], sv["t"])


# ------------------------------------------------------------------ main build
def main():
    src, ttpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(src, encoding="utf-8") as f:
        D = json.load(f)
    region = D["region"]
    s, w, n, e = D["bbox"]
    lat0, lon0 = (s + n) / 2, (w + e) / 2
    kx = 111320.0 * math.cos(math.radians(lat0))
    kz = 110574.0

    def P(lat, lon):
        return ((lon - lon0) * kx, (lat - lat0) * kz)

    minx, minz = P(s, w)
    maxx, maxz = P(n, e)
    print(f"region {region}: {maxx - minx:.0f} x {maxz - minz:.0f} m")
    rbox = box(minx, minz, maxx, maxz)
    S = Strings()

    # ---------------------------------------------------------- points
    pts_by_id = {p["id"]: p for p in D["points"]}
    node_flags = defaultdict(int)
    signal_nodes, crossing_nodes, giveway_nodes = set(), set(), set()
    for p in D["points"]:
        t = p["tags"]
        hw = t.get("highway", "")
        if hw == "traffic_signals":
            node_flags[p["id"]] |= 1
            signal_nodes.add(p["id"])
        if hw == "crossing" or "crossing" in t:
            cr = t.get("crossing", "")
            mk = t.get("crossing:markings", "")
            if cr in ("zebra", "uncontrolled", "marked") or mk in ("zebra", "yes"):
                node_flags[p["id"]] |= 2
                crossing_nodes.add(p["id"])
            if cr == "traffic_signals":
                node_flags[p["id"]] |= 64
        if hw == "give_way":
            node_flags[p["id"]] |= 4
            giveway_nodes.add(p["id"])
        if hw == "stop":
            node_flags[p["id"]] |= 8
        if hw == "mini_roundabout":
            node_flags[p["id"]] |= 16
        if t.get("railway") in ("level_crossing", "crossing"):
            node_flags[p["id"]] |= 32

    # ---------------------------------------------------------- roads
    ways = []
    for wy in D["ways"]:
        t = wy["tags"]
        if "highway" not in t:
            continue
        if t.get("area") == "yes":
            continue
        h = road_type(t)
        if h is None:
            continue
        ow = t.get("oneway", "")
        roundabout = t.get("junction") in ("roundabout", "circular")
        oneway = ow in ("yes", "1", "true", "-1") or roundabout or h == "motorway"
        nodes, coords = wy["nodes"], wy["coords"]
        if ow == "-1":
            nodes, coords = nodes[::-1], coords[::-1]
        xy = [P(la, lo) for la, lo in coords]
        lanes = lanes_of(t, h, oneway)
        width = width_of(t, h, lanes, oneway)
        spd, est = speed_of(t, h)
        bus_only = h == "busway" or (t.get("access") in ("no", "private") or t.get("motor_vehicle") == "no") and \
            (t.get("bus") in ("yes", "designated") or t.get("psv") in ("yes", "designated"))
        flags = (1 if oneway else 0) | (2 if roundabout else 0) | (4 if t.get("bridge", "no") != "no" else 0) | \
                (8 if t.get("tunnel", "no") not in ("no", "building_passage") else 0) | (16 if bus_only else 0) | \
                (32 if t.get("lit") == "yes" else 0) | (64 if est else 0)
        try:
            layer = int(t.get("layer", "0"))
        except ValueError:
            layer = 0
        ways.append({"id": wy["id"], "h": h, "nodes": nodes, "xy": xy, "oneway": oneway, "lanes": lanes,
                     "width": width, "speed": spd, "flags": flags, "layer": layer, "name": t.get("name", t.get("ref", "")),
                     "tags": t})
    drivable = [wy for wy in ways if wy["h"] in DRIVABLE and wy["h"] != "motorway"]
    print(f"ways {len(ways)}, drivable {len(drivable)}")

    # nodes used by drivable ways (graph); keep ways that touch the region (+150 m)
    gbox = box(minx - 150, minz - 150, maxx + 150, maxz + 150)
    node_index, node_xy = {}, []
    graph_ways = []
    for wy in drivable:
        ls = LineString(wy["xy"]) if len(wy["xy"]) >= 2 else None
        if ls is None or not ls.intersects(gbox):
            continue
        idx = []
        for nid, xy in zip(wy["nodes"], wy["xy"]):
            if nid not in node_index:
                node_index[nid] = len(node_xy)
                node_xy.append((xy, node_flags.get(nid, 0)))
            idx.append(node_index[nid])
        graph_ways.append((wy, idx))
    print(f"graph nodes {len(node_xy)}, ways {len(graph_ways)}")
    node_use = defaultdict(int)
    for wy, idx in graph_ways:
        for k, i in enumerate(idx):
            node_use[i] += 2 if (k == 0 or k == len(idx) - 1) else 1
    junction = {i for i, c in node_use.items() if c >= 3}
    junction_xy = [node_xy[i][0] for i in junction]

    # ---------------------------------------------------------- playable world outline
    # circle around the centre, limited to where the source data has roads (the extract covers only
    # Noord-Holland, so the Zuid-Holland side is left out instead of being shown as empty land)
    cx_, cz_ = P(*CENTRES.get(region, (lat0, lon0)))
    circle = Point(cx_, cz_).buffer(RADIUS.get(region, 1e6), quad_segs=64).intersection(rbox)
    hull_lines = [LineString(wy["xy"]).simplify(15) for wy in ways if wy["h"] in DRIVABLE and len(wy["xy"]) >= 2]
    print("world outline ...")
    hull = unary_union([l.buffer(450, quad_segs=2) for l in hull_lines]).buffer(-250, quad_segs=2)
    WORLD = circle.intersection(hull).buffer(0).simplify(5)
    print(f"  playable area {WORLD.area / 1e6:.1f} km2")

    # ---------------------------------------------------------- stops
    stops = []
    stop_by_node = {}
    road_lines = [(LineString(wy["xy"]), wy) for wy, _ in graph_ways if len(wy["xy"]) >= 2]
    road_tree = shapely.STRtree([l for l, _ in road_lines])

    def nearest_road(x, z, prefer_bus=True, maxd=30.0):
        pt = Point(x, z)
        cand = road_tree.query(pt.buffer(maxd))
        best, bd = None, 1e9
        for ci in cand:
            ls, wy = road_lines[ci]
            if wy["h"] in ("service",) and wy["tags"].get("service") in ("parking_aisle", "driveway"):
                continue
            d = ls.distance(pt)
            if wy["h"] == "busway":
                d -= 3.0  # bus platforms next to bus lanes belong to the bus lane
            if d < bd:
                bd, best = d, (ls, wy)
        return best

    def make_stop(nid, lat, lon, t):
        x, z = P(lat, lon)
        nr = nearest_road(x, z)
        if nr is None:
            return None
        ls, wy = nr
        dpos = ls.project(Point(x, z))
        rp = ls.interpolate(dpos)
        a = ls.interpolate(max(0.0, dpos - 2.0))
        b = ls.interpolate(min(ls.length, dpos + 2.0))
        hx, hz = b.x - a.x, b.y - a.y
        ln = math.hypot(hx, hz) or 1.0
        hx, hz = hx / ln, hz / ln
        rx, rz = hz, -hx  # right-hand side
        if not wy["oneway"] and (x - rp.x) * rx + (z - rp.y) * rz < 0:
            hx, hz, rx, rz = -hx, -hz, -rx, -rz
        # where the bus stands: in the lane nearest to the platform
        off = max(0.0, wy["width"] / 2 - 1.7)
        sx, sz = rp.x + rx * off, rp.y + rz * off
        st = {"id": len(stops), "node": nid, "name": t.get("name", "") or t.get("ref_name", "") or "Halte",
              "ref": t.get("local_ref", t.get("ref", "")), "x": x, "z": z, "sx": sx, "sz": sz, "hx": hx, "hz": hz,
              "flags": (1 if t.get("shelter") == "yes" else 0) | (2 if t.get("bench") == "yes" else 0) |
                       (4 if t.get("bin") == "yes" else 0) |
                       (8 if t.get("departures_board") in ("yes", "realtime") or t.get("passenger_information_display") == "yes" else 0) |
                       (16 if t.get("tactile_paving") == "yes" else 0) | (32 if t.get("wheelchair") == "yes" else 0),
              "lat": lat, "lon": lon, "roadway": wy["id"]}
        stops.append(st)
        stop_by_node[nid] = st
        return st

    for p in D["points"]:
        t = p["tags"]
        is_stop = t.get("highway") == "bus_stop" or (t.get("public_transport") == "platform" and t.get("bus") == "yes")
        if not is_stop:
            continue
        x, z = P(p["lat"], p["lon"])
        if not shapely.contains_xy(WORLD, x, z):
            continue
        make_stop(p["id"], p["lat"], p["lon"], t)
    print(f"stops {len(stops)}")

    # ---------------------------------------------------------- routes
    way_by_id = {wy["id"]: wy for wy in D["ways"]}
    routes = []
    inner = WORLD.buffer(-60)
    for r in D["routes"]:
        t = r["tags"]
        mw = [ref for typ, ref, role in r["members"] if typ == "w" and ref in way_by_id and
              "highway" in way_by_id[ref]["tags"] and not role.startswith("platform") and
              way_by_id[ref]["tags"].get("highway") != "platform"]
        stop_members = [(ref, role) for typ, ref, role in r["members"] if typ == "n" and role.startswith("platform")]
        if not stop_members:
            stop_members = [(ref, role) for typ, ref, role in r["members"] if typ == "n" and role.startswith("stop")]
        if len(mw) < 2:
            continue
        # chain the ways into one ordered node list
        seq = []
        for k, wid in enumerate(mw):
            nodes = list(zip(way_by_id[wid]["nodes"], way_by_id[wid]["coords"]))
            if not seq:
                nxt = way_by_id[mw[k + 1]]["nodes"] if k + 1 < len(mw) else []
                if nxt and nodes[0][0] in (nxt[0], nxt[-1]):
                    nodes.reverse()
                seq = nodes
                continue
            last = seq[-1][0]
            if nodes[0][0] == last:
                seq += nodes[1:]
            elif nodes[-1][0] == last:
                seq += nodes[::-1][1:]
            else:
                # gap in the relation (broken route in OSM): connect to the nearer end
                lx, lz = P(*seq[-1][1])
                d0 = math.dist((lx, lz), P(*nodes[0][1]))
                d1 = math.dist((lx, lz), P(*nodes[-1][1]))
                seq += nodes if d0 <= d1 else nodes[::-1]
        pts = [P(la, lo) for _, (la, lo) in seq]
        # drop consecutive duplicates
        clean = [pts[0]]
        for q in pts[1:]:
            if math.dist(q, clean[-1]) > 0.3:
                clean.append(q)
        if len(clean) < 2:
            continue
        line = LineString(clean)
        # stops along the line, in relation order, forward-only projection
        rstops = []
        prev = 0.0
        for ref, role in stop_members:
            st = stop_by_node.get(ref)
            if st is None:
                p = pts_by_id.get(ref)
                if p is None:
                    continue
                st = make_stop(ref, p["lat"], p["lon"], p["tags"])
                if st is None:
                    continue
            # project on the part of the line after the previous stop
            seg_start = prev
            sub = shapely.ops.substring(line, seg_start, line.length) if seg_start > 0 else line
            d = seg_start + sub.project(Point(st["x"], st["z"]))
            if Point(st["x"], st["z"]).distance(line.interpolate(d)) > 40:
                continue
            rstops.append((st, d))
            prev = d
        # keep the longest run of consecutive stops inside the region
        best, cur = [], []
        for st, d in rstops:
            if inner.contains(Point(st["x"], st["z"])):
                cur.append((st, d))
                if len(cur) > len(best):
                    best = list(cur)
            else:
                cur = []
        if len(best) < 3:
            continue
        d0 = max(0.0, best[0][1] - 40.0)
        d1 = min(line.length, best[-1][1] + 25.0)
        part = shapely.ops.substring(line, d0, d1)
        coords = list(part.coords)
        trimmed = len(best) < len(rstops)
        routes.append({
            "osm": r["id"], "ref": t.get("ref", "?"), "name": t.get("name", ""), "from": t.get("from", ""),
            "to": t.get("to", ""), "operator": t.get("operator", ""), "network": t.get("network", ""),
            "colour": t.get("colour", ""), "pts": coords, "trimmed": trimmed, "total_stops": len(rstops),
            "stops": [(st["id"], d - d0) for st, d in best]})
    # remove exact duplicate variants (same ref + same stop list)
    seen, uniq = set(), []
    for rt in routes:
        k = (rt["ref"], tuple(s for s, _ in rt["stops"]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(rt)
    routes = sorted(uniq, key=lambda r: (int("".join(c for c in r["ref"] if c.isdigit()) or 9999), r["ref"], r["name"]))
    print(f"bus routes usable in region: {len(routes)}")

    # ---------------------------------------------------------- timetable (GTFS) matching
    tt = {}
    if ttpath != "-" and os.path.exists(ttpath):
        with open(ttpath, encoding="utf-8") as f:
            tt = json.load(f)
    timetable_info = tt.get("info", "")
    match_timetables(routes, stops, tt)

    # ---------------------------------------------------------- geometry (per tile, local unions)
    tiles = Tiles(minx, minz, maxx, maxz)

    def poly_from(pl):
        return Polygon([P(*c) for c in pl["outer"]], [[P(*c) for c in h] for h in pl["inner"]]).buffer(0)

    print("collecting features ...")
    water_polys = []
    for a in D["areas"]:
        t = a["tags"]
        if t.get("natural") == "water" or t.get("waterway") in ("riverbank", "dock") or t.get("landuse") in ("basin", "reservoir"):
            for pl in a["polys"]:
                try:
                    water_polys += polys_of(poly_from(pl))
                except Exception:  # noqa: BLE001
                    pass
    for wy in D["ways"]:
        ww = wy["tags"].get("waterway")
        if ww in ("canal", "river", "stream") and wy["tags"].get("tunnel", "no") == "no":
            wdt = {"canal": 9.0, "river": 18.0, "stream": 3.0}[ww]
            try:
                wdt = float(wy["tags"].get("width", wdt))
            except ValueError:
                pass
            if len(wy["coords"]) >= 2:
                water_polys.append(LineString([P(*c) for c in wy["coords"]]).buffer(wdt / 2, cap_style=2))
    road_bufs, cyc_bufs, foot_bufs, walk_bufs = [], [], [], []
    for wy in ways:
        if len(wy["xy"]) < 2 or (wy["flags"] & 8):  # tunnels are not drawn
            continue
        ls = LineString(wy["xy"])
        if not ls.intersects(gbox):
            continue
        h = wy["h"]
        if h in DRIVABLE:
            road_bufs.append(ls.buffer(wy["width"] / 2, cap_style=1, join_style=1, quad_segs=4))
            if h not in ("motorway", "trunk", "service", "busway") and not (wy["flags"] & 4):
                walk_bufs.append(ls.buffer(wy["width"] / 2 + 2.3, cap_style=1, join_style=1, quad_segs=3))
        elif h == "cycleway":
            cyc_bufs.append(ls.buffer(wy["width"] / 2, cap_style=1, join_style=1, quad_segs=3))
        elif h in ("footway", "pedestrian", "path", "steps", "track"):
            foot_bufs.append(ls.buffer(wy["width"] / 2, cap_style=1, join_style=1, quad_segs=3))
    classes = CLASSES
    buckets = defaultdict(list)
    for a in D["areas"]:
        t = a["tags"]
        if "building" in t:
            continue
        lu, nat, le = t.get("landuse", ""), t.get("natural", ""), t.get("leisure", "")
        cls = None
        if t.get("area:highway") or t.get("place") == "square" or (t.get("highway") == "pedestrian"):
            cls = "pedestrian"
        elif t.get("amenity") == "parking" or lu == "garages":
            cls = "parking"
        elif lu == "railway":
            cls = "rail"
        elif nat in ("beach", "sand", "dune"):
            cls = "beach"
        elif le in ("pitch", "golf_course"):
            cls = "pitch"
        elif lu in ("grass", "recreation_ground", "village_green", "meadow", "cemetery", "allotments", "flowerbed") or \
                le in ("park", "garden", "playground") or nat in ("grassland", "scrub", "heath", "wetland"):
            cls = "grass"
        elif lu == "forest" or nat == "wood":
            cls = "wood"
        elif lu in ("farmland", "orchard", "plant_nursery", "greenhouse_horticulture"):
            cls = "farm"
        elif lu in ("industrial", "construction", "brownfield", "depot", "port"):
            cls = "industrial"
        elif lu in ("commercial", "retail"):
            cls = "commercial"
        elif lu in ("residential",):
            cls = "residential"
        if cls is None:
            continue
        for pl in a["polys"]:
            try:
                buckets[cls] += polys_of(poly_from(pl))
            except Exception:  # noqa: BLE001
                pass

    IW, IR, IC, IF, IK = Index(water_polys), Index(road_bufs), Index(cyc_bufs), Index(foot_bufs), Index(walk_bufs)
    IA = {cls: Index(buckets[cls]) for cls, _ in classes}
    shapely.prepare(WORLD)

    print("buildings ...", flush=True)
    footprints = build_buildings(D, P, tiles, WORLD)
    IB = Index([Polygon(f).buffer(0) for f in footprints if len(f) >= 3])
    print(f"  {len(footprints)} buildings", flush=True)

    tree_pts = defaultdict(list)
    for p in D["points"]:
        if p["tags"].get("natural") == "tree":
            x, z = P(p["lat"], p["lon"])
            tree_pts[tiles.key(x, z)].append((x, z, p["id"]))
    MAP = MapCanvas(minx, minz, maxx, maxz)
    print(f"tiles: flat layers, quays, trees ({WORKERS} processes) ...", flush=True)
    chunks = defaultdict(list)
    for k, bb in tiles.boxes():
        chunks[(k[0] // CHUNK, k[1] // CHUNK)].append((k, bb))

    def jobs():
        tw = shapely.to_wkb
        for ck, lst in chunks.items():
            x0 = min(bb[0] for _, bb in lst); z0 = min(bb[1] for _, bb in lst)
            x1 = max(bb[2] for _, bb in lst); z1 = max(bb[3] for _, bb in lst)
            cb = box(x0, z0, x1, z1)
            if not WORLD.intersects(cb):
                continue
            g = {"world": tw(WORLD.intersection(cb))}
            for n, ix in (("water", IW), ("road", IR), ("cyc", IC), ("foot", IF), ("walk", IK), ("bld", IB)):
                g[n] = list(tw(ix.query(cb))) if ix.t is not None else []
            for cls, _ in CLASSES:
                g["a_" + cls] = list(tw(IA[cls].query(cb))) if IA[cls].t is not None else []
            g["trees"] = {k: tree_pts[k] for k, _ in lst if k in tree_pts}
            yield lst, g

    ntrees = 0
    import multiprocessing as mp
    with mp.Pool(WORKERS) as pool:
        done = 0
        for out_, mapops, nt in pool.imap_unordered(_chunk_worker, jobs(), chunksize=1):
            merge_into(tiles, out_)
            for ops in mapops:
                for col, rings in ops:
                    for r in rings:
                        if len(r) >= 3:
                            MAP.dr.polygon([MAP.T(x, z) for x, z in r], fill=col)
            ntrees += nt
            done += 1
            if done % 50 == 0:
                print(f"  chunk {done}/{len(chunks)}", flush=True)
    print(f"  {ntrees} trees")

    print("markings ...")
    build_markings(tiles, graph_ways, node_xy, junction_xy, crossing_nodes, giveway_nodes, node_index, WORLD)

    print("rail ...")
    for wy in D["ways"]:
        if wy["tags"].get("railway") not in ("rail", "tram", "light_rail") or len(wy["coords"]) < 2:
            continue
        if wy["tags"].get("tunnel", "no") != "no":
            continue
        xy = [P(*c) for c in wy["coords"]]
        for i in range(len(xy) - 1):
            (ax, az), (bx_, bz) = xy[i], xy[i + 1]
            L = math.hypot(bx_ - ax, bz - az)
            if L < 0.1:
                continue
            mx, mz = (ax + bx_) / 2, (az + bz) / 2
            if not shapely.contains_xy(WORLD, mx, mz):
                continue
            yaw = math.atan2(bx_ - ax, bz - az)
            tm = tiles.get(tiles.key(mx, mz))
            add_box(tm, M_SOLID, mx, 0.0, mz, 3.2, 0.12, L + 0.05, (0.40, 0.36, 0.32), yaw)
            for side in (-0.72, 0.72):
                ox, oz = math.cos(yaw) * side, -math.sin(yaw) * side
                add_box(tm, M_SOLID, mx + ox, 0.12, mz + oz, 0.08, 0.14, L + 0.05, (0.45, 0.42, 0.40), yaw)

    print("lamps ...")
    lamps = build_lamps(D, P, graph_ways, tiles, WORLD)

    # ---------------------------------------------------------- write pack
    print("writing ...")
    wr = W()
    wr.raw(b"YBUS")
    wr.i32(VERSION)
    wr.str(region)
    wr.f64(lat0); wr.f64(lon0)
    wr.f32(minx); wr.f32(minz); wr.f32(maxx); wr.f32(maxz); wr.f32(TILE)
    wr.str(timetable_info)
    # strings are written last-in-first-out: collect them first
    way_names = [S.get(wy["name"]) for wy, _ in graph_ways]
    stop_names = [(S.get(st["name"]), S.get(st["ref"])) for st in stops]
    route_strs = [[S.get(x) for x in (rt["ref"], rt["name"], rt["from"], rt["to"], rt["operator"], rt["network"],
                                      rt["stops_first_name"], rt["stops_last_name"])] for rt in routes]
    wr.i32(len(S.list))
    for x in S.list:
        wr.str(x)
    # nodes
    wr.i32(len(node_xy))
    for (x, z), fl in node_xy:
        wr.f32(x); wr.f32(z); wr.u8(fl)
    # ways
    wr.i32(len(graph_ways))
    for (wy, idx), nm in zip(graph_ways, way_names):
        wr.u8(RT[wy["h"]]); wr.u8(wy["flags"]); wr.u8(wy["lanes"]); wr.u8(wy["speed"]); wr.i8(wy["layer"])
        wr.f32(wy["width"]); wr.i32(nm); wr.i32(len(idx))
        for i in idx:
            wr.i32(i)
    # stops
    wr.i32(len(stops))
    for st, (nm, rf) in zip(stops, stop_names):
        wr.i32(nm); wr.i32(rf)
        for v in (st["x"], st["z"], st["sx"], st["sz"], st["hx"], st["hz"]):
            wr.f32(v)
        wr.u8(st["flags"])
    # routes
    wr.i32(len(routes))
    for rt, ss in zip(routes, route_strs):
        for v in ss:
            wr.i32(v)
        col = rt["colour"].lstrip("#")
        try:
            wr.i32(int(col, 16) if len(col) == 6 else -1)
        except ValueError:
            wr.i32(-1)
        wr.u8(1 if rt["trimmed"] else 0)
        wr.i32(rt["total_stops"])
        wr.i32(len(rt["pts"]))
        for x, z in rt["pts"]:
            wr.f32(x); wr.f32(z)
        wr.i32(len(rt["stops"]))
        for sid, d in rt["stops"]:
            wr.i32(sid); wr.f32(d)
        trips = rt.get("trips", [])
        wr.i32(len(trips))
        for tr in trips:
            wr.i32(len(tr))
            for v in tr:
                wr.i32(v)
    # lamps
    wr.i32(len(lamps))
    for x, z, yaw in lamps:
        wr.f32(x); wr.f32(z); wr.f32(yaw)
    # building footprints (collision)
    wr.i32(len(footprints))
    for fp in footprints:
        wr.i32(len(fp))
        for x, z in fp:
            wr.f32(x); wr.f32(z)
    # tiles
    keys = [k for k in tiles.t if any(len(s["v"]) for s in tiles.t[k].sub.values())]
    wr.i32(len(keys))
    nverts = 0
    for k in keys:
        cx, cz = tiles.center(k)
        wr.i16(k[0]); wr.i16(k[1])
        subs = [(m, s) for m, s in tiles.t[k].sub.items() if s["v"]]
        tw = W()
        for m, s in subs:
            tw.u8(m % 100)
            v = np.asarray(s["v"], dtype=np.float64)
            v[:, 0] -= cx
            v[:, 2] -= cz
            vi = np.clip(np.round(v * 100.0), -32767, 32767).astype("<i2")
            nn = np.clip(np.round(np.asarray(s["n"], dtype=np.float64) * 127.0), -127, 127).astype("<i1")
            nn = np.hstack([nn, np.zeros((len(nn), 1), dtype="<i1")])
            uv = np.asarray(s["uv"], dtype=np.float64).astype("<f2")
            cc = np.clip(np.round(np.asarray(s["c"], dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)
            if cc.shape[1] == 3:
                cc = np.hstack([cc, np.full((len(cc), 1), 255, dtype=np.uint8)])
            nverts += len(v)
            tw.i32(len(v))
            rec = np.zeros(len(v), dtype=[("p", "<i2", 3), ("n", "<i1", 4), ("uv", "<f2", 2), ("c", "u1", 4)])
            rec["p"], rec["n"], rec["uv"], rec["c"] = vi, nn, uv, cc
            tw.raw(rec.tobytes())
            tr = np.asarray(s["t"], dtype="<u2")
            tw.i32(len(tr))
            tw.raw(tr.tobytes())
        blob = tw.b.getvalue()
        comp = gzip.compress(blob, 6)
        wr.i32(len(subs)); wr.i32(len(blob)); wr.i32(len(comp))
        wr.raw(comp)
    data = wr.b.getvalue()
    os.makedirs(os.path.join(out, "Resources", "Maps"), exist_ok=True)
    os.makedirs(os.path.join(out, "StreamingAssets", "Maps"), exist_ok=True)
    with open(os.path.join(out, "StreamingAssets", "Maps", region + ".ybus"), "wb") as f:
        f.write(data)
    print(f"pack: {len(data) / 1e6:.1f} MB (tiles compressed), tiles {len(keys)}, verts {nverts}")

    MAP.save(os.path.join(out, "Resources", "Maps", region + "_map.png"))
    print("done")


# ------------------------------------------------------------------ timetables
def match_timetables(routes, stops, tt):
    """Attach real GTFS trips (seconds after midnight per stop) to routes where stops and order match."""
    for rt in routes:
        rt["stops_first_name"] = stops[rt["stops"][0][0]]["name"]
        rt["stops_last_name"] = stops[rt["stops"][-1][0]]["name"]
        rt["trips"] = []
    if not tt:
        return
    gstops = tt["stops"]  # id -> [lat, lon, name]
    # OSM stop -> set of GTFS stop ids within 45 m
    near = defaultdict(set)
    for gid, (la, lo, nm) in gstops.items():
        for st in stops:
            if abs(st["lat"] - la) < 0.0006 and abs(st["lon"] - lo) < 0.0009:
                d = math.hypot((st["lat"] - la) * 110574, (st["lon"] - lo) * 111320 * math.cos(math.radians(la)))
                if d < 45:
                    near[st["id"]].add(gid)
    matched = 0
    for rt in routes:
        cand = tt["lines"].get(rt["ref"], [])
        osm_ids = [sid for sid, _ in rt["stops"]]
        trips = []
        for trip in cand:  # trip = [[gtfs_stop_id, seconds], ...] in order
            times = [-1] * len(osm_ids)
            k = 0
            hits = 0
            for gid, sec in trip:
                for j in range(k, len(osm_ids)):
                    if gid in near[osm_ids[j]]:
                        times[j] = sec
                        k = j + 1
                        hits += 1
                        break
            if hits >= max(3, int(0.7 * len(osm_ids))) and times[0] >= 0:
                trips.append(times)
        trips.sort(key=lambda t: t[0])
        # remove duplicates (same first time)
        uniq, last = [], None
        for t in trips:
            if t[0] != last:
                uniq.append(t)
                last = t[0]
        rt["trips"] = uniq
        if uniq:
            matched += 1
    print(f"timetables matched for {matched}/{len(routes)} routes")


# ------------------------------------------------------------------ markings
def build_markings(tiles, graph_ways, node_xy, junction_xy, crossing_nodes, giveway_nodes, node_index, WORLD):
    jtree = shapely.STRtree([Point(x, z) for x, z in junction_xy]) if junction_xy else None
    white = (0.92, 0.92, 0.9)

    def near_junction(x, z, r):
        if jtree is None:
            return False
        return len(jtree.query(Point(x, z).buffer(r))) > 0

    def stripe(ax, az, bx, bz, wdt):
        L = math.hypot(bx - ax, bz - az)
        if L < 0.05:
            return
        mx, mz = (ax + bx) / 2, (az + bz) / 2
        if not shapely.contains_xy(WORLD, mx, mz):
            return
        dx, dz = (bx - ax) / L, (bz - az) / L
        rx, rz = dz * wdt / 2, -dx * wdt / 2
        tm = tiles.get(tiles.key(mx, mz))
        p = [(ax - rx, 0.0, az - rz), (bx - rx, 0.0, bz - rz), (bx + rx, 0.0, bz + rz), (ax + rx, 0.0, az + rz)]
        add_quad(tm, M_MARK, p[0], p[1], p[2], p[3], white)

    for wy, idx in graph_ways:
        h = wy["h"]
        xy = wy["xy"]
        wdt = wy["width"]
        two_way = not wy["oneway"]
        major = h in ("primary", "secondary", "tertiary", "unclassified", "trunk")
        # dashed lines between lanes (centre line on two-way distributor roads)
        lines = []
        if major and wdt >= 5.8:
            if two_way:
                lines.append(0.0)
            nl = wy["lanes"]
            if nl >= 3 or (not two_way and nl >= 2):
                lw = wdt / nl
                for i in range(1, nl):
                    o = -wdt / 2 + i * lw
                    if two_way and abs(o) < 0.3:
                        continue
                    lines.append(o)
        edge = h in ("primary", "trunk", "secondary") and wdt >= 6.0
        dist = 0.0
        for i in range(len(xy) - 1):
            (ax, az), (bx, bz) = xy[i], xy[i + 1]
            L = math.hypot(bx - ax, bz - az)
            if L < 0.2:
                continue
            dx, dz = (bx - ax) / L, (bz - az) / L
            rx, rz = dz, -dx
            t = 0.0
            while t < L:
                t1 = min(L, t + 3.0)
                cx, cz = ax + dx * (t + t1) / 2, az + dz * (t + t1) / 2
                if not near_junction(cx, cz, wdt * 0.5 + 6.0):
                    for o in lines:
                        if ((dist + t) % 12.0) < 3.0 or o == 0.0 and h == "trunk":
                            stripe(ax + dx * t + rx * o, az + dz * t + rz * o, ax + dx * t1 + rx * o, az + dz * t1 + rz * o, 0.12)
                    if edge:
                        for o in (-wdt / 2 + 0.35, wdt / 2 - 0.35):
                            stripe(ax + dx * t + rx * o, az + dz * t + rz * o, ax + dx * t1 + rx * o, az + dz * t1 + rz * o, 0.1)
                t = t1
            dist += L
        # zebra crossings / shark teeth on this way's nodes
        for k, nid in enumerate(wy["nodes"]):
            if nid not in crossing_nodes and nid not in giveway_nodes:
                continue
            x, z = xy[k]
            a = xy[max(0, k - 1)]
            b = xy[min(len(xy) - 1, k + 1)]
            dx, dz = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dz)
            if L < 0.1:
                continue
            dx, dz = dx / L, dz / L
            rx, rz = dz, -dx
            if nid in crossing_nodes:
                n_str = int(wdt / 1.0)
                for s_ in range(n_str):
                    o = -wdt / 2 + 0.25 + s_ * 1.0
                    stripe(x + rx * o - dx * 2.0, z + rz * o - dz * 2.0, x + rx * o + dx * 2.0, z + rz * o + dz * 2.0, 0.5)
            else:
                # haaientanden across the approaching lane (right half in driving direction)
                tm = tiles.get(tiles.key(x, z))
                lo, hi = (0.0, wdt / 2) if two_way else (-wdt / 2, wdt / 2)
                o = lo + 0.1
                while o + 0.5 < hi:
                    p0 = (x - dx * 0.0 + rx * o, 0.0, z - dz * 0.0 + rz * o)
                    p1 = (x - dx * 0.0 + rx * (o + 0.5), 0.0, z - dz * 0.0 + rz * (o + 0.5))
                    p2 = (x - dx * 0.6 + rx * (o + 0.25), 0.0, z - dz * 0.6 + rz * (o + 0.25))
                    add_tri(tm, M_MARK, p0, p1, p2, white)
                    o += 0.75


# ------------------------------------------------------------------ buildings
BRICK = [(0.55, 0.27, 0.20), (0.48, 0.24, 0.18), (0.42, 0.22, 0.17), (0.60, 0.33, 0.24), (0.66, 0.42, 0.30),
         (0.38, 0.20, 0.16), (0.72, 0.60, 0.45)]
MODERN = [(0.82, 0.81, 0.77), (0.70, 0.70, 0.68), (0.58, 0.57, 0.55), (0.86, 0.84, 0.78), (0.45, 0.30, 0.24)]
ROOF_TILE = [(0.50, 0.24, 0.17), (0.30, 0.29, 0.30), (0.20, 0.20, 0.22), (0.55, 0.30, 0.20)]
ROOF_FLAT = [(0.24, 0.24, 0.25), (0.33, 0.33, 0.33), (0.20, 0.21, 0.22)]
HOUSE = {"house", "terrace", "detached", "semidetached_house", "bungalow", "farm", "farm_auxiliary"}


def parse_m(v):
    try:
        return float(str(v).replace("m", "").replace(",", ".").split(";")[0].strip())
    except ValueError:
        return None


def build_buildings(D, P, tiles, WORLD):
    footprints = []
    pending = []
    count = 0
    for a in D["areas"]:
        t = a["tags"]
        b = t.get("building")
        if not b or b in ("no", "construction", "ruins", "roof" if t.get("layer") == "1" else "~"):
            continue
        for pl in a["polys"]:
            try:
                poly = Polygon([P(*c) for c in pl["outer"]], [[P(*c) for c in h] for h in pl["inner"]])
                if not poly.is_valid:
                    poly = poly.buffer(0)
            except Exception:  # noqa: BLE001
                continue
            for pg in polys_of(poly):
                if pg.area < 12:
                    continue
                c = pg.centroid
                if not shapely.contains_xy(WORLD, c.x, c.y):
                    continue
                pg = shapely.geometry.polygon.orient(pg.simplify(0.15), 1.0)
                if pg.is_empty or not isinstance(pg, Polygon):
                    continue
                pending.append((a["id"], t, b, pg))
                footprints.append([(round(x, 2), round(z, 2)) for x, z in list(pg.exterior.coords)[:-1]])
                count += 1
    # mesh the buildings in parallel, grouped by chunk
    groups = defaultdict(list)
    for oid, t, b, pg in pending:
        c = pg.centroid
        k = tiles.key(c.x, c.y)
        groups[(k[0] // CHUNK, k[1] // CHUNK)].append((oid, t, b, shapely.to_wkb(pg)))
    ext = (tiles.minx, tiles.minz, tiles.minx + tiles.nx * TILE, tiles.minz + tiles.nz * TILE)
    import multiprocessing as mp
    with mp.Pool(WORKERS) as pool:
        for res in pool.imap_unordered(_bld_worker, [ext + (items,) for items in groups.values()], chunksize=1):
            merge_into(tiles, res)
    return footprints


def build_one(tiles, oid, t, b, pg):
    area = pg.area
    lv = parse_m(t.get("building:levels"))
    hgt = parse_m(t.get("height"))
    minh = parse_m(t.get("min_height")) or 0.0
    if b == "roof":
        minh = max(minh, 2.6)
    roof = t.get("roof:shape", "")
    house = b in HOUSE
    if hgt is None:
        if lv is not None:
            hgt = lv * 3.0 + (0.0 if roof in ("gabled", "hipped") or house else 0.6)
        elif house:
            hgt = 6.0
        elif b in ("apartments", "flats"):
            hgt = 12.0 + hrand(oid) * 9
        elif b in ("commercial", "retail", "office", "school", "hospital", "university", "college", "public", "civic"):
            hgt = 10.0 + hrand(oid) * 4
        elif b in ("industrial", "warehouse", "hangar", "manufacture", "sports_hall"):
            hgt = 8.0 + hrand(oid) * 3
        elif b in ("church", "cathedral"):
            hgt = 16.0
        elif b in ("garage", "garages", "shed", "carport", "hut", "kiosk", "toilets", "service", "transformer_tower", "bunker"):
            hgt = 2.7
        elif b == "roof":
            hgt = 4.0
        else:
            hgt = 3.0 if area < 50 else (6.0 if area < 250 else 8.5 + hrand(oid) * 4)
    hgt = max(hgt, minh + 2.0)
    # gable roof on simple, house-like footprints
    mrr = pg.minimum_rotated_rectangle
    simple = len(pg.interiors) == 0 and len(pg.exterior.coords) <= 9 and mrr.area > 0 and area / mrr.area > 0.86
    gable = simple and (roof in ("gabled", "hipped", "gambrel", "saltbox") or (roof == "" and (house or (b in ("yes", "residential") and area < 220))))
    if roof == "flat":
        gable = False
    modern = b in ("apartments", "commercial", "office", "retail", "industrial", "warehouse", "school", "hospital",
                   "university", "public", "sports_hall") or hgt > 13
    wall = tuple(c / 255 for c in hex_col(t.get("building:colour"))) if hex_col(t.get("building:colour")) else \
        hcol(oid, MODERN if modern and hrand(oid * 7) < 0.6 else BRICK)
    roofc = hcol(oid * 3, ROOF_TILE) if gable else hcol(oid * 3, ROOF_FLAT)
    if b in ("industrial", "warehouse", "garage", "garages", "shed", "carport"):
        wall = hcol(oid, [(0.55, 0.56, 0.55), (0.42, 0.45, 0.48), (0.62, 0.6, 0.55), (0.35, 0.38, 0.33)])
    c = pg.centroid
    tm = tiles.get(tiles.key(c.x, c.y))
    wall_h = hgt
    ridge = 0.0
    if gable:
        rc = list(mrr.exterior.coords)[:4]
        e0 = math.dist(rc[0], rc[1])
        e1 = math.dist(rc[1], rc[2])
        short = min(e0, e1)
        ridge = min(short * 0.5 * math.tan(math.radians(42)), 4.5)
        if hgt - ridge > 2.6 and parse_m(t.get("height")) is not None:
            wall_h = hgt - ridge  # height tag includes the roof
    floor_h = 3.0
    # walls (exterior + courtyards)
    for ring in [pg.exterior] + list(pg.interiors):
        pts = list(ring.coords)
        u = 0.0
        for i in range(len(pts) - 1):
            (ax, az), (bx, bz) = pts[i], pts[i + 1]
            L = math.hypot(bx - ax, bz - az)
            if L < 0.05:
                continue
            u1 = u + L / 3.2
            uv = [(u, minh / floor_h), (u, wall_h / floor_h), (u1, wall_h / floor_h), (u1, minh / floor_h)]
            # exterior oriented CCW (shapely orient sign=1) in x/z -> outward normal is to the right of a->b
            add_quad(tm, M_FACADE, (ax, minh, az), (ax, wall_h, az), (bx, wall_h, bz), (bx, minh, bz), wall, uv)
            u = u1
    if gable:
        rc = list(mrr.exterior.coords)[:4]
        if math.dist(rc[0], rc[1]) < math.dist(rc[1], rc[2]):
            rc = rc[1:] + rc[:1]
        # rc[0]-rc[1] is a long side, rc[1]-rc[2] a short side
        p0, p1, p2, p3 = rc
        m12 = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        m30 = ((p3[0] + p0[0]) / 2, (p3[1] + p0[1]) / 2)
        y0, y1 = wall_h, wall_h + ridge
        ov = 0.25  # eaves overhang
        A = [(p0[0], y0, p0[1]), (p1[0], y0, p1[1]), (p2[0], y0, p2[1]), (p3[0], y0, p3[1])]
        R1, R0 = (m12[0], y1, m12[1]), (m30[0], y1, m30[1])
        # make sure normals point outward/up
        quad_up(tm, M_SOLID, A[0], A[1], R1, R0, roofc)
        quad_up(tm, M_SOLID, A[2], A[3], R0, R1, roofc)
        # gable triangles (facade)
        tri_out(tm, M_FACADE, A[1], A[2], R1, wall, (c.x, c.y), wall_h / floor_h, ridge / floor_h)
        tri_out(tm, M_FACADE, A[3], A[0], R0, wall, (c.x, c.y), wall_h / floor_h, ridge / floor_h)
        # fill between the real walls and the roof rectangle (flat cap at wall height)
        add_flat(tm, M_SOLID, pg, wall_h - 0.02, roofc)
    else:
        add_flat(tm, M_SOLID, pg, wall_h, roofc)
        if hgt > 4 and len(pg.exterior.coords) < 40:
            # parapet edge
            pass


def hex_col(v):
    if not v:
        return None
    v = v.strip()
    named = {"white": (235, 235, 230), "red": (150, 70, 50), "brown": (110, 70, 50), "yellow": (210, 180, 120),
             "grey": (150, 150, 150), "gray": (150, 150, 150), "black": (50, 50, 50), "beige": (210, 195, 160)}
    if v.lower() in named:
        return named[v.lower()]
    if v.startswith("#") and len(v) == 7:
        try:
            return tuple(int(v[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            return None
    return None


def quad_up(tm, mat, a, b, c, d, col):
    na = np.cross(np.array(b) - np.array(a), np.array(c) - np.array(a))
    if na[1] < 0:
        a, b, c, d = a, d, c, b
    add_quad(tm, mat, a, b, c, d, col)


def tri_out(tm, mat, a, b, apex, col, center, v0, vr):
    n = np.cross(np.array(b) - np.array(a), np.array(apex) - np.array(a))
    mid = ((a[0] + b[0]) / 2, (a[2] + b[2]) / 2)
    out = (mid[0] - center[0], mid[1] - center[1])
    if n[0] * out[0] + n[2] * out[1] < 0:
        a, b = b, a
    L = math.dist((a[0], a[2]), (b[0], b[2])) / 3.2
    add_tri(tm, mat, a, b, apex, col, [(0, v0), (L, v0), (L / 2, v0 + vr)])


# ------------------------------------------------------------------ trees / lamps
def tree_mesh(tm, x, z, h, r, seed):
    trunk = (0.30, 0.22, 0.16)
    g = 0.75 + 0.25 * hrand(seed)
    leaf = (0.20 * g, 0.36 * g, 0.14 * g) if hrand(seed * 3) > 0.2 else (0.28 * g, 0.40 * g, 0.18 * g)
    th = h * 0.42
    add_trunk(tm, x, z, th, trunk)
    # low-poly crown: octahedron-ish with 8 faces split around the middle ring (6 sides)
    cy = th + r * 0.85
    ring = []
    for i in range(6):
        a = i * math.pi / 3 + hrand(seed * 5) * 1.0
        ring.append((x + math.cos(a) * r, cy + (0.15 if i % 2 else -0.15) * r, z + math.sin(a) * r))
    top = (x, cy + r * 1.05, z)
    bot = (x, th, z)
    for i in range(6):
        a, b = ring[i], ring[(i + 1) % 6]
        tri_outward(tm, M_SOLID, a, b, top, (x, cy, z), leaf)
        tri_outward(tm, M_SOLID, b, a, bot, (x, cy, z), tuple(v * 0.8 for v in leaf))


def add_trunk(tm, x, z, h, col):
    r = 0.12
    c = [(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r)]
    for i in range(4):
        (ax, az), (bx, bz) = c[i], c[(i + 1) % 4]
        # CCW square in x/z: outward normal is to the right of a->b (same as building walls)
        add_quad(tm, M_SOLID, (ax, 0.0, az), (ax, h, az), (bx, h, bz), (bx, 0.0, bz), col)


def tri_outward(tm, mat, a, b, c, center, col):
    n = np.cross(np.array(b) - np.array(a), np.array(c) - np.array(a))
    m = (np.array(a) + np.array(b) + np.array(c)) / 3 - np.array(center)
    if np.dot(n, m) < 0:
        a, b = b, a
    add_tri(tm, mat, a, b, c, col)


def build_lamps(D, P, graph_ways, tiles, WORLD):
    lamps = []
    osm = [(P(p["lat"], p["lon"])) for p in D["points"] if p["tags"].get("highway") == "street_lamp"]
    if len(osm) > 300:
        for x, z in osm:
            if shapely.contains_xy(WORLD, x, z):
                lamps.append((x, z, 0.0))
    else:
        for wy, _ in graph_ways:
            if wy["h"] in ("service", "motorway") or (wy["flags"] & 8):
                continue
            ls = LineString(wy["xy"])
            if ls.length < 20:
                continue
            d = 12.0
            while d < ls.length:
                a = ls.interpolate(d)
                b = ls.interpolate(min(ls.length, d + 1))
                dx, dz = b.x - a.x, b.y - a.y
                L = math.hypot(dx, dz) or 1
                rx, rz = dz / L, -dx / L
                off = wy["width"] / 2 + 0.8
                x, z = a.x + rx * off, a.y + rz * off
                if shapely.contains_xy(WORLD, x, z):
                    lamps.append((x, z, math.atan2(-rx, -rz)))
                d += 34.0
    for x, z, yaw in lamps:
        tm = tiles.get(tiles.key(x, z))
        add_box(tm, M_SOLID, x, 0.0, z, 0.12, 6.0, 0.12, (0.35, 0.36, 0.38), yaw)
        add_box(tm, M_LAMP, x + math.sin(yaw) * 0.5, 5.85, z + math.cos(yaw) * 0.5, 0.25, 0.12, 0.7, (0.9, 0.9, 0.85), yaw)
    print(f"  {len(lamps)} lamps")
    return lamps


# ------------------------------------------------------------------ 2D map
class MapCanvas:
    """Draws the 2D map tile by tile while the world is built (4096 px, saved at 4096 for zooming)."""
    S = 4096
    CMAP = {"grass": (196, 222, 176), "wood": (170, 204, 150), "pitch": (180, 216, 165), "farm": (222, 230, 190),
            "industrial": (215, 210, 215), "commercial": (232, 222, 214), "residential": (236, 233, 226),
            "parking": (215, 215, 215), "rail": (215, 208, 200), "pedestrian": (232, 225, 225), "walk": (236, 233, 226),
            "beach": (240, 230, 190)}

    def __init__(self, minx, minz, maxx, maxz):
        self.minx, self.minz = minx, minz
        self.sx = self.S / (maxx - minx)
        self.sz = self.S / (maxz - minz)
        self.img = Image.new("RGB", (self.S, self.S), (40, 46, 54))
        self.dr = ImageDraw.Draw(self.img)

    def T(self, x, z):
        return ((x - self.minx) * self.sx, self.S - (z - self.minz) * self.sz)

    def fill(self, g, col):
        for p in polys_of(g):
            if p.area < 4:
                continue
            self.dr.polygon([self.T(x, z) for x, z in p.exterior.coords], fill=col)

    def tile(self, areas, Wt, Rt, Ct, Ft, Bt):
        pass_ = None
        for cls, g, _ in reversed(areas):
            self.fill(g, self.CMAP.get(cls, (230, 230, 225)))
        self.fill(Wt, (156, 192, 226))
        self.fill(Bt, (205, 196, 188))
        self.fill(Ft, (238, 236, 232))
        self.fill(Ct, (226, 170, 160))
        self.fill(Rt, (255, 255, 255))

    def save(self, path):
        self.img.save(path)


if __name__ == "__main__":
    main()
