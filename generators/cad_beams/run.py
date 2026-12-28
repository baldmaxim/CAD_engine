"""Детерминированные тела и нетто-профиль плиты. JSON + PDF → JSON."""

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from shapely import Polygon, make_valid, set_precision, union_all
from shapely.affinity import affine_transform, scale
from shapely.errors import GEOSException
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sections import dimensions, read
from version import GENERATOR_VERSION

PARAMS = json.loads((Path(__file__).parent / "params/v1.json").read_text())
GRID = PARAMS["grid_m"]


def geometry(polys, *, support=False):
    items = []
    for shell, *holes in polys:
        p = Polygon(shell, holes)
        if support and not p.is_valid:
            # Миллиметровое округление опоры может свести две вершины в одну.
            fixed = union_all(list(components(make_valid(p))))
            if not math.isclose(fixed.area, p.area, abs_tol=1e-8):
                raise ValueError("ambiguous support")
            p = fixed
        if p.is_empty or not p.is_valid or p.area <= 0:
            raise ValueError("invalid ring")
        items.append(p)
    return union_all(items)


def components(p):
    if p.geom_type == "Polygon":
        if not p.is_empty and p.area > 0:
            yield p
    elif hasattr(p, "geoms"):
        for g in p.geoms:
            yield from components(g)


def rings(shape):
    return [
        [list(r.coords) for r in [p.exterior, *p.interiors]] for p in components(shape)
    ]


def metric(p):
    return set_precision(p, GRID)


def project(p, transform):
    return metric(set_precision(affine_transform(p, transform), 0.001))


def owner(e):
    d = e["details"]
    size = dimensions(d.get("label"))
    b = d.get("b_mm")
    if (
        size
        and d.get("section_source") == "own_label"
        and type(b) is int
        and size[0] <= b <= size[1]
        and size[2] == d.get("h_mm")
    ):
        return size


def group(e):
    d = e["details"]
    p = d.get("label_pt")
    if (
        isinstance(p, list)
        and len(p) == 4
        and all(type(n) in (float, int) and math.isfinite(n) for n in p)
        and p[0] < p[2]
        and p[1] < p[3]
    ):
        return str(d.get("label")), tuple(p)
    return (e["id"],)


def normalize(p, width, k, taper):
    x, y, u, v = p.bounds
    small = min(u - x, v - y)
    # При переменной ширине или на дуге исходный профиль важнее габарита.
    if taper or not small or abs(small * k - width) > PARAMS["width_tolerance_mm"]:
        return p
    ratio = width / (small * k)
    return scale(
        p,
        ratio if u - x < v - y else 1,
        ratio if u - x >= v - y else 1,
        origin="center",
    )


def choose(cuts, size, plate, thickness):
    found = [c for c in cuts if c.size == size]
    if len(found) > 1 and not all(c.relative and not c.levels for c in found):
        return
    if not found:
        return
    top = found[0].position(plate, thickness, size[2])
    if top is not None:
        return top, "разрез " + ", ".join(c.name + "–" + c.name for c in found)


def ledge(cuts, grouped, item, b, h, z, t, edge):
    # Ступень допустима только при совпадении двух полок, опорных отметок и секущей.
    a, y, u, v = item["polygon"].bounds
    tolerance = PARAMS["axis_tolerance_pt"]
    if abs(a - edge) > tolerance or v - y <= u - a:
        return
    solutions = []
    for cut in cuts:
        if not cut.step or not {z, z - h, z - t} <= cut.levels:
            continue
        w, inner, left, right, line = cut.step
        highs = [x for x in cut.levels if x > z]
        if w + inner != b or len(highs) != 1 or not left < a < u < right:
            continue
        hits = []
        for e in grouped:
            x, start, r, end = e["polygon"].bounds
            if abs(x - a) < tolerance and abs(r - u) < tolerance and start < line < end:
                hits.append(e)
        if len(hits) != 1:
            continue
        rise = highs[0] - z if hits[0] is item or owner(item) else 0
        solutions.append((w, rise, "разрез " + cut.name + "–" + cut.name))
    if len(solutions) == 1:
        return solutions[0]


def profiles(f, cuts):
    z, t, k = f["top"], f["thickness"], f["mm_per_pt"]
    groups = defaultdict(list)
    for e in f["items"]:
        try:
            e["polygon"] = geometry(e["polygons_pt"])
        except (ValueError, GEOSException):
            continue
        groups[group(e)].append(e)
    edge = geometry(f["slab_pt"]).bounds[0]
    zones = union_all([geometry(p) for p in f["zones_pt"]])
    for family in groups.values():
        own = [e for e in family if owner(e)]
        if len(own) != 1:
            continue
        label = own[0]
        size = owner(label)
        d = label["details"]
        width, h = d["b_mm"], d["h_mm"]
        if h <= t or (d.get("slab_t_mm") and d["slab_t_mm"] != [t]):
            continue
        for e in family:
            info = e["details"]
            p = e["polygon"]
            if p.intersection(zones).area > 0 or e.get("repeated"):
                continue
            if e is not label and (
                info.get("reason") != "no_own_label"
                or info.get("section_source") is not None
                or info.get("h_mm") is not None
                or info.get("b_mm") != width
                or info.get("h_candidate_mm") != h
                or info.get("seen_share", 0) < PARAMS["min_seen"]
                or len(info.get("ends", [])) != 2
                or not set(info["ends"]) <= {"support", "beam", "drawn"}
            ):
                continue
            resolved = choose(cuts, size, z, t)
            step = None
            if (
                not resolved
                and not f["rotation"]
                and not any(c.size == size for c in cuts)
            ):
                step = ledge(cuts, family, e, width, h, z, t, edge)
            if resolved:
                top, source = resolved
            elif step:
                top, source = z, step[2]
            else:
                continue
            tag = "подпись" if e is label else "продолжение по подписи"
            if size[0] != size[1]:
                tag += f", переменная ширина {size[0]}…{size[1]} мм"
            p = normalize(p, width, k, size[0] != size[1])
            yield e["id"], p, top - h, top, width, tag + ", " + source
            if step and step[1] > 0:
                x, y, _, end = p.bounds
                rim = p.intersection(box(x, y, x + step[0] / k, end))
                yield e["id"], rim, z, z + step[1], step[0], "выступ, " + source


def spans(f, cuts, sections):
    """Дополнительный пролёт: марка и подпись, непрерывная грань и обе опоры.
    Вычисляется только для черновика и не заменяет контур исходного документа.
    """
    if f["rotation"] or len(f["slab_pt"]) != 1:
        return
    ring = f["slab_pt"][0][0]
    bounds = {e["id"]: e["polygon"].bounds for e in f["items"] if "polygon" in e}
    posts = [geometry(p) for p in f["supports_pt"]]
    for cut in cuts:
        if not cut.span or not cut.size or cut.size[0] != cut.size[1]:
            continue
        if sum(c.name == cut.name for c in cuts) != 1:
            continue
        width, _, h = cut.size
        z = cut.position(f["top"], f["thickness"], h)
        if z is None or z <= f["top"]:
            continue
        x, low, high, lx, ly = cut.span
        w = width / f["mm_per_pt"]
        edges = sorted(
            (min(a, b), max(a, b), y)
            for (a, y), (b, v) in zip(ring, ring[1:] + ring[:1])
            if y == v and a != b and low < y < high - w
        )
        ys = [y for a, b, y in edges if a < x < b]
        if len(ys) != 1:
            continue
        y = ys[0]
        if not 0 < y - ly <= 35:
            continue
        edges = [e for e in edges if e[2] == y]
        if any(a[1] != b[0] for a, b in itertools.pairwise(edges)):
            continue
        start, end = edges[0][0], edges[-1][1]
        if not start <= lx <= end:
            continue
        left = []
        right = []
        for key, _, lo, hi, b, _ in sections:
            a, u, r, v = bounds[key]
            if hi != z:
                continue
            if abs(a - start) < 0.2 and abs(u - y) < 0.2 and lo == f["top"]:
                left.append(r)
            if (
                abs(a - end) < 0.2
                and abs(v - y - w) < 0.2
                and b == width
                and hi - lo == h
            ):
                right.append(a)
        if len(left) != 1 or len(right) != 1 or not left[0] < x < right[0]:
            continue
        a, b = left[0], right[0]
        if any(
            l < b - 0.2 and r > a + 0.2 and v > y and u < y + w
            for l, u, r, v in bounds.values()
        ):
            continue
        supports = [
            p
            for p in posts
            if a < p.bounds[0]
            and p.bounds[2] < b
            and p.bounds[1] <= y + 0.2
            and p.bounds[3] >= y + w
        ]
        if not supports:
            continue
        shape = box(a, y, b, y + w).difference(union_all(supports))
        if not any(p.bounds[0] < x < p.bounds[2] for p in components(shape)):
            continue
        if any(shape.intersection(geometry(p)).area > 0 for p in f["zones_pt"]):
            continue
        key = "pdf-cut-" + cut.name
        if key not in bounds:
            yield (
                key,
                shape,
                z - h,
                z,
                width,
                "по краю плиты и опорам, разрез " + cut.name + "–" + cut.name,
            )


def add_floor(f, cuts, obstacles):
    # Координаты тел в м. Разность по высоте берётся в мм один раз.
    z, t = f["top"], f["thickness"]
    slab = metric(geometry(f["slab"]))
    if slab.is_empty:
        return
    occupied = []
    result = []
    footprint = []
    sections = list(profiles(f, cuts))
    for key, local, lo, hi, width, source in sections + list(spans(f, cuts, sections)):
        poly = project(local, f["transform"])
        if poly.is_empty or not slab.intersects(poly):
            continue
        # Не имеем права переносить контур на постороннюю плиту.
        if slab.buffer(0.01).intersection(poly).area < poly.area * 0.95:
            continue
        if lo < z and (hi < z or lo > z - t):
            continue
        # На всём пролёте берём свободную часть профиля. У опор не допускаем
        # наложения на вертикали выше/ниже этажа или на соседнюю балку.
        conflict = [
            g
            for low, high, g in obstacles + occupied
            if low < hi and high > lo and g.intersects(poly)
        ]
        if conflict:
            poly = metric(poly.difference(union_all(conflict)))
            poly = union_all([p for p in components(poly) if p.area >= 1e-6])
        if poly.is_empty or poly.area < 0.0001:
            continue
        parts = rings(poly)
        if not parts:
            continue
        if lo < z:
            footprint.append(poly)
        result.append(
            {
                "id": key,
                "polygons_m": parts,
                "bottom_mm": lo,
                "top_mm": hi,
                "width_mm": width,
                "height_mm": hi - lo,
                "volume_m3": poly.area * (hi - lo) / 1000,
                "source": source,
            }
        )
        occupied.append((lo, hi, poly))
    if not result:
        return
    net = metric(slab.difference(union_all(footprint)))
    # Профиль площадью меньше квадратного миллиметра вырожден для формата IFC.
    net = union_all([p for p in components(net) if p.area >= 1e-6])
    if net.is_empty or not net.is_valid:
        return
    deduction = (slab.area - net.area) * t / 1000
    if deduction < 0 or deduction >= f["volume_m3"]:
        return
    obstacles.extend(occupied)
    return {
        "view": f["view"],
        "top": z,
        "beams": result,
        "slab": rings(net),
        "deduction": deduction,
    }


def run(data, cuts):
    if data["schema"] != "cad_beams.input.v1":
        raise ValueError("schema")
    rows = []
    for group in data["frames"]:
        try:
            obstacles = [
                (o["lo"], o["hi"], metric(geometry(o["polygons"], support=True)))
                for o in group["verticals"]
            ]
        except (ValueError, GEOSException):
            continue
        for f in group["floors"]:
            try:
                result = add_floor(f, cuts.get(f["page"], []), obstacles)
            except (ValueError, GEOSException):
                continue
            if result:
                rows.append(result)
    return {
        "schema": "cad_beams.output.v1",
        "version": GENERATOR_VERSION,
        "floors": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_bytes())
    pages = [f["page"] for group in data["frames"] for f in group["floors"]]
    cuts = read(args.pdf, pages, PARAMS)
    args.output.write_text(
        json.dumps(run(data, cuts), ensure_ascii=False, allow_nan=False)
    )
