"""Обводки PDF для блока `rooms` (v1.38) и кладка, которую движок не выделил.

1. Обводки страницы (`read_ink`) — отрезки в мм вида с оттенком, толщиной и признаком пунктира.
2. Потерянная кладка (`lost_masonry`): штриховка того же вида, что внутри распознанных стен, лежит
   там, где стены нет. Ячейка между тёмными линиями с такой штриховкой — стена.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import Frame, _union_all
from cad_walls.params import Params
from cad_walls.room_work import Work

Zone = tuple[float, float, float, float]
Floats = npt.NDArray[np.float64]
Flags = npt.NDArray[np.bool_]
Style = tuple[float, float]

# Точек на кривую Безье: дуга заменяется хордами.
ARC_STEPS = 12
# Штриховка кладки листа узнаётся не меньше чем по стольким штрихам внутри стен.
HATCH_COUNT = 20
# Штрих короче — излом узора, а не штрих, мм.
HATCH_MIN_MM = 40.0
# Линии вокруг потерянной кладки берутся не дальше, мм.
CELL_REACH_MM = 400.0
# Линия у стены считается дошедшей до неё с этим допуском, мм.
TOUCH_MM = 4.0


@dataclass(frozen=True)
class Ink:
    """Обводки вида: отрезки (N, 4) мм; `run` — длина исходной фигуры, мм."""

    seg: Floats
    shade: Floats
    width: Floats
    dashed: Flags
    run: Floats

    @staticmethod
    def of(rows: Sequence[tuple[float, float, float, float, float, float, bool, float]]) -> Ink:
        """Строки: x0, y0, x1, y1, оттенок, толщина, пунктир, длина фигуры."""
        a = np.array(rows, dtype=np.float64).reshape(-1, 8)
        return Ink(a[:, :4], a[:, 4], a[:, 5], a[:, 6] > 0, a[:, 7])

    def pick(self, mask: Flags) -> Ink:
        return Ink(
            self.seg[mask], self.shade[mask], self.width[mask], self.dashed[mask], self.run[mask]
        )

    def lines(self) -> npt.NDArray[np.object_]:
        return np.asarray(shapely.linestrings(self.seg.reshape(-1, 2, 2)), dtype=object)

    def length(self) -> Floats:
        return np.hypot(self.seg[:, 2] - self.seg[:, 0], self.seg[:, 3] - self.seg[:, 1])

    def styles(self) -> list[Style]:
        """Вид каждого отрезка: оттенок и толщина."""
        pairs = zip(self.shade.tolist(), self.width.tolist(), strict=True)
        return [(round(shade, 2), round(width, 2)) for shade, width in pairs]

    def solid(self, shade: float, shortest: float) -> Floats:
        """Сплошные отрезки не светлее `shade` у фигур не короче `shortest`, без дублей."""
        mask = (self.shade <= shade) & ~self.dashed
        seg = self.seg[mask & (self.run >= shortest) & (self.length() > 1.0)]
        flip = (seg[:, 0] > seg[:, 2]) | ((seg[:, 0] == seg[:, 2]) & (seg[:, 1] > seg[:, 3]))
        seg = np.where(flip[:, None], seg[:, [2, 3, 0, 1]], seg)
        return np.unique(np.round(seg, 1), axis=0).reshape(-1, 4)


def longer(line: LineString, by: float) -> LineString:
    (ax, ay), (bx, by_) = line.coords[0], line.coords[-1]
    size = math.dist((ax, ay), (bx, by_))
    if size <= 0:
        return line
    ux, uy = (bx - ax) / size, (by_ - ay) / size
    return LineString([(ax - ux * by, ay - uy * by), (bx + ux * by, by_ + uy * by)])


def _arc(p: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(ARC_STEPS + 1):
        t = i / ARC_STEPS
        w = ((1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t**3)
        x, y = (sum(k * q[n] for k, q in zip(w, p, strict=True)) for n in (0, 1))
        out.append((x, y))
    return out


def read_ink(page: Any, frame: Frame, view_zone: Zone | None) -> Ink:
    """Обводки страницы, задевающие вид, в мм вида."""
    rows: list[tuple[float, float, float, float, float, float, bool, float]] = []
    owner: list[int] = []
    paths = 0
    for d in page.get_cdrawings():
        color = d.get("color")
        if "s" not in str(d.get("type", "")) or not color:
            continue
        shade, width = float(max(color)), float(d.get("width") or 0.0)
        dashed = not str(d.get("dashes") or "[]").replace(" ", "").startswith("[]")
        for item in d["items"]:
            kind, pts = item[0], item[1:]
            if kind == "l":
                path = pts[:2]
            elif kind == "c":
                path = _arc(pts[:4])
            elif kind == "re":
                x0, y0, x1, y1 = pts[0][:4]
                path = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            else:
                continue
            total = sum(math.dist(path[n], path[n + 1]) for n in range(len(path) - 1)) * frame.k
            for n in range(len(path) - 1):
                rows.append((*path[n], *path[n + 1], shade, width, dashed, total))
                owner.append(paths)
            paths += 1
    ink = Ink.of(rows)
    pts = ink.seg.reshape(-1, 2)
    if page.rotation:
        m = page.rotation_matrix
        pts = pts @ np.array([[m.a, m.b], [m.c, m.d]]) + np.array([m.e, m.f])
    if view_zone is not None and rows:
        x0, y0, x1, y1 = view_zone
        ok = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        ids = np.array(owner)
        inside = np.zeros(paths, dtype=bool)
        inside[ids[ok.reshape(-1, 2).any(axis=1)]] = True
        keep = inside[ids]
        ink, pts = ink.pick(keep), pts.reshape(-1, 4)[keep].reshape(-1, 2)
    mm = np.column_stack([(pts[:, 0] - frame.ox) * frame.k, (frame.oy - pts[:, 1]) * frame.k])
    return Ink(mm.reshape(-1, 4), ink.shade, ink.width, ink.dashed, ink.run)


def lost_masonry(
    ink: Ink, masonry: BaseGeometry, solid: BaseGeometry, params: Params, work: Work
) -> list[Polygon]:
    """Стены, которых нет среди конструкций: штриховка кладки листа между тёмными линиями.

    Вид штриховки (оттенок и толщина) берётся по самим распознанным стенам; если такими же линиями
    на листе начерчено и другое, правило не применяется.
    """
    long = ink.pick((ink.length() >= HATCH_MIN_MM) & ~ink.dashed)
    if masonry.is_empty or not len(long.seg):
        return []
    mids = shapely.points((long.seg[:, :2] + long.seg[:, 2:]) / 2)
    inner = masonry.buffer(-TOUCH_MM)
    shapely.prepare(inner)
    shapely.prepare(solid)
    styles = long.styles()
    counts = Counter(styles[int(i)] for i in np.flatnonzero(shapely.contains(inner, mids)))
    if not counts:
        return []
    best, found = min(counts.items(), key=lambda c: (-c[1], c[0]))
    same = np.array([s == best for s in styles])
    out = same & ~shapely.intersects(solid, mids)
    if found < HATCH_COUNT or not out.any():
        return []
    if out.sum() > (1 - params.num("room_hatch_share")) * same.sum():
        return []
    strokes = long.lines()[out]
    near = _union_all([*shapely.buffer(strokes, CELL_REACH_MM)])
    dark = shapely.linestrings(ink.solid(params.num("room_facade_dark"), 0.0).reshape(-1, 2, 2))
    dark = dark[shapely.intersects(near, dark)]
    walls = near.intersection(solid.boundary)
    lines = [longer(line, TOUCH_MM) for line in dark]
    work.crossings(np.array(lines, dtype=object))
    cells = shapely.get_parts(shapely.polygonize([*shapely.get_parts(_union_all([*lines, walls]))]))
    if not len(cells):
        return []
    tree = STRtree(cells)
    owners, _ = tree.query(shapely.centroid(strokes), predicate="intersects")[::-1]
    half = params.num("room_hatch_wall_max_mm") / 2
    picked = [cells[int(i)] for i in sorted(set(owners.tolist()))]
    return [c for c in picked if isinstance(c, Polygon) and c.buffer(-half).is_empty]
