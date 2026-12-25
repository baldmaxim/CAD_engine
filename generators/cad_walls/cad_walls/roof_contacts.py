"""Общие стороны скатов кровли (v1.35): геометрия соседства для участков, ступеней и плоскостей.

1. Сторона `a` и сторона `b` — общие там, где идут рядом не дальше зазора шва.
2. Сосед ската — `Contact`: куски общей линии (посередине шва) и нормаль от `a` к `b`.
3. Накладка — заливка поверх скатов (дорожка, фундамент под оборудование). Плоскостью она не
   является: излом двух скатов идёт под ней дальше. Признаки: излом упирается в её прямую сторону
   либо оба ската граничат с ней по ломаной (плоскость с плоскостью граничит только по прямой).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise

import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from cad_walls.levels import _min_width, _parts

Edge = tuple[float, float, float, float]
Vec = tuple[float, float]

# Стороны одной общей линии: отклонение направлений не больше, косинус (около 10°).
SAME_LINE = 0.985
# Куски общей линии короче не учитываются, мм.
MIN_SIDE_MM = 20.0
# Окрестность, в которой проверяется, что сторона накладки прямая, мм.
PROBE_MM = 300.0
# Доля накладки в этой окрестности: половина круга с таким отклонением — прямая сторона.
HALF_TOLERANCE = 0.08


@dataclass(frozen=True)
class Side:
    """Кусок общей линии двух скатов и единичная нормаль от первого ко второму."""

    start: Vec
    end: Vec
    normal: Vec

    @property
    def length(self) -> float:
        return math.dist(self.start, self.end)


@dataclass(frozen=True)
class Contact:
    """Соседство скатов `a` < `b`."""

    a: int
    b: int
    sides: tuple[Side, ...]

    @property
    def length(self) -> float:
        return sum(s.length for s in self.sides)

    def _hull(self) -> BaseGeometry:
        return shapely.MultiPoint([p for s in self.sides for p in (s.start, s.end)]).convex_hull

    def points(self) -> list[Vec]:
        """Крайние точки общей линии: концы для прямой, вершины оболочки для ломаной.

        Мелкий излом прямой — неточность контура: на плече в десятки миллиметров он закрепил бы
        уклон поперёк линии, которого чертёж не задаёт.
        """
        hull = self._hull()
        ring = hull.exterior.coords[:-1] if hull.geom_type == "Polygon" else hull.coords
        found = [(float(p[0]), float(p[1])) for p in ring]
        if self.bent():
            return found
        return list(max(combinations(found, 2), key=lambda pair: math.dist(*pair)))

    def bent(self) -> bool:
        """Общая линия — ломаная: точки не лежат на одной прямой."""
        hull = self._hull()
        return hull.geom_type == "Polygon" and _min_width(hull) > PROBE_MM


def edges(geom: BaseGeometry) -> list[Edge]:
    """Стороны контуров и отверстий."""
    out: list[Edge] = []
    for poly in _parts(geom):
        for ring in (poly.exterior, *poly.interiors):
            xy = list(ring.coords)
            out += [(a[0], a[1], b[0], b[1]) for a, b in pairwise(xy) if a[:2] != b[:2]]
    return out


def edge_span(a: Edge, b: Edge, gap: float) -> tuple[float, float]:
    """Отрезок стороны `a` (мм от начала), напротив которого в пределах `gap` идёт сторона `b`."""
    ax, ay = a[2] - a[0], a[3] - a[1]
    length = math.hypot(ax, ay)
    ux, uy = ax / length, ay / length
    ends = [
        (
            (x - a[0]) * ux + (y - a[1]) * uy,  # вдоль стороны a
            (y - a[1]) * ux - (x - a[0]) * uy,  # в сторону от неё
        )
        for x, y in ((b[0], b[1]), (b[2], b[3]))
    ]
    (t0, d0), (t1, d1) = sorted(ends)
    if t1 - t0 <= 1e-9:
        return 0.0, 0.0
    slope = (d1 - d0) / (t1 - t0)
    low, high = max(t0, 0.0), min(t1, length)
    if abs(slope) > 1e-12:
        near, far = sorted((t0 + (-gap - d0) / slope, t0 + (gap - d0) / slope))
        low, high = max(low, near), min(high, far)
    elif abs(d0) > gap:
        return 0.0, 0.0
    return low, max(high, low)


def shared_mm(a: list[Edge], b: list[Edge], gap: float) -> float:
    """Длина общей границы двух скатов при зазоре не больше `gap` (касание углом — 0)."""
    return sum(high - low for ea in a for eb in b for low, high in [edge_span(ea, eb, gap)])


def _side(a: Edge, b: Edge, gap: float) -> Side | None:
    ax, ay, bx, by = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    if abs(ax * bx + ay * by) < SAME_LINE * la * lb:
        return None
    low, high = edge_span(a, b, gap)
    if high - low < MIN_SIDE_MM:
        return None
    ux, uy = ax / la, ay / la
    line = LineString([(b[0], b[1]), (b[2], b[3])])
    ends: list[Vec] = []
    for t in (low, high):
        x, y = a[0] + ux * t, a[1] + uy * t
        other = line.interpolate(line.project(Point(x, y)))
        ends.append(((x + other.x) / 2, (y + other.y) / 2))
    # контуры ориентированы: внутренность слева, наружу — вправо от направления стороны
    return Side(ends[0], ends[1], (uy, -ux))


def contacts(geoms: Sequence[BaseGeometry], gap: float, need: float) -> list[Contact]:
    """Соседства скатов с общей линией не короче `need` при шве не больше `gap`."""
    rims: list[Edge] = []
    owner: list[int] = []
    for i, geom in enumerate(geoms):
        for poly in _parts(geom):
            found = edges(orient(poly, 1.0))
            rims += found
            owner += [i] * len(found)
    if not rims:
        return []
    lines = [LineString([(e[0], e[1]), (e[2], e[3])]) for e in rims]
    left, right = STRtree(lines).query(lines, predicate="dwithin", distance=gap)
    sides: dict[tuple[int, int], list[Side]] = {}
    for i, j in sorted(zip(left.tolist(), right.tolist(), strict=True)):
        if owner[i] < owner[j]:
            side = _side(rims[i], rims[j], gap)
            if side is not None:
                sides.setdefault((owner[i], owner[j]), []).append(side)
    out = [Contact(a, b, tuple(found)) for (a, b), found in sorted(sides.items())]
    return [c for c in out if c.length >= need]


def loose_ends(contact: Contact, reach: float) -> list[Vec]:
    """Концы общей линии: точки, где она не продолжается другим своим куском."""
    ends = [(i, p) for i, s in enumerate(contact.sides) for p in (s.start, s.end)]
    return [p for i, p in ends if not any(j != i and math.dist(p, q) <= reach for j, q in ends)]


def _straight(geom: BaseGeometry, point: Vec) -> bool:
    """Точка — на прямой стороне контура: контур занимает половину её окрестности."""
    here = Point(point)
    at = shapely.get_point(shapely.shortest_line(geom.boundary, here), 0)
    disk = at.buffer(PROBE_MM)
    return bool(abs(geom.intersection(disk).area / disk.area - 0.5) <= HALF_TOLERANCE)


def overlays(
    geoms: Sequence[BaseGeometry],
    found: Sequence[Contact],
    gap: float,
    width: float = math.inf,
    size: float = math.inf,
) -> set[int]:
    """Номера накладок — не шире `width` мм и не больше `size` мм². Первой берётся заливка,
    прервавшая больше всего изломов: её собственные границы изломами не являются и у остальных
    больше не считаются.
    """
    narrow = [
        g.area <= size and (math.isinf(width) or g.buffer(-width / 2).is_empty) for g in geoms
    ]
    near: dict[int, set[int]] = {}
    bent = {(c.a, c.b) for c in found if c.bent()}
    for c in found:
        near.setdefault(c.a, set()).add(c.b)
        near.setdefault(c.b, set()).add(c.a)
    hits: list[tuple[int, int, int]] = []
    for c in found:
        for w in sorted(k for k in near[c.a] & near[c.b] if narrow[k]):
            pairs = [(min(w, k), max(w, k)) for k in (c.a, c.b)]
            if (c.a, c.b) not in bent and all(pair in bent for pair in pairs):
                hits.append((w, c.a, c.b))
            for end in loose_ends(c, 2 * gap):
                if geoms[w].distance(Point(end)) <= 2 * gap and _straight(geoms[w], end):
                    hits.append((w, c.a, c.b))
    out: set[int] = set()
    while True:
        count = Counter(w for w, a, b in hits if w not in out and not {a, b} & out)
        if not count:
            return out
        out.add(min(count, key=lambda w: (-count[w], w)))
