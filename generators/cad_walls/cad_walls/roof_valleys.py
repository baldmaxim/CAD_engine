"""Скаты участка кровли по линиям ендов и водоразделов (v1.35): листы без заливок.

Текста модуль не видит: воронка определяется самой геометрией линий.

1. Оболочка участка — внешний контур без отверстий с закрытыми узкими прорезями. Отрезки
   наращиваются в линию по направлению; разрыв (люк, шахта, подпись) допустим только между двумя
   начерченными кусками.
2. Воронка — узел, из которого не меньше двух линий ендов разных направлений доходят до оболочки.
   Выноска кончается на полке или рамке внутри участка и ендовой не считается; линия вдоль сторон
   участка — ендова, только если приходит в угол.
3. Линия между двумя воронками объединяет их в одну группу (дно лотка).
4. Ендовы и линии воронок режут оболочку на части. Часть, выходящая к двум группам, делится
   водоразделом — единственной сплошной линией от контура до контура между группами.
5. Скаты — части, обрезанные участком. Деление не признаётся (пустой список), если ендова
   обрывается посреди участка, у воронки есть развёрнутый угол, скат (или его кусок, отрезанный
   шахтой) не касается воронки или линии воронок, осталась неиспользованная косая линия от
   контура до контура или не сошлась площадь.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from cad_walls.levels import MITRE, OVERLAY_GRID_MM, Frame, _parts
from cad_walls.params import Params
from cad_walls.roof_index import StrokeIndex, Vec, _angle, _dist, _far, _near, _turn
from cad_walls.roof_lines import Strokes
from cad_walls.roof_system import TooComplexError

# Размеры значков заданы на бумаге: мм листа, в мм вида переводятся кадром (1 пт = 25,4/72 мм).
PT_MM = 25.4 / 72
# Концы линий одной воронки (центр и край кружка, пара кружков внахлёст) не дальше, мм листа.
NODE_PAPER_MM = 1.0
# Кусок линии короче — буква, стрелка, сторона кружка; мм листа.
PIECE_PAPER_MM = 1.0
# Кружок: доля площади описанной окружности (шестиугольник — 0,83, квадрат — 0,64).
CIRCLE_FILL = 0.8
# Полуширина прорези контура (древко стрелки, рамка подписи), которая закрывается, мм.
SLIT_MM = 300.0
# Куски одной линии: отклонение конца от продолжения, мм, и его рост с расстоянием (доля).
OFFSET_MM = 40.0
OFFSET_GROWTH = 0.01
# Разрыв линии между кусками вне отверстий участка, мм.
MAX_GAP_MM = 2000.0
# Линия не дошла до контура: продлевается не дальше, мм.
UNDER_MM = 300.0
# Линия вышла за контур: расстояние от её конца до контура не больше, мм.
OVER_MM = 1000.0
# Конец линии, вышедший на контур не дальше этого от его угла, — в углу, мм.
CORNER_MM = 300.0
# Воронка у стены: ендов может не быть со стороны стены, мм.
WALL_MM = 250.0
# Поворот контура, начиная с которого вершина — угол, градусы.
CORNER_ANGLE = 20.0
# Направления сторон участка: доля периметра и отклонение линии «вдоль стороны», градусы.
SIDE_SHARE = 0.1
SIDE_ANGLE = 2.0
# Лучи одного узла ближе по направлению — одна линия, градусы.
SAME_RAY_ANGLE = 2.0
# Угол ската у воронки: воронка — низшая точка плоскости, развёрнутым он быть не может, градусы.
MAX_NODE_ANGLE = 175.0
# Луч без продолжения длиннее этой доли пути до контура — оборванная ендова.
DANGLE_SHARE = 1 / 3
# Водораздел и посторонняя линия от контура до контура: доля сплошной части вне отверстий.
SOLID_SHARE = 0.95
# Линия от контура до контура ищется от куска внутри участка не короче, мм.
CHORD_PIECE_MM = 1000.0
# Неиспользованная косая линия мешает делению, если отрезает не меньше, доля участка.
CHORD_SHARE = 0.02
# Обрезок ската меньше отдаётся соседу, мм².
SCRAP_MM2 = 0.5e6
# Допуск суммы площадей скатов, доля участка.
AREA_TOLERANCE = 0.005
# Разбор стольких лучей узла занимает столько же, сколько один шаг наращивания линии.
RAYS_PER_STEP = 5
# Касание частей и точек после наложения, мм.
TOUCH_MM = 5.0


@dataclass(frozen=True)
class _Ray:
    """Линия от узла: дальний конец и точка выхода на оболочку (`None` — не дошла)."""

    far: Vec
    end: Vec | None


@dataclass
class _Node:
    at: Vec
    rays: list[_Ray]
    valleys: list[Vec]  # точки выхода ендов на оболочку
    broken: bool

    def leads_to(self, point: Vec, near: float) -> bool:
        """Одна из линий узла проходит через точку."""
        return any(LineString([self.at, r.far]).distance(Point(point)) <= near for r in self.rays)


def _wide_angles(angles: Sequence[float]) -> list[float]:
    """Биссектрисы развёрнутых углов между соседними направлениями."""
    ring = sorted(angles)
    pairs = zip(ring, [*ring[1:], ring[0] + 360], strict=True)
    return [(a + b) / 2 for a, b in pairs if b - a > MAX_NODE_ANGLE]


class _Splitter:
    """Участок, его оболочка и отрезки листа внутри неё."""

    def __init__(self, area: Polygon, strokes: Strokes, frame: Frame, steps: int) -> None:
        self.steps = steps  # остаток работы: шагов наращивания линий
        paper = frame.k / PT_MM  # мм вида в 1 мм листа
        self.node_mm = NODE_PAPER_MM * paper
        outer = Polygon(area.exterior)
        closed = outer.buffer(SLIT_MM, join_style=MITRE).buffer(-SLIT_MM, join_style=MITRE)
        self.shell = Polygon(max(_parts(closed.union(outer)), key=lambda g: g.area).exterior)
        self.border = self.shell.exterior
        self.holes = shapely.union_all([Polygon(h) for h in area.interiors])
        self.corners, self.sides = self._contour()

        flip = np.array([frame.k, -frame.k, frame.k, -frame.k])
        seg = (strokes - np.array([frame.ox, frame.oy, frame.ox, frame.oy])) * flip
        seg = np.unique(seg, axis=0)  # порядок отрезков не влияет на результат
        lines = shapely.linestrings(seg.reshape(-1, 2, 2))
        near = shapely.dwithin(lines, self.shell, self.node_mm)
        # рисунок люка и шахты внутри отверстия линию не продолжает
        near &= ~shapely.covered_by(lines, self.holes.buffer(TOUCH_MM))
        size = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
        long = size >= PIECE_PAPER_MM * paper
        self.glyphs = self._circles(seg[near & ~long])
        self.ends: Vec = seg[near & long].reshape(-1, 2, 2)
        self.index = StrokeIndex(self.ends, self.holes)
        self.grown: dict[tuple[int, int], Vec] = {}
        delta = self.ends[:, 1] - self.ends[:, 0]
        self.angles: Vec = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 180

    def _contour(self) -> tuple[Vec, list[float]]:
        """Углы оболочки и направления её главных сторон (градусы, период 90)."""
        pts = shapely.get_coordinates(self.border.simplify(self.node_mm / 2))[:-1]
        edge = np.roll(pts, -1, axis=0) - pts
        angle = np.degrees(np.arctan2(edge[:, 1], edge[:, 0]))
        turn = np.abs((angle - np.roll(angle, 1) + 180) % 360 - 180)
        size = np.hypot(edge[:, 0], edge[:, 1])
        sides: list[float] = []
        for a in angle[np.argsort(-size)]:
            same = np.abs((angle - a + 45) % 90 - 45) <= SIDE_ANGLE
            if size[same].sum() >= SIDE_SHARE * size.sum() and all(
                _turn(float(a), b, 90) > SIDE_ANGLE for b in sides
            ):
                sides.append(float(a))
        return pts[turn >= CORNER_ANGLE], sides

    def _circles(self, short: Strokes) -> Vec:
        """Центры кружков: замкнутые ломаные из коротких отрезков, близкие к кругу."""
        lines = shapely.linestrings(short.reshape(-1, 2, 2))
        rings = [Polygon(g.exterior) for g in _parts(shapely.polygonize(lines))]
        found = [(g, float(shapely.minimum_bounding_radius(g))) for g in rings]
        centres = [
            shapely.get_coordinates(g.centroid)[0]
            for g, radius in found
            if radius <= self.node_mm and g.area >= CIRCLE_FILL * math.pi * radius**2
        ]
        return np.array(centres, dtype=np.float64).reshape(-1, 2)

    # --- линии ---------------------------------------------------------------------------------

    def along_side(self, angle: float) -> bool:
        return any(_turn(angle, side, 90) <= SIDE_ANGLE for side in self.sides)

    def _spend(self, steps: int) -> None:
        self.steps -= steps
        if self.steps < 0:
            raise TooComplexError

    def grow(self, start: Vec, end: Vec) -> tuple[Vec, float]:
        """Наращивание линии за `end` кусками на её продолжении: дальний конец и сумма разрывов."""
        cur, gaps = end, 0.0
        while self.shell.covers(Point(cur)):
            self._spend(1)
            length = _dist(cur, start)
            unit = (cur - start) / length
            ahead = self.index.ahead(start, cur, unit, MAX_GAP_MM, OFFSET_MM, OFFSET_GROWTH)
            ends = self.ends[ahead]
            rel = ends - start
            along = rel[:, :, 0] * unit[0] + rel[:, :, 1] * unit[1]
            off = np.abs(rel[:, :, 0] * unit[1] - rel[:, :, 1] * unit[0])
            limit = OFFSET_MM + OFFSET_GROWTH * np.maximum(along - length, 0.0)
            low = along.min(axis=1)
            fits = (off <= limit).all(axis=1) & (along.max(axis=1) > length + TOUCH_MM) & (low > 0)
            for i in np.flatnonzero(fits)[np.argsort(low[fits], kind="stable")]:
                near, far = ends[i][np.argsort(along[i])]
                gap = 0.0
                if low[i] > length:  # разрыв над отверстием участка не считается
                    gap = float(LineString([cur, near]).difference(self.holes).length)
                if gap <= MAX_GAP_MM:
                    cur, gaps = far, gaps + gap
                    break
            else:
                break
        return cur, gaps

    def _exit(self, start: Vec, far: Vec) -> Vec | None:
        """Точка выхода линии на оболочку; не дошла или ушла далеко за контур — `None`."""
        beyond = _far(self.border, far)
        inside = self.shell.covers(Point(far))
        if beyond > (UNDER_MM if inside else OVER_MM):
            return None
        unit = (far - start) / _dist(far, start)
        reach = LineString([start, far + unit * (OVER_MM if inside else 0.0)])
        hits = shapely.get_coordinates(shapely.intersection(reach, self.border))
        if not len(hits):
            return None
        along = (hits[:, 0] - start[0]) * unit[0] + (hits[:, 1] - start[1]) * unit[1]
        if inside:  # недошедшая линия — первая точка за концом, вышедшая — последняя до конца
            along = along[along >= _dist(far, start) - TOUCH_MM]
            if not len(along):
                return None
        where = along.min() if inside else along.max()
        return np.asarray(start + unit * float(where), dtype=np.float64)

    def _attached(self, point: Vec, angle: float) -> bool:
        """К концу линии примыкает другая линия (полка или рамка выноски)."""
        near = self.angles[self.index.touching(point, OFFSET_MM)]
        return bool((np.abs((near - angle + 90) % 180 - 90) > SAME_RAY_ANGLE).any())

    # --- узлы ----------------------------------------------------------------------------------

    def _rays(self, at: Vec) -> list[_Ray]:
        """Линии, начинающиеся в узле, по одной на направление (самая длинная)."""
        found = self.index.starting(at, self.node_mm)
        ends = self.ends[found]
        gap = np.hypot(ends[:, :, 0] - at[0], ends[:, :, 1] - at[1])
        fars: list[Vec] = []
        for i in np.flatnonzero((gap <= self.node_mm).sum(axis=1) == 1):
            first = int(np.argmin(gap[i]))
            key = int(found[i]), first
            if key not in self.grown:
                self.grown[key], _ = self.grow(ends[i][first], ends[i][1 - first])
            fars.append(self.grown[key])
        self._spend(len(fars) // RAYS_PER_STEP)
        fars.sort(key=lambda far: -_dist(far, at))
        kept: list[_Ray] = []

        def new(far: Vec) -> bool:
            return all(_turn(_angle(far - at), _angle(r.far - at)) > SAME_RAY_ANGLE for r in kept)

        # линии, дошедшие до контура, важнее: недошедшая того же направления не нужна
        lost: list[Vec] = []
        for far in fars:
            if new(far):
                end = self._exit(at, far)
                if end is None:
                    lost.append(far)
                else:
                    kept.append(_Ray(far, end))
        for far in lost:
            if new(far):
                kept.append(_Ray(far, None))
        return kept

    def _node(self, at: Vec) -> _Node | None:
        """Узел-воронка: не меньше двух ендов, не лежащих на одной прямой."""
        rays = self._rays(at)
        valleys: list[Vec] = []
        broken = False
        for ray in rays:
            angle = _angle(ray.far - at)
            if self.along_side(angle) and (
                ray.end is None or not _near(self.corners, ray.end, CORNER_MM)
            ):
                continue
            short = self.shell.covers(Point(ray.far)) and _far(self.border, ray.far) > OFFSET_MM
            if short and self._attached(ray.far, angle):
                continue  # выноска
            if ray.end is not None:
                valleys.append(ray.end)
                continue
            unit = (ray.far - at) / _dist(ray.far, at)
            path = LineString([at, at + unit * self.border.length]).intersection(self.shell)
            broken |= short and _dist(ray.far, at) >= DANGLE_SHARE * float(path.length)
        turns = [_turn(_angle(a - at), _angle(b - at)) for a in valleys for b in valleys]
        if not any(SAME_RAY_ANGLE < t < MAX_NODE_ANGLE for t in turns):
            return None
        if _far(self.border, at) <= WALL_MM:
            if not _near(self.glyphs, at, self.node_mm):
                return None  # схождение линий на контуре (конец водораздела) — не воронка
            if _wide_angles([_angle(v - at) for v in valleys]):
                # воронка в стене: ендовы только с одной стороны, узел — на контуре
                foot = self.border.interpolate(self.border.project(Point(at)))
                at = np.array([foot.x, foot.y], dtype=np.float64)
        return _Node(at, rays, valleys, broken)

    def nodes(self) -> list[_Node]:
        """Воронки участка: узлы, где сходится больше всего косых концов."""
        oblique = np.array([not self.along_side(float(a)) for a in self.angles], dtype=bool)
        ends = self.ends[oblique].reshape(-1, 2)
        points = shapely.points(ends)
        ends = ends[shapely.dwithin(points, self.shell, self.node_mm)]
        points = shapely.points(ends)
        pairs = shapely.STRtree(points).query(points, "dwithin", self.node_mm)
        count = np.bincount(pairs[0], minlength=len(ends))
        free = count >= 2
        order = np.argsort(pairs[0], kind="stable")
        groups = np.split(pairs[1][order], np.cumsum(count)[:-1])
        out: list[_Node] = []
        failed: set[bytes] = set()  # концы одной точки дают один и тот же узел
        for i in np.lexsort((ends[:, 1], ends[:, 0], -count)):
            if not free[i]:
                continue
            at = np.median(ends[groups[i]], axis=0)
            if at.tobytes() in failed:
                continue
            node = self._node(at)
            if node is None:
                failed.add(at.tobytes())
                continue
            out.append(node)
            free &= np.hypot(*(ends - node.at).T) > 2 * self.node_mm
        return out

    # --- линии от контура до контура -------------------------------------------------------------

    def chords(self) -> list[LineString]:
        """Сплошные линии от контура до контура внутри оболочки, без повторов."""
        out: list[LineString] = []
        inner = shapely.length(shapely.intersection(self.index.lines, self.shell))
        done = inner < CHORD_PIECE_MM
        for i in np.argsort(-inner, kind="stable"):
            if done[i]:
                continue
            a, b = self.ends[i]
            high, gap_high = self.grow(a, b)
            low, gap_low = self.grow(high, a)
            ends = self._exit(low, high), self._exit(high, low)
            if ends[0] is None or ends[1] is None or _dist(ends[0], ends[1]) < self.node_mm:
                continue
            line = LineString([ends[1], ends[0]])
            done[self.index.covered(line.buffer(OFFSET_MM))] = True
            solid = float(line.difference(self.holes).length)
            if gap_high + gap_low <= (1 - SOLID_SHARE) * solid:
                out.append(line)
        return out


def _faces(shell: Polygon, cuts: Sequence[LineString]) -> list[Polygon]:
    """Части оболочки между линиями; узлы на миллиметровой сетке."""
    noded = shapely.union_all([shell.exterior, *cuts], grid_size=OVERLAY_GRID_MM)
    faces = _parts(shapely.polygonize([noded]))
    inside = shell.buffer(TOUCH_MM)
    return [f for f in faces if inside.covers(f.representative_point())]


def _attach(faces: list[Polygon], scraps: Sequence[Polygon]) -> None:
    """Обрезки присоединяются к части с самой длинной общей стороной."""
    for scrap in scraps if faces else ():
        shared = [float(shapely.length(scrap.intersection(f))) for f in faces]
        best = int(np.argmax(shared))
        joined = _parts(shapely.union(faces[best], scrap, grid_size=OVERLAY_GRID_MM))
        if shared[best] > 0 and len(joined) == 1:
            faces[best] = joined[0]


def _absorb(faces: Sequence[Polygon], groups: Sequence[Sequence[Vec]]) -> list[Polygon]:
    """Мелочь между ендовой и изгибом контура, не касающаяся воронок, отдаётся соседу."""
    main = [f for f in faces if f.area >= SCRAP_MM2 or _touched(f, groups)]
    _attach(main, [f for f in faces if f.area < SCRAP_MM2 and not _touched(f, groups)])
    return main


def _groups(nodes: Sequence[_Node], links: Sequence[tuple[int, int]]) -> list[list[Vec]]:
    """Точки воронок по группам, соединённым линиями."""
    group = list(range(len(nodes)))
    for a, b in links:
        old, new = group[b], group[a]
        group = [new if g == old else g for g in group]
    return [[n.at for n, g in zip(nodes, group, strict=True) if g == k] for k in sorted(set(group))]


def _touched(face: Polygon, groups: Sequence[Sequence[Vec]]) -> list[int]:
    return [k for k, pts in enumerate(groups) if any(_far(face, p) <= TOUCH_MM for p in pts)]


def _ridges(
    split: _Splitter, cuts: list[LineString], groups: Sequence[Sequence[Vec]]
) -> list[LineString] | None:
    """Водоразделы: каждая часть выходит ровно к одной группе; не определены — `None`."""
    ridges: list[LineString] = []
    chords: list[LineString] | None = None
    ends = shapely.multipoints([c.coords[-1] for c in cuts])
    for _ in range(len(groups)):
        faces = _faces(split.shell, [*cuts, *ridges])
        shared = [f for f in faces if len(_touched(f, groups)) > 1]
        if not shared:
            return ridges
        if chords is None:
            chords = split.chords()
        face, keys = shared[0], _touched(shared[0], groups)
        inside = face.buffer(CORNER_MM)
        # водораздел лежит в этой части и разводит группы: ни одна новая не выходит ко всем
        good = [
            c
            for c in chords
            if inside.covers(c)
            and len(parts := _faces(face, [c])) > 1
            and all(len(_touched(f, groups)) < len(keys) for f in parts)
        ]
        # конец водораздела обычно сходится с ендовами на контуре
        joined = [c for c in good if all(ends.distance(Point(p)) <= CORNER_MM for p in c.coords)]
        choice = joined or good
        if len(choice) != 1:
            return None
        ridges.append(choice[0])
    return None


def _open_angle(node: _Node, others: Sequence[Vec], shell: Polygon) -> bool:
    """У воронки есть развёрнутый угол, не занятый стеной."""
    for mid in _wide_angles([_angle(q - node.at) for q in (*node.valleys, *others)]):
        step = np.array([math.cos(math.radians(mid)), math.sin(math.radians(mid))])
        if shell.covers(Point(node.at + step * 2 * WALL_MM)):
            return True
    return False


def _unexplained(split: _Splitter, network: BaseGeometry) -> bool:
    """Косая линия от контура до контура, не вошедшая в деление, отрезает заметную часть."""
    known = network.buffer(split.node_mm)
    for chord in split.chords():
        a, b = (np.asarray(c, dtype=np.float64) for c in chord.coords)
        if split.along_side(_angle(b - a)) or known.covers(chord):
            continue
        sizes = sorted((f.area for f in _faces(split.shell, [chord])), reverse=True)
        if len(sizes) > 1 and sum(sizes[1:]) >= CHORD_SHARE * split.shell.area:
            return True
    return False


def _clip(faces: Sequence[Polygon], area: Polygon) -> list[Polygon]:
    """Части оболочки -> скаты участка; мелкие обрезки отдаются соседу с длинной общей стороной."""
    main: list[Polygon] = []
    scraps: list[Polygon] = []
    for face in faces:
        cut = shapely.intersection(face, area, grid_size=OVERLAY_GRID_MM)
        pieces = sorted(_parts(cut), key=lambda g: -g.area)
        main += [g for i, g in enumerate(pieces) if i == 0 or g.area >= SCRAP_MM2]
        scraps += [g for g in pieces[1:] if g.area < SCRAP_MM2]
    _attach(main, scraps)
    return main


def split_area(area: Polygon, strokes: Strokes, frame: Frame, p: Params) -> list[Polygon]:
    """Скаты участка `area` (мм вида) по линиям ендов; надёжно не разделился — пустой список,
    работы больше `roof_split_max_steps` — `TooComplexError`."""
    if area.is_empty or not len(strokes):
        return []
    split = _Splitter(area, strokes, frame, int(p.num("roof_split_max_steps")))
    nodes = split.nodes()
    if not nodes or any(n.broken for n in nodes):
        return []
    links = [
        (i, j)
        for i in range(len(nodes))
        for j in range(i + 1, len(nodes))
        if nodes[i].leads_to(nodes[j].at, split.node_mm)
        or nodes[j].leads_to(nodes[i].at, split.node_mm)
    ]
    cuts = [LineString([nodes[a].at, nodes[b].at]) for a, b in links]
    for i, node in enumerate(nodes):
        others = [nodes[a + b - i].at for a, b in links if i in (a, b)]
        if _open_angle(node, others, split.shell):
            return []
        cuts += [LineString([node.at, end]) for end in node.valleys]
    groups = _groups(nodes, links)
    ridges = _ridges(split, cuts, groups)
    if ridges is None:
        return []
    faces = _absorb(_faces(split.shell, [*cuts, *ridges]), groups)
    if len(faces) < 2 or any(len(_touched(f, groups)) != 1 for f in faces):
        return []
    if _unexplained(split, shapely.union_all([*cuts, *ridges])):
        return []
    out = _clip(faces, area)
    # кусок, отрезанный от воронки шахтой или прорезью, низшей точки не имеет
    low = shapely.union_all([*(Point(n.at) for n in nodes), *cuts[: len(links)]])
    if any(g.distance(low) > split.node_mm for g in out):
        return []
    if abs(sum(g.area for g in out) - area.area) > AREA_TOLERANCE * area.area:
        return []
    out = [Polygon(orient(g, 1.0)) for g in out]
    return sorted(out, key=lambda g: (-round(g.area), tuple(round(v) for v in g.bounds)))
