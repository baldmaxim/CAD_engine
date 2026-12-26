"""Координационные оси здания по маркам-кружкам листа: текстовый слой и векторные пути PDF.

На плане оси подписаны кружками с маркой («3.1», «3.А», «12», «Б/2»; общая ось соседних секций —
«4/5.1», ось на несколько секций — «12-14.Г», ось паркинга — «05», «0Е»). Кружок принимается, если
это замкнутый почти круговой путь (ломаная из ≥10 отрезков или ≥4 кривых Безье) диаметром в заданных
пределах и в нём ровно одна марка допустимого вида. Кружки одного диаметра, выстроенные в ряд
(одинаковый y), задают вертикальные оси; в колонку (одинаковый x) — горизонтальные. Длина ряда —
число разных марок в нём: два кружка одной оси на её концах ряда не образуют. Диаметр, дающий больше
всего выстроенных кружков, — марки осей; группа кружков другого диаметра с рядом и колонкой (оси
паркинга и соседних секций на сводном плане) добавляет марки, которых ещё нет; прочие кружки с
текстом (выноски, узлы) — в `rejected`.

Подтверждение линией: кружок, через центр которого проходит прямая (сумма отрезков одного
направления на линии через центр не короче `axis_line_min_len_ratio` диаметров, допуск
`axis_line_tol_pt`), — марка оси наверняка. Группа выбирается сначала по числу подтверждённых
кружков (если их не меньше `axis_line_min_proven`), потом по числу выстроенных: номера квартир и
помещений в кружках того же вида (лист 31 АР1 объекта 393) больше не перебивают оси, а группа
другого диаметра без линий к осям с линиями не добавляется. Без линий на листе выбор прежний.

Положение оси (v1.37) — у её линии, а не у кружка: в тесноте кружок отодвигают и соединяют с осью
изломанной выноской. У кружка перечисляются все линии: прямые через центр (`_lines_through`) и концы
всех ветвей выноски (`_leader_lines`). `confirmed: true` — только если линия одна и не короче
`axis_line_min_len_ratio` диаметров; вторая линия, тупик или разрыв ветви — `pos_pt` по центру
кружка и `confirmed: false`: такая ось может стоять не там. Кружки соседнего плана или сечения на
том же листе (`_views`) положение оси не усредняют, а если их сетка сдвинута, оси только их вида не
подтверждаются. Оси мелкого вида - схемы расположения корпусов, узла - не подтверждаются при любых
марках, но остаются на месте. `bubbles_pt` — центры кружков, как нарисованы.

Оси под углом к листу (секция, повёрнутая на плане; диагональные оси): кружок, линия через центр
которого отклонена от горизонтали и вертикали не меньше чем на `axis_oblique_min_deg`, в ряды и
колонки не идёт. Такие кружки собираются в семьи по углу линии (допуск
`axis_oblique_family_tol_deg`), угол — общий у параллельных (`axis_parallel_tol_deg`); для статуса
листа семья — одно направление; ось семьи — запись с `orient: "oblique"`, углом `angle_deg`
(направление линии на отображаемой странице, x вправо, y вниз, 0…180), точкой на оси `point_pt` и
положением `pos_pt` — смещением вдоль нормали (−sin, cos). Семья — от `axis_min_in_line` разных
марок. У вертикальных и горизонтальных осей поля прежние.

Марка — обычный текст PDF; если его в кружке нет, — аннотации «AutoCAD SHX Text»: AutoCAD рисует
шрифты SHX линиями, а текст кладёт скрытыми аннотациями (комплект 228-24 АР2: марки только так).

Кружок, разрезанный на пути по одному отрезку (объект 346, листы корпусов 2, 7, 8: 24 пути на
кружок, под ним белый квадрат), склеивается по общим концам отрезков и проверяется как один путь
(`_split_rings`). Группа кружков другого диаметра добавляется к осям, только если её диаметр
отличается от основного не больше чем в `axis_odd_diameter_ratio` раз: мелкие кружки схемы
расположения корпусов в углу листа (13,4 пт при 22,7 пт у осей корпуса) — не оси плана.

Координаты — в точках PDF, начало в левом верхнем углу ОТОБРАЖАЕМОЙ страницы (как у `heights.py` и
у привязки кадра чертежа). PyMuPDF отдаёт пути и слова в системе неповёрнутой страницы, поэтому
центры кружков переводятся матрицей `page.rotation_matrix`; сопоставление марок и кружков идёт до
перевода, в одной системе. Скрипт ничего не измеряет: оси — только привязка этажей друг к другу.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pymupdf

from cad_walls.errors import WallsError
from cad_walls.params import Params

LABEL = re.compile(
    # секция впереди: «3.1», «4/5.1», «12-14.Г», «0Е», «Б/2»
    r"(?:(?:\d{1,2}(?:[/\-]\d{1,2})?[.\-])?(?:\d{1,3}|0?[А-ЯЁA-Z]{1,2})(?:/\d{1,2})?"
    # секция после оси: «А.2», «11/3.2», «А/3.1», «1/4.1» (листы 393 и 20-1-2022)
    r"|(?:\d{1,3}|[А-ЯЁA-Z]{1,2})(?:/\d{1,2})?\.\d{1,2}"
    # корпус и буквенная ось: «1/Ж», «2/Е» (объект 346)
    r"|\d{1,2}/[А-ЯЁA-Z]{1,2}"
    # ось с одной строчной буквой: подземная часть «2п», «21п», «Цх», «Юп» (объект 346)
    r"|(?:\d{1,3}|[А-ЯЁA-Z]{1,2})[а-яё])"
    # штрих или звёздочка у дополнительной оси: «1*», «А'», «9′»
    r"[*'′’]?"
)
LINE_OPS = frozenset({"l", "c"})
SHX_TITLE = "AutoCAD SHX Text"
# Допуск совпадения концов отрезков, склеиваемых в кружок (`_split_rings`), пт.
SNAP_PT = 0.05


@dataclass(frozen=True)
class Bubble:
    """Кружок с маркой: центр и диаметр в системе страницы до поворота."""

    label: str
    cx: float
    cy: float
    d: float
    # Через центр проходит прямая оси (см. `_line_through`): решает выбор группы осей.
    proven: bool = False
    # Линия оси - через центр или по выноске (`_leader_lines`): угол, градусы 0…180, и её точка,
    # ближайшая к кружку. None - линия не найдена, положение оси известно только по кружку.
    angle: float | None = None
    axis_pt: tuple[float, float] | None = None
    # Концы линии оси (x0, y0, x1, y1): по ним видно, какие оси на листе пересекаются (`_views`).
    span: tuple[float, float, float, float] | None = None


def is_axis_label(text: str) -> bool:
    """Марка оси: необязательный номер секции («3.», «4/5.», «12-14.»), затем номер или буква(ы)
    (у паркинга — с нулём впереди: «0Е»), доля через «/»; или секция после оси («А.2», «11/3.2»);
    корпус и буква («1/Ж»); ось со строчной буквой («2п», «Цх»);
    в конце — штрих или звёздочка дополнительной оси («1*», «А'»)."""
    return LABEL.fullmatch(text) is not None


def _missing(message: str) -> dict[str, object]:
    return {
        "status": "missing",
        "message": message,
        "diameter_pt": None,
        "items": [],
        "conflicts": [],
        "rejected": 0,
    }


def _r2(v: float) -> float:
    return round(v, 2)


def _circle_center(drawing: dict[str, object], p: Params) -> tuple[float, float, float] | None:
    """Центр и диаметр, если путь — замкнутый круг подходящего размера; иначе None."""
    rect = cast(pymupdf.Rect, drawing["rect"])
    w, h = rect.width, rect.height
    d = (w + h) / 2
    if not p.num("axis_bubble_min_d_pt") <= d <= p.num("axis_bubble_max_d_pt"):
        return None
    if abs(w - h) > p.num("axis_square_tol") * max(w, h):
        return None
    items = cast(Sequence[Sequence[object]], drawing["items"])
    if not items or any(it[0] not in LINE_OPS for it in items):
        return None
    n_line = sum(1 for it in items if it[0] == "l")
    n_curve = len(items) - n_line
    if n_line < p.count("axis_min_segments") and n_curve < p.count("axis_min_beziers"):
        return None
    points: list[pymupdf.Point] = []
    for it in items:
        points.append(cast(pymupdf.Point, it[1]))
        points.append(cast(pymupdf.Point, it[-1]))
    closed = bool(drawing.get("closePath")) or (
        math.dist((points[0].x, points[0].y), (points[-1].x, points[-1].y)) <= 0.05 * d
    )
    if not closed:
        return None
    cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
    radius = d / 2
    tol = p.num("axis_circle_dev") * radius
    if any(abs(math.dist((pt.x, pt.y), (cx, cy)) - radius) > tol for pt in points):
        return None
    return cx, cy, d


def _split_rings(drawings: Sequence[dict[str, object]], p: Params) -> list[dict[str, object]]:
    """Замкнутые ломаные, разрезанные на пути по одному отрезку, — как пути для `_circle_center`.

    Берутся пути ровно из одного отрезка не длиннее хорды кружка наибольшего диаметра при
    `axis_min_segments` сторонах (с запасом 1,5); отрезки склеиваются по концам, совпадающим с
    допуском `SNAP_PT`. Связка, где у каждого конца ровно один сосед, — замкнутый путь.
    """
    n_min = p.count("axis_min_segments")
    longest = math.pi * p.num("axis_bubble_max_d_pt") / n_min * 1.5
    segs: list[tuple[pymupdf.Point, pymupdf.Point]] = []
    for drawing in drawings:
        items = cast(Sequence[Sequence[object]], drawing["items"])
        if len(items) != 1 or items[0][0] != "l":
            continue
        a, b = cast(pymupdf.Point, items[0][1]), cast(pymupdf.Point, items[0][2])
        if 0 < math.dist((a.x, a.y), (b.x, b.y)) <= longest:
            segs.append((a, b))
    if len(segs) < n_min:
        return []
    ends = [pt for a, b in segs for pt in (a, b)]
    cells: dict[tuple[int, int], list[int]] = {}
    for k, pt in enumerate(ends):
        cells.setdefault((math.floor(pt.x / SNAP_PT), math.floor(pt.y / SNAP_PT)), []).append(k)
    # Соседи каждого конца: концы других отрезков в допуске `SNAP_PT`.
    near: list[list[int]] = [[] for _ in ends]
    for k, pt in enumerate(ends):
        gx, gy = math.floor(pt.x / SNAP_PT), math.floor(pt.y / SNAP_PT)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cells.get((gx + dx, gy + dy), ()):
                    if j // 2 == k // 2:
                        continue
                    q = ends[j]
                    if abs(q.x - pt.x) <= SNAP_PT and abs(q.y - pt.y) <= SNAP_PT:
                        near[k].append(j)
    # Выносы оси (одиночный отрезок штрихпунктира, начинающийся в вершине кружка) - висячие
    # отрезки: у них конец без соседей. Их снимают, пока такие есть, - иначе вершина кружка,
    # где они примыкают, получает трёх соседей и кружок не склеивается (листы 346: выносы
    # 12-17 пт короче хорды-предела, листы корпусов 1 и 5).
    alive = set(range(len(segs)))

    def dangling(i: int) -> bool:
        return any(not any(j // 2 in alive for j in near[e]) for e in (2 * i, 2 * i + 1))

    queue = [i for i in range(len(segs)) if dangling(i)]
    while queue:
        i = queue.pop()
        if i not in alive or not dangling(i):
            continue
        alive.discard(i)
        queue.extend(j // 2 for e in (2 * i, 2 * i + 1) for j in near[e] if j // 2 in alive)
    parent = list(range(len(segs)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    partners = [0] * len(ends)
    for k in range(len(ends)):
        if k // 2 not in alive:
            continue
        for j in near[k]:
            if j // 2 in alive:
                partners[k] += 1
                ri, rj = root(k // 2), root(j // 2)
                if ri != rj:
                    parent[ri] = rj
    rings: dict[int, list[int]] = {}
    for i in sorted(alive):
        rings.setdefault(root(i), []).append(i)
    out: list[dict[str, object]] = []
    for members in rings.values():
        if len(members) < n_min:
            continue
        if any(partners[2 * i] != 1 or partners[2 * i + 1] != 1 for i in members):
            continue
        xs = [pt.x for i in members for pt in segs[i]]
        ys = [pt.y for i in members for pt in segs[i]]
        out.append(
            {
                "rect": pymupdf.Rect(min(xs), min(ys), max(xs), max(ys)),
                "items": [("l", segs[i][0], segs[i][1]) for i in members],
                "closePath": True,
            }
        )
    return out


def _label_at(words: Sequence[Sequence[object]], cx: float, cy: float, reach: float) -> str | None:
    """Марка кружка: слова с центром не дальше `reach` от центра кружка, склеенные без пробелов."""
    inside: list[tuple[float, float, str]] = []
    for word in words:
        x0, y0, x1, y1 = (float(cast(float, v)) for v in word[:4])
        if math.dist(((x0 + x1) / 2, (y0 + y1) / 2), (cx, cy)) <= reach:
            inside.append((round(y0, 0), x0, str(word[4])))
    if not inside:
        return None
    text = "".join(t for _, _, t in sorted(inside))
    return text if is_axis_label(text) else None


def _shx_words(page: pymupdf.Page) -> list[tuple[float, float, float, float, str]]:
    """Текст аннотаций «AutoCAD SHX Text» в виде слов: прямоугольник и строка."""
    out: list[tuple[float, float, float, float, str]] = []
    for annot in page.annots() or []:
        info = annot.info
        text = " ".join(str(info.get("content") or "").split())
        if str(info.get("title") or "") != SHX_TITLE or not text:
            continue
        r = annot.rect
        out.append((r.x0, r.y0, r.x1, r.y1, text))
    return out


def _segments(drawings: Sequence[dict[str, object]], min_len: float) -> list[tuple[float, ...]]:
    """Прямые отрезки путей листа длиннее `min_len`: из них проверяется линия оси."""
    out: list[tuple[float, ...]] = []
    for drawing in drawings:
        for it in cast(Sequence[Sequence[object]], drawing["items"]):
            if it[0] != "l":
                continue
            a, b = cast(pymupdf.Point, it[1]), cast(pymupdf.Point, it[2])
            if math.dist((a.x, a.y), (b.x, b.y)) >= min_len:
                out.append((a.x, a.y, b.x, b.y))
    return out


@dataclass(frozen=True)
class AxisLine:
    """Линия оси: точка на ней, ближайшая к опорной, и угол (градусы 0…180)."""

    x: float
    y: float
    angle: float
    # Сколько начерчено подряд от опорной точки, пт, и хватает ли этого оси.
    drawn: float = 0.0
    solid: bool = False
    span: tuple[float, float, float, float] | None = None

    def nearest(self, x: float, y: float) -> tuple[float, float]:
        """Точка линии, ближайшая к (x, y)."""
        a = math.radians(self.angle)
        t = (x - self.x) * math.cos(a) + (y - self.y) * math.sin(a)
        return self.x + t * math.cos(a), self.y + t * math.sin(a)


def _turn(a: float, b: float) -> float:
    """Угол между направлениями прямых, градусы 0…90."""
    return abs((a - b + 90) % 180 - 90)


def _line_through(
    segments: Sequence[tuple[float, ...]], cx: float, cy: float, d: float, p: Params
) -> float | None:
    """Угол прямой через центр кружка (градусы 0…180) или None: отрезки, чья линия ближе
    `axis_line_tol_pt` к центру, одного направления (до градуса) и вне кружка, вместе не короче
    `axis_line_min_len_ratio`·d.

    Линии осей к кружкам не примыкают и рвутся штрихпунктиром, поэтому считается сумма кусков на
    одной прямой, а не один отрезок от кружка.
    """
    tol = p.num("axis_line_tol_pt")
    need = p.num("axis_line_min_len_ratio") * d
    by_angle: dict[int, float] = {}
    for x0, y0, x1, y1 in segments:
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if abs((cx - x0) * dy - (cy - y0) * dx) / length > tol:
            continue
        # отрезок целиком внутри кружка (черта в самой марке) — не линия оси
        if max(math.dist((x0, y0), (cx, cy)), math.dist((x1, y1), (cx, cy))) <= d / 2:
            continue
        key = round(math.degrees(math.atan2(dy, dx))) % 180
        by_angle[key] = by_angle.get(key, 0.0) + length
    if not by_angle:
        return None
    # соседние градусы — одна прямая; угол - среднее двух соседних градусов по длине
    best_k = max(by_angle, key=lambda k: by_angle[k] + by_angle.get((k + 1) % 180, 0.0))
    low, high = by_angle[best_k], by_angle.get((best_k + 1) % 180, 0.0)
    if low + high < need:
        return None
    return (best_k + high / (low + high)) % 180


def _on_line(
    segments: Sequence[tuple[float, ...]], x: float, y: float, tol: float
) -> list[tuple[float, ...]]:
    """Отрезки, чья прямая проходит не дальше `tol` от точки."""
    return [
        s
        for s in segments
        if abs((x - s[0]) * (s[3] - s[1]) - (y - s[1]) * (s[2] - s[0]))
        <= tol * math.hypot(s[2] - s[0], s[3] - s[1])
    ]


def _starting_near(
    segments: Sequence[tuple[float, ...]], x: float, y: float, reach: float
) -> list[tuple[float, ...]]:
    """Отрезки, начинающиеся не дальше `reach` от точки; второй конец - где угодно."""
    return [
        s
        for x0, y0, x1, y1 in segments
        for s in ((x0, y0, x1, y1), (x1, y1, x0, y0))
        if math.dist(s[:2], (x, y)) <= reach
    ]


def _angle(s: Sequence[float]) -> float:
    return math.degrees(math.atan2(s[3] - s[1], s[2] - s[0]))


def _trace(
    pieces: Sequence[tuple[float, ...]],
    at: tuple[float, float],
    along: float,
    d: float,
    p: Params,
    need: float,
    start: float = 0.0,
    both: bool = False,
) -> AxisLine:
    """Прямая через точку `at` в направлении `along` (градусы) и сколько её начерчено подряд.

    Куски отобраны с точностью до градуса, и среди них бывают чужие: за сотни точек градус - уже
    другая линия. Поэтому прямые проводятся через точку и дальний конец каждого куска. Берётся та,
    по которой от точки (от окружности - `start`) подряд (до первого куска - не больше
    `axis_line_start_ratio`·d, между кусками - `axis_line_gap_ratio`·d) начерчено больше всего;
    наложенные куски считаются один раз. `both` - считать в обе стороны от точки, берётся большая.
    Ось - если начерчено не меньше `need`.
    Положение и угол - наименьшие квадраты по концам кусков этой прямой (вес - длина).
    """
    x, y = at
    tol = p.num("axis_line_tol_pt")
    gap = p.num("axis_line_gap_ratio") * d
    first = p.num("axis_line_start_ratio") * d
    near = [s for s in pieces if _turn(_angle(s), along) <= p.num("axis_same_line_tol_deg")]
    far = [max((s[:2], s[2:]), key=lambda e: math.dist(e, at)) for s in near]
    a0 = math.radians(along)
    angles = {round(math.degrees(math.atan2(ey - y, ex - x)) % 180, 2) for ex, ey in far}

    def run(angle: float) -> tuple[float, float, float, list[tuple[float, ...]]]:
        """Начерчено подряд, начало и конец этого участка вдоль прямой, её куски."""
        ux, uy = math.cos(angle), math.sin(angle)
        if ux * math.cos(a0) + uy * math.sin(a0) < 0:
            ux, uy = -ux, -uy
        on: list[tuple[float, ...]] = []
        spans: list[tuple[float, float]] = []
        for s in near:
            ax, ay, bx, by = s[0] - x, s[1] - y, s[2] - x, s[3] - y
            if abs(ax * uy - ay * ux) <= tol and abs(bx * uy - by * ux) <= tol:
                on.append(s)
                t0, t1 = ax * ux + ay * uy, bx * ux + by * uy
                spans.append((min(t0, t1), max(t0, t1)))
        best = (0.0, 0.0, 0.0)
        for sign in (1, -1) if both else (1,):
            drawn, end = 0.0, start
            limit = first
            for lo, hi in sorted(q if sign > 0 else (-q[1], -q[0]) for q in spans):
                if hi <= end:
                    continue
                if lo - end > limit:
                    break
                limit = gap
                drawn += hi - max(lo, end)
                end = hi
            if drawn > best[0]:
                best = (drawn, start * sign, end * sign)
        return (*best, on)

    drawn, lo, hi, on = max(
        (run(math.radians(a)) for a in sorted(angles)),
        key=lambda r: (r[0], sum(math.dist(s[:2], s[2:]) for s in r[3])),
        default=(0.0, 0.0, 0.0, []),
    )
    if not on:
        return AxisLine(x, y, along % 180)
    ends = [(ex, ey, math.dist(s[:2], s[2:])) for s in on for ex, ey in (s[:2], s[2:])]
    weight = sum(w for _, _, w in ends)
    mx = sum(ex * w for ex, _, w in ends) / weight
    my = sum(ey * w for _, ey, w in ends) / weight
    sxx = sum(w * (ex - mx) ** 2 for ex, _, w in ends)
    syy = sum(w * (ey - my) ** 2 for _, ey, w in ends)
    sxy = sum(w * (ex - mx) * (ey - my) for ex, ey, w in ends)
    line = AxisLine(mx, my, math.degrees(math.atan2(2 * sxy, sxx - syy) / 2) % 180)
    q = line.nearest(x, y)
    a = math.radians(line.angle)
    ux, uy = math.cos(a), math.sin(a)
    if ux * math.cos(a0) + uy * math.sin(a0) < 0:
        ux, uy = -ux, -uy
    span = (q[0] + lo * ux, q[1] + lo * uy, q[0] + hi * ux, q[1] + hi * uy)
    return AxisLine(*q, line.angle, drawn, drawn >= need, span)


def _lines_through(
    pieces: Sequence[tuple[float, ...]], cx: float, cy: float, d: float, p: Params
) -> list[AxisLine]:
    """Прямые через центр кружка, подходящие к нему самому: первый кусок не дальше
    `axis_line_start_ratio`·d от окружности. Чужая линия вдали от кружка - не его ось."""
    r, tol = d / 2, p.num("axis_line_tol_pt")
    need = p.num("axis_line_min_len_ratio") * d
    reach = r + p.num("axis_line_start_ratio") * d
    first: list[tuple[float, ...]] = []
    for s in pieces:
        ends = math.dist(s[:2], (cx, cy)), math.dist(s[2:], (cx, cy))
        inside = (cx - s[0]) * (cx - s[2]) + (cy - s[1]) * (cy - s[3]) < 0  # проходит через центр
        if max(ends) > r and (inside or min(ends) <= reach):
            first.append(s)
    out: list[AxisLine] = []
    # направление коротких штрихов неточно: сначала длинные, лежащее на готовой прямой не в счёт
    for s in sorted(first, key=lambda s: -math.dist(s[:2], s[2:])):
        if any(
            all(math.dist(e, line.nearest(*e)) <= 2 * tol for e in (s[:2], s[2:])) for line in out
        ):
            continue
        out.append(_trace(pieces, (cx, cy), _angle(s), d, p, need, r, both=True))
    return out


def _leader_lines(
    segments: Sequence[tuple[float, ...]], cx: float, cy: float, d: float, p: Params
) -> list[AxisLine | None]:
    """Куда ведут ветви изломанной выноски кружка; None - ветвь, которая до оси не доведена.

    В тесноте кружок ставят в стороне: от окружности по радиусу отходит короткий отрезок, от его
    конца - наклонный, от конца наклонного - сама ось, параллельная первому отрезку. Стык - общий
    конец (`SNAP_PT`), вся выноска не дальше `axis_leader_reach_ratio`·d от центра, оси после неё
    начерчено подряд не меньше `axis_line_seen_ratio`·d - сколько бы ни заняла сама выноска. Если
    первый отрезок продолжается прямо, излома нет; отрезок короче `axis_leader_min_bend_ratio`·d, от
    которого ничего не отходит, - засечка размера или сторона соседнего кружка, а не ветвь.
    """
    tol = p.num("axis_line_tol_pt")
    same = p.num("axis_same_line_tol_deg")
    tail = p.num("axis_line_seen_ratio") * d
    min_bend = p.num("axis_leader_min_bend_ratio") * d
    near = _starting_near(segments, cx, cy, p.num("axis_leader_reach_ratio") * d)

    def onward(s: tuple[float, ...]) -> list[tuple[float, ...]]:
        """Отрезки от конца `s`, кроме него самого."""
        return [
            n
            for n in near
            if abs(n[0] - s[2]) <= SNAP_PT
            and abs(n[1] - s[3]) <= SNAP_PT
            and math.dist(n[2:], s[:2]) > SNAP_PT
        ]

    def aside(s: tuple[float, ...], x: float, y: float) -> float:
        """Расстояние от точки до прямой отрезка."""
        cross = (x - s[0]) * (s[3] - s[1]) - (y - s[1]) * (s[2] - s[0])
        return abs(cross) / math.dist(s[:2], s[2:])

    out: list[AxisLine | None] = []
    for stub in near:
        rx, ry = stub[0] - cx, stub[1] - cy
        if abs(math.hypot(rx, ry) - d / 2) > p.num("axis_circle_dev") * d / 2:
            continue
        # наружу: линия поперёк кружка - не выноска
        if (stub[2] - stub[0]) * rx + (stub[3] - stub[1]) * ry <= 0:
            continue
        if aside(stub, cx, cy) > tol:
            continue
        bends = onward(stub)
        if any(_turn(_angle(b), _angle(stub)) <= same for b in bends):
            continue
        for bend in bends:
            # наклонный отрезок ведёт вперёд; поворот под прямым углом - контур стены, а не выноска
            if abs((_angle(bend) - _angle(stub) + 180) % 360 - 180) >= 90 - same:
                continue
            ends: list[AxisLine] = []
            for axis in onward(bend):
                # параллельность первому отрезку: его конец и центр кружка - на прямой вдоль оси
                ux, uy = axis[2] - axis[0], axis[3] - axis[1]
                forward = ux * (stub[2] - stub[0]) + uy * (stub[3] - stub[1]) > 0
                if not forward or aside((cx, cy, cx + ux, cy + uy), stub[2], stub[3]) > tol:
                    continue
                pieces = _on_line(segments, axis[0], axis[1], tol)
                line = _trace(pieces, (axis[0], axis[1]), _angle(axis), d, p, tail)
                ends.append(line)
            solid = [line for line in ends if line.solid]
            if solid:
                out.extend(solid)
            elif ends or math.dist(bend[:2], bend[2:]) >= min_bend:
                out.append(None)
    return out


def _only_line(found: Sequence[AxisLine | None], tol: float, same: float) -> AxisLine | None:
    """Единственная прямая среди найденных у кружка; разные прямые или недоведённая ветвь - None."""
    first = found[0] if found else None
    if first is None:
        return None
    for o in found:
        if o is None or _turn(o.angle, first.angle) > same:
            return None
        if math.dist((o.x, o.y), first.nearest(o.x, o.y)) > tol:
            return None
    return first


def _chains(values: Sequence[float], tol: float) -> list[list[int]]:
    """Индексы значений, сгруппированные цепочками: соседи в отсортированном ряду ближе `tol`."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    groups: list[list[int]] = []
    for i in order:
        if groups and values[i] - values[groups[-1][-1]] <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _by_diameter(bubbles: Sequence[Bubble], rel_tol: float) -> list[list[Bubble]]:
    """Группы кружков одного диаметра: от наименьшего, отклонение от первого в группе ≤ rel_tol."""
    out: list[list[Bubble]] = []
    for b in sorted(bubbles, key=lambda x: x.d):
        if out and b.d - out[-1][0].d <= rel_tol * out[-1][0].d:
            out[-1].append(b)
        else:
            out.append([b])
    return out


@dataclass(frozen=True)
class Aligned:
    """Кружок, выстроенный в ряд (vertical, положение — x) или в колонку (horizontal — y)."""

    bubble: Bubble
    orient: str
    pos: float
    # Положение взято с линии оси, а не из центра кружка.
    confirmed: bool


def _aligned(b: Bubble, orient: str) -> Aligned:
    """Ось кружка в ряду или колонке: положение - по линии этого направления, иначе по центру."""
    k, direction = (0, 90.0) if orient == "vertical" else (1, 0.0)
    if b.axis_pt is None or b.angle is None or _turn(b.angle, direction) > 45:
        return Aligned(b, orient, (b.cx, b.cy)[k], False)
    return Aligned(b, orient, b.axis_pt[k], True)


def _align(group: Sequence[Bubble], p: Params) -> list[Aligned]:
    """Ряды и колонки группы; кружок — к большему из своих ряда и колонки (равны — к ряду).

    Длина ряда и колонки — число разных марок: кружки одной оси на обоих её концах лежат на одной
    линии поперёк оси и ряда не образуют (у паркинга без ряда вертикальных осей они иначе
    перетягивали горизонтальную ось в вертикальные).
    """
    d = sum(b.d for b in group) / len(group)
    tol = p.num("axis_align_tol_ratio") * d
    need = p.count("axis_min_in_line")
    rows: dict[int, int] = {}
    cols: dict[int, int] = {}
    for chain in _chains([b.cy for b in group], tol):
        distinct = len({group[i].label for i in chain})
        for i in chain:
            rows[i] = distinct
    for chain in _chains([b.cx for b in group], tol):
        distinct = len({group[i].label for i in chain})
        for i in chain:
            cols[i] = distinct
    out: list[Aligned] = []
    for i, b in enumerate(group):
        n_row, n_col = rows[i], cols[i]
        if max(n_row, n_col) < need:
            continue
        out.append(_aligned(b, "vertical" if n_row >= n_col else "horizontal"))
    return out


def _absorb(
    best: Sequence[Aligned], bubbles: Sequence[Bubble], best_d: float, p: Params
) -> list[Aligned]:
    """Кружки другого диаметра на уже найденных осевых линиях: 3.Б и 3.В крупнее остальных.

    Кружок присоединяется, если его диаметр отличается от диаметра группы не более чем в
    `axis_odd_diameter_ratio` раз, центр лежит на линии (в ряду или колонке) найденных кружков
    с допуском `axis_align_tol_ratio` и такой марки в этой ориентации ещё нет. Новых рядов и
    колонок присоединённые кружки не создают.
    """
    tol = p.num("axis_align_tol_ratio") * best_d
    ratio = p.num("axis_odd_diameter_ratio")
    used = {(a.bubble.label, a.orient) for a in best}
    taken = {id(a.bubble) for a in best}
    rows = [a.bubble.cy for a in best if a.orient == "vertical"]
    cols = [a.bubble.cx for a in best if a.orient == "horizontal"]
    row_y = sum(rows) / len(rows) if rows else None
    col_x = sum(cols) / len(cols) if cols else None
    out: list[Aligned] = []
    for b in bubbles:
        if id(b) in taken or not best_d / ratio <= b.d <= best_d * ratio:
            continue
        on_row = row_y is not None and abs(b.cy - row_y) <= tol
        on_col = col_x is not None and abs(b.cx - col_x) <= tol
        if on_row == on_col:
            continue
        orient = "vertical" if on_row else "horizontal"
        if (b.label, orient) in used:
            continue
        used.add((b.label, orient))
        out.append(_aligned(b, orient))
    return out


def _lone(bubbles: Sequence[Bubble], solid: Sequence[Aligned], tol: float) -> list[Aligned]:
    """Кружки с косой линией, которой на листе никто не параллелен: в ряду или колонке осей плана
    это ось на месте кружка, без подтверждения; вне рядов - не ось (номер помещения, позиция).
    """
    marks = {a.bubble.label for a in solid}
    out: list[Aligned] = []
    for b in bubbles:
        rows = {
            a.orient
            for a in solid
            if abs(a.bubble.cy - b.cy if a.orient == "vertical" else a.bubble.cx - b.cx) <= tol
        }
        if len(rows) == 1 and b.label not in marks:
            blind = replace(b, angle=None, axis_pt=None, span=None, proven=False)
            out.append(_aligned(blind, rows.pop()))
    return out


def _other_diameters(
    best: Sequence[Aligned],
    groups: Sequence[Sequence[Aligned]],
    by_lines: bool,
    best_d: float = 0.0,
    ratio: float = 0.0,
) -> list[Aligned]:
    """Оси из групп другого диаметра: на сводном плане паркинг и секции подписаны кружками разного
    размера (лист 8 АР1.2 объекта 342: секции 16-20 — 22,7 пт, паркинг и секции 8-10 — 16,9 пт).

    Группа берётся, только если в ней есть и ряд, и колонка (выноски и узлы в одну линию осями не
    становятся), и только марками, которых в этой ориентации ещё нет: основную группу она не
    перебивает и конфликтов с ней не создаёт. Если основная группа подтверждена линиями
    (`by_lines`), другая берётся, только когда линиями подтверждена хотя бы половина её кружков:
    номера помещений в кружках стоят рядами и колонками, но линий осей через них нет.

    Группа с диаметром, отличным от `best_d` больше чем в `ratio` раз, не берётся (v1.23): схема
    расположения корпусов в углу листа объекта 346 (13,4 пт при 22,7 пт у осей корпуса) несёт марки
    других корпусов, и они садились на этаж как его оси.
    """
    used = {(a.bubble.label, a.orient) for a in best}
    out: list[Aligned] = []
    for aligned in groups:
        if aligned is best or {a.orient for a in aligned} != {"vertical", "horizontal"}:
            continue
        group_d = sum(a.bubble.d for a in aligned) / len(aligned)
        if best_d and ratio and not best_d / ratio <= group_d <= best_d * ratio:
            continue
        if by_lines and 2 * sum(1 for a in aligned if a.bubble.proven) < len(aligned):
            continue
        fresh = [a for a in aligned if (a.bubble.label, a.orient) not in used]
        used.update((a.bubble.label, a.orient) for a in fresh)
        out.extend(fresh)
    return out


def _centred(a: Aligned) -> Aligned:
    """Тот же кружок с положением по центру, без линии."""
    return Aligned(
        a.bubble, a.orient, a.bubble.cx if a.orient == "vertical" else a.bubble.cy, False
    )


def _width(points: Sequence[tuple[float, float]], nx: float, ny: float) -> float:
    """Разброс точек вдоль нормали (nx, ny)."""
    along = [x * nx + y * ny for x, y in points]
    return max(along) - min(along)


def _spread(found: Sequence[Aligned]) -> float:
    return max(a.pos for a in found) - min(a.pos for a in found)


def _nearest_cluster(
    found: Sequence[Aligned], tol: float, zone: tuple[float, float] | None
) -> tuple[list[Aligned], float] | None:
    """Кружки одной марки в расхождении: те, что у вида плана, если они однозначно ближе всех, и
    смещение до ближайшего из остальных положений.

    На листе два плана с одной сеткой (корпус 3 объекта 346: «План выхода на кровлю» над «Планом
    кровли») - одна марка подписана дважды, на каждом плане. Положения дальше `tol` друг от друга
    образуют кластеры; `zone` - отрезок вида плана вдоль оси марки (x для вертикальных, y для
    горизонтальных). Берётся кластер, ближайший к виду, при условии что остальные дальше от него
    не меньше чем на `tol`.
    """
    if zone is None:
        return None
    order = sorted(found, key=lambda a: a.pos)
    clusters: list[list[Aligned]] = []
    for a in order:
        if clusters and a.pos - clusters[-1][-1].pos <= tol:
            clusters[-1].append(a)
        else:
            clusters.append([a])
    lo, hi = zone

    def mean(cluster: Sequence[Aligned]) -> float:
        return sum(a.pos for a in cluster) / len(cluster)

    def gap(cluster: Sequence[Aligned]) -> float:
        return max(lo - mean(cluster), mean(cluster) - hi, 0.0)

    ranked = sorted(clusters, key=gap)
    if len(ranked) < 2 or gap(ranked[1]) - gap(ranked[0]) < tol:
        return None
    return ranked[0], mean(ranked[1]) - mean(ranked[0])


def _crossed(p: Sequence[float], q: Sequence[float]) -> bool:
    """Отрезки (x0, y0, x1, y1) пересекаются или касаются."""

    def side(s: Sequence[float], x: float, y: float) -> float:
        return (s[2] - s[0]) * (y - s[1]) - (s[3] - s[1]) * (x - s[0])

    return (
        side(p, q[0], q[1]) * side(p, q[2], q[3]) <= 0
        and side(q, p[0], p[1]) * side(q, p[2], p[3]) <= 0
    )


def _rows(lined: Sequence[Bubble], p: Params) -> list[list[Bubble]]:
    """Кружки, чьи линии ни с чем не пересеклись, - по рядам: оси разреза параллельны и стоят в
    одном ряду поперёк своих линий. Марка повторяется в ряду на другом месте - видов рядом два, где
    граница, неизвестно: каждая линия остаётся сама по себе.

    Ряды одного направления, у которых не меньше двух общих марок стоят на тех же линиях и не
    больше одной - на других, - одни и те же оси, подписанные с двух концов.
    """
    line_tol = 2 * p.num("axis_line_tol_pt")
    same = p.num("axis_oblique_family_tol_deg")
    families: list[list[Bubble]] = []
    for b in lined:
        for family in families:
            if _turn(cast(float, b.angle), cast(float, family[0].angle)) <= same:
                family.append(b)
                break
        else:
            families.append([b])
    out: list[list[Bubble]] = []
    for family in families:
        angle = cast(float, family[0].angle)
        if _off_grid(angle) < p.num("axis_oblique_min_deg"):
            angle = 90.0 * round(angle / 90)
        ux, uy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        tol = p.num("axis_align_tol_ratio") * sum(b.d for b in family) / len(family)
        rows: list[dict[str, list[tuple[float, Bubble]]]] = []
        for chain in _chains([b.cx * ux + b.cy * uy for b in family], tol):
            row: dict[str, list[tuple[float, Bubble]]] = {}
            places = [(q[1] * ux - q[0] * uy, i) for i in chain if (q := family[i].axis_pt)]
            for place, i in sorted(places):
                row.setdefault(family[i].label, []).append((place, family[i]))
            if any(found[-1][0] - found[0][0] > line_tol for found in row.values()):
                rows.extend({m: [one]} for m, found in row.items() for one in found)
            else:
                rows.append(row)
        kept: list[dict[str, list[tuple[float, Bubble]]]] = []
        for row in rows:
            for other in kept:
                apart = [abs(row[m][0][0] - other[m][0][0]) > line_tol for m in row if m in other]
                if apart.count(False) >= 2 and apart.count(True) <= 1:
                    for m, found in row.items():
                        other.setdefault(m, []).extend(found)
                    break
            else:
                kept.append(row)
        out.extend([b for found in row.values() for _, b in found] for row in kept)
    return out


def _views(
    bubbles: Sequence[Bubble], zone: tuple[float, float, float, float] | None, p: Params
) -> tuple[dict[int, int], set[int]]:
    """Номер вида листа для кружков с линией (по `id`) и кружки мелких видов - схем.

    На листе бывают несколько планов с одной сеткой, разрезы и сечения со своими кружками осей. Вид
    - связная группа пересекающихся линий осей; оси разреза друг друга не пересекают, их вид - ряд
    кружков (`_rows`). Мелкий вид - габарит линий и кружков не больше `axis_scheme_max_size_pt` или
    доли `axis_scheme_max_size_ratio` наибольшего вида листа: это схема расположения корпусов или
    узел, а не план, какими бы ни были марки. Главный вид (0) - не мелкий, больше других
    перекрытый прямоугольником вида `zone`, при равенстве или без него - с большим числом марок.
    """
    lined = [b for b in bubbles if b.span is not None]
    spans = [cast(tuple[float, float, float, float], b.span) for b in lined]
    same = p.num("axis_oblique_family_tol_deg")
    left = set(range(len(lined)))
    groups: list[list[Bubble]] = []
    alone: list[Bubble] = []
    while left:
        queue = [min(left)]
        left.discard(queue[0])
        view: list[Bubble] = []
        while queue:
            i = queue.pop()
            view.append(lined[i])
            crossed = {
                j
                for j in left
                if _turn(_angle(spans[i]), _angle(spans[j])) > same and _crossed(spans[i], spans[j])
            }
            left -= crossed
            queue.extend(crossed)
        if len(view) > 1:
            groups.append(view)
        else:
            alone.extend(view)
    views: list[tuple[float, float, int, list[Bubble]]] = []
    for view in [*groups, *_rows(alone, p)]:
        ends = [cast(tuple[float, float, float, float], b.span) for b in view]
        xs = [x for b, s in zip(view, ends, strict=True) for x in (b.cx, s[0], s[2])]
        ys = [y for b, s in zip(view, ends, strict=True) for y in (b.cy, s[1], s[3])]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        area = 0.0
        if zone is not None:
            w, h = min(x1, zone[2]) - max(x0, zone[0]), min(y1, zone[3]) - max(y0, zone[1])
            area = max(w, 0.0) * max(h, 0.0)
        views.append((max(x1 - x0, y1 - y0), area, len({b.label for b in view}), view))
    limit = max(
        p.num("axis_scheme_max_size_pt"),
        p.num("axis_scheme_max_size_ratio") * max((v[0] for v in views), default=0.0),
    )
    views.sort(key=lambda v: (v[0] <= limit, -v[1], -v[2]))
    return (
        {id(b): n for n, (_, _, _, view) in enumerate(views) for b in view},
        {id(b) for size, _, _, view in views if size <= limit for b in view},
    )


def _slanted_apart(slanted: Sequence[Bubble], tol: float, same: float) -> bool:
    """Есть ли марка оси под углом, кружок которой стоит дальше `tol` от линии её же повтора."""
    for a in slanted:
        if a.axis_pt is None or a.angle is None:
            continue
        nx, ny = -math.sin(math.radians(a.angle)), math.cos(math.radians(a.angle))
        for b in slanted:
            if b.label != a.label or b.angle is None or _turn(a.angle, b.angle) > same:
                continue
            if _width([a.axis_pt, b.axis_pt or (b.cx, b.cy)], nx, ny) > tol:
                return True
    return False


def _merge(
    aligned: Sequence[Aligned],
    tol: float,
    p: Params,
    zone: tuple[float, float, float, float] | None = None,
    slanted: Sequence[Bubble] = (),
) -> tuple[list[dict[str, object]], list[str], set[int]]:
    """Одна запись на (марка, ориентация); дубли дальше `tol` - конфликт, марка выпадает.

    Исключение - лист с двумя планами одной сетки: `zone` (прямоугольник вида, пт) выбирает план,
    но только целиком - все расходящиеся марки выбраны однозначно, а второй план у всех смещён на
    один и тот же вектор (копия плана). Иначе (вид захватывает оба плана, марки выбираются
    вразнобой) - конфликты, как без `zone`.

    Дубли в пределах `tol` - одна ось, но положение берётся только с её линии: кружок без линии
    может стоять в стороне. Если сами кружки стоят на одном месте, а линия найдена не у всех, это
    одна ось и конфликта нет. Линии дублей не совпадают (с точностью двух допусков линии) - это
    кружки разных видов листа (соседний план, сечение): берётся линия одного вида, главного
    (`_views`), а оси, которых в нём нет, остаются на месте без подтверждения - сетка их вида
    сдвинута. Разошлась одна марка внутри одного вида - без подтверждения остаётся только она.
    Оси мелкого вида (схемы в углу листа) не подтверждаются никогда.

    `slanted` - кружки осей под углом: они участвуют в разборе видов, и третьим возвращаются те
    из них (`id`), чей вид сдвинут или мелок.
    """
    line_tol = 2 * p.num("axis_line_tol_pt")
    keyed: dict[tuple[str, str], list[Aligned]] = {}
    for a in aligned:
        keyed.setdefault((a.bubble.label, a.orient), []).append(a)
    picks: dict[tuple[str, str], tuple[list[Aligned], float]] = {}
    split = [key for key, found in keyed.items() if _spread(found) > tol]
    if zone is not None and split:
        for key in split:
            span = (zone[0], zone[2]) if key[1] == "vertical" else (zone[1], zone[3])
            chosen = _nearest_cluster(keyed[key], tol, span)
            if chosen is not None:
                picks[key] = chosen
        shifts: dict[str, list[float]] = {"vertical": [], "horizontal": []}
        for (_label, orient), (_found, shift) in picks.items():
            shifts[orient].append(shift)
        agreed = len(picks) == len(split) and all(
            max(v) - min(v) <= tol for v in shifts.values() if v
        )
        if not agreed:
            picks = {}
    items: list[dict[str, object]] = []
    conflicts: set[str] = set()
    views, small = _views([*(a.bubble for a in aligned if a.confirmed), *slanted], zone, p)
    # Сетки видов листа сдвинуты: это видно по любой общей марке, в том числе по той, что дальше
    # выпадет в конфликт или выберется по `zone`.
    apart = [
        {views.get(id(a.bubble)) for a in found}
        for found in keyed.values()
        if any(a.confirmed for a in found) and _spread(found) > line_tol
    ]
    shifted = (
        len(apart) > 1
        or any(len(of) > 1 for of in apart)
        or _slanted_apart(slanted, line_tol, p.num("axis_oblique_family_tol_deg"))
    )
    outside: set[tuple[str, str]] = set()
    for (label, orient), found in keyed.items():
        if (label, orient) in picks:
            found = picks[(label, orient)][0]
        lined = [a for a in found if a.confirmed]
        if _spread(found) > tol and _spread([_centred(a) for a in found]) > tol:
            conflicts.add(label)
            continue
        confirmed = bool(lined)
        if lined:
            view = min(views[id(a.bubble)] for a in lined)
            if view > 0:
                outside.add((label, orient))
            if _spread(lined) > line_tol:
                lined = [a for a in lined if views[id(a.bubble)] == view]
                confirmed = _spread(lined) <= line_tol
            confirmed = confirmed and not all(id(a.bubble) in small for a in lined)
        # кружки на одном месте, а линии их ведут к разным осям - остаётся место кружков
        if _spread(lined or found) > tol:
            found = [_centred(a) for a in found]
            lined, confirmed = [], False
        positions = [a.pos for a in lined or found]
        centers = sorted({(_r2(a.bubble.cx), _r2(a.bubble.cy)) for a in found})
        items.append(
            {
                "label": label,
                "orient": orient,
                "pos_pt": _r2(sum(positions) / len(positions)),
                "bubbles_pt": [[x, y] for x, y in centers],
                "confirmed": confirmed,
            }
        )
    for it in items:
        if shifted and (it["label"], it["orient"]) in outside:
            it["confirmed"] = False
    items.sort(key=lambda it: (it["orient"] != "vertical", cast(float, it["pos_pt"])))
    strange = small | {id(b) for b in slanted if shifted and views.get(id(b), 0) > 0}
    return items, sorted(conflicts), strange


def _to_display(page: pymupdf.Page, bubbles: Sequence[Bubble]) -> list[Bubble]:
    """Центры кружков — в системе отображаемой страницы (с учётом /Rotate)."""
    if not page.rotation:
        return list(bubbles)
    turn = pymupdf.Matrix(page.rotation_matrix)
    turn.e = turn.f = 0
    out: list[Bubble] = []
    for b in bubbles:
        pt = pymupdf.Point(b.cx, b.cy) * page.rotation_matrix
        angle = b.angle
        if angle is not None:
            u = pymupdf.Point(math.cos(math.radians(angle)), math.sin(math.radians(angle))) * turn
            angle = math.degrees(math.atan2(u.y, u.x)) % 180
        axis_pt, span = b.axis_pt, b.span
        if axis_pt is not None and span is not None:
            q, s, e = (
                pymupdf.Point(*v) * page.rotation_matrix for v in (axis_pt, span[:2], span[2:])
            )
            axis_pt, span = (q.x, q.y), (s.x, s.y, e.x, e.y)
        out.append(Bubble(b.label, pt.x, pt.y, b.d, b.proven, angle, axis_pt, span))
    return out


def _find_bubbles(page: pymupdf.Page, p: Params) -> list[Bubble]:
    words = cast(Sequence[Sequence[object]], page.get_text("words"))
    shx: list[tuple[float, float, float, float, str]] | None = None
    drawings = page.get_drawings()
    circles: list[tuple[float, float, float, str]] = []
    for drawing in [*drawings, *_split_rings(drawings, p)]:
        circle = _circle_center(drawing, p)
        if circle is None:
            continue
        cx, cy, d = circle
        reach = p.num("axis_label_reach_ratio") * d / 2
        label = _label_at(words, cx, cy, reach)
        if label is None:
            if shx is None:
                shx = _shx_words(page)
            label = _label_at(shx, cx, cy, reach) if shx else None
        if label is not None:
            circles.append((cx, cy, d, label))
    if not circles:
        return []
    segments = _segments(drawings, p.num("axis_line_min_seg_pt"))
    tol, turn = p.num("axis_line_tol_pt"), p.num("axis_same_line_tol_deg")
    seen = p.num("axis_line_seen_ratio")
    proven: list[float | None] = []
    through: list[list[AxisLine]] = []
    leaders: list[list[AxisLine | None]] = []
    for cx, cy, d, _ in circles:
        pieces = _on_line(segments, cx, cy, tol)
        proven.append(_line_through(pieces, cx, cy, d, p))
        through.append(_lines_through(pieces, cx, cy, d, p))
        leaders.append(_leader_lines(segments, cx, cy, d, p))
    out: list[Bubble] = []
    for at, (cx, cy, d, label) in enumerate(circles):
        # двойной кружок: выноска отходит от внешней окружности, ось у обеих одна
        same = [
            k
            for k, c in enumerate(circles)
            if c[3] == label
            and math.dist(c[:2], (cx, cy)) <= p.num("axis_circle_dev") * max(c[2], d) / 2
        ]
        lines = [line for k in same for line in through[k]]
        solid = [line for line in lines if line.solid]
        # второй кандидат - любая другая линия у кружка, даже короче, чем нужно оси
        rivals = [q for q in lines if not q.solid and q.drawn >= seen * d]
        line = _only_line([*solid, *(q for k in same for q in leaders[k]), *rivals], tol, turn)
        # прямая вдали от кружка, ведущая под углом к листу, - чужая, а не ось этой марки
        rough = proven[at]
        sure = rough is not None and (
            _off_grid(rough) < p.num("axis_oblique_min_deg")
            or any(_turn(q.angle, rough) <= 2 * turn for q in lines)
        )
        b = Bubble(label, cx, cy, d, sure or bool(solid))
        if line is not None and line.solid:
            x, y = line.nearest(cx, cy)
            out.append(replace(b, angle=line.angle, axis_pt=(x, y), span=line.span))
            continue
        # оси не видно, но направление может быть известно: все подходящие линии идут одинаково
        ways = [q.angle for q in solid] or ([q.angle for q in lines] if sure else [])
        if ways and all(_turn(a, ways[0]) <= turn for a in ways):
            b = replace(b, angle=ways[0])
        out.append(b)
    return out


def _off_grid(angle: float) -> float:
    """Отклонение направления от горизонтали или вертикали листа, градусы 0…45."""
    a = angle % 90
    return min(a, 90 - a)


def _by_angle(bubbles: Sequence[Bubble], tol: float) -> list[list[Bubble]]:
    """Группы кружков по углу линии: соседние по углу отличаются не больше `tol` градусов."""
    out: list[list[Bubble]] = []
    for b in sorted(bubbles, key=lambda b: cast(float, b.angle)):
        if out and cast(float, b.angle) - cast(float, out[-1][-1].angle) <= tol:
            out[-1].append(b)
        else:
            out.append([b])
    return out


def _families(bubbles: Sequence[Bubble], p: Params) -> list[list[Bubble]]:
    """Семьи осей под углом: от `axis_min_in_line` разных марок с близким направлением линии."""
    need = p.count("axis_min_in_line")
    families = _by_angle(bubbles, p.num("axis_oblique_family_tol_deg"))
    return [family for family in families if len({b.label for b in family}) >= need]


def _oblique(
    bubbles: Sequence[Bubble], p: Params, strange: set[int]
) -> tuple[list[dict[str, object]], list[str], int, int]:
    """Оси под углом: семьи кружков по углу линии; записи осей, конфликты, число взятых кружков.

    `strange` - кружки сдвинутого или мелкого вида листа (`_merge`): их оси не подтверждаются.
    """
    if not bubbles:
        return [], [], 0, 0
    need = p.count("axis_min_in_line")
    kept = _families(bubbles, p)
    items: list[dict[str, object]] = []
    conflicts: set[str] = set()
    line_tol = 2 * p.num("axis_line_tol_pt")
    used = directions = 0
    for family in kept:
        tol = p.num("axis_align_tol_ratio") * sum(b.d for b in family) / len(family)
        found: list[dict[str, object]] = []
        for group in _by_angle(family, p.num("axis_parallel_tol_deg")):
            # средний угол параллельных осей; все углы далеко от 0 и 180 (см. `_off_grid`)
            angle = sum(cast(float, b.angle) for b in group) / len(group)
            nx, ny = -math.sin(math.radians(angle)), math.cos(math.radians(angle))
            by_label: dict[str, list[Bubble]] = {}
            for b in group:
                by_label.setdefault(b.label, []).append(b)
            for label, marks in by_label.items():
                # разные места и у линий, и у кружков - марка двух видов листа, как в `_merge`
                spots = [(b.cx, b.cy) for b in marks]
                places = [b.axis_pt or c for b, c in zip(marks, spots, strict=True)]
                if min(_width(q, nx, ny) for q in (places, spots)) > tol:
                    conflicts.add(label)
                    continue
                # положение - по линиям; кружок без своей линии участвует, только если линий нет
                lined = [b.axis_pt for b in marks if b.axis_pt is not None]
                points = lined if lined and _width(lined, nx, ny) <= tol else spots
                offsets = [x * nx + y * ny for x, y in points]
                pos = sum(offsets) / len(offsets)
                x0, y0 = points[0]
                shift = offsets[0] - pos
                found.append(
                    {
                        "label": label,
                        "orient": "oblique",
                        "angle_deg": _r2(angle),
                        "pos_pt": _r2(pos),
                        "point_pt": [_r2(x0 - shift * nx), _r2(y0 - shift * ny)],
                        "bubbles_pt": sorted([[_r2(b.cx), _r2(b.cy)] for b in marks]),
                        "confirmed": bool(lined)
                        and _width(places, nx, ny) <= line_tol
                        and not any(id(b) in strange for b in marks),
                    }
                )
        if len(found) >= need:
            items.extend(sorted(found, key=lambda it: cast(float, it["pos_pt"])))
            used += sum(len(cast(Sequence[object], it["bubbles_pt"])) for it in found)
            directions += 1
    # марка у осей двух направлений: какая из них ось листа, неизвестно
    labels = [str(it["label"]) for it in items]
    twice = {label for label in labels if labels.count(label) > 1}
    items = [it for it in items if it["label"] not in twice]
    return items, sorted(conflicts | twice), used, directions


_CORPS_PREFIX = re.compile(r"^(\d+)/")


def _scheme_bubbles(found: Sequence[Bubble], page: pymupdf.Page, p: Params) -> set[int]:
    """Кружки схемы расположения корпусов в углу листа (`id` кружков).

    Схема - группа кружков одного диаметра, марки которой принадлежат не меньше чем
    `axis_scheme_min_prefixes` разным корпусам («N/X»), а габарит центров не больше доли
    `axis_scheme_max_extent_ratio` меньшей стороны листа. План несёт оси одного-двух корпусов
    и занимает лист. Оси плана, повёрнутые к листу, в ряды и колонки не идут, и без этого отбора
    схема (37 кружков в квадрате 274 на 253 пт) выигрывала у них по числу выстроенных кружков:
    стилобат ЖД4 объекта 346, листы 9, 10, 17, 18, 25, 26, 31.
    """
    need = p.count("axis_scheme_min_prefixes")
    limit = p.num("axis_scheme_max_extent_ratio") * min(page.rect.width, page.rect.height)
    out: set[int] = set()
    for group in _by_diameter(found, p.num("axis_diameter_tol")):
        prefixes = {m.group(1) for b in group if (m := _CORPS_PREFIX.match(b.label))}
        xs = [b.cx for b in group]
        ys = [b.cy for b in group]
        if len(prefixes) >= need and max(max(xs) - min(xs), max(ys) - min(ys)) <= limit:
            out.update(id(b) for b in group)
    return out


def read_axes_page(
    page: pymupdf.Page,
    p: Params,
    zone: tuple[float, float, float, float] | None = None,
) -> dict[str, object]:
    """Блок `axes` по открытой странице (см. `read_axes`)."""
    found = _to_display(page, _find_bubbles(page, p))
    scheme = _scheme_bubbles(found, page, p)
    found = [b for b in found if id(b) not in scheme]
    if not found:
        return _missing("На листе не найдены марки осей (кружки с номером или буквой)")
    min_off = p.num("axis_oblique_min_deg")
    slanted = [b for b in found if b.angle is not None and _off_grid(b.angle) >= min_off]
    bubbles = [b for b in found if not (b.angle is not None and _off_grid(b.angle) >= min_off)]
    main: list[Aligned] = []
    best_d = 0.0
    groups: list[list[Aligned]] = []
    best_score = (0, 0)
    for group in _by_diameter(bubbles, p.num("axis_diameter_tol")):
        aligned = _align(group, p)
        groups.append(aligned)
        # сначала подтверждённые линией, потом все выстроенные; без линий на листе - как прежде
        # меньше `axis_line_min_proven` подтверждённых - случайные совпадения, а не линии осей
        proven = sum(1 for a in aligned if a.bubble.proven)
        score = (proven if proven >= p.count("axis_line_min_proven") else 0, len(aligned))
        if aligned and score > best_score:
            main, best_d, best_score = aligned, sum(b.d for b in group) / len(group), score
    by_lines = best_score[0] > 0
    ratio = p.num("axis_odd_diameter_ratio")
    # Кружок крупнее или мельче осей плана в `ratio` раз - со схемы расположения корпусов в углу
    # листа (13,4 пт при 22,7 пт у осей корпуса), а не с этого плана
    if main:
        slanted = [b for b in slanted if best_d / ratio <= b.d <= best_d * ratio]
    best = [*main, *_other_diameters(main, groups, by_lines, best_d, ratio)] if main else []
    tol = p.num("axis_align_tol_ratio") * best_d
    items, conflicts, strange = _merge(best, tol, p, zone, slanted)
    if items:
        # Присоединяются только к осям основной группы, прошедшим слияние: конфликтные марки линию
        # не задают; уже взятые кружки и марки повторно не берутся
        kept = {(str(it["label"]), str(it["orient"])) for it in items}
        solid = [a for a in main if (a.bubble.label, a.orient) in kept]
        taken = {id(a.bubble) for a in best}
        used = {(a.bubble.label, a.orient) for a in best}
        # при осях, подтверждённых линиями, присоединяются только подтверждённые кружки
        rest = [b for b in bubbles if id(b) not in taken and (b.proven or not by_lines)]
        extra = [
            a for a in _absorb(solid, rest, best_d, p) if (a.bubble.label, a.orient) not in used
        ]
        in_family = {id(b) for family in _families(slanted, p) for b in family}
        extra += _lone([b for b in slanted if id(b) not in in_family], solid, tol)
        if extra:
            best = [*best, *extra]
            items, conflicts, strange = _merge(best, tol, p, zone, slanted)
    o_items, o_conflicts, o_used, n_o = _oblique(slanted, p, strange)
    if not main and not o_items:
        return _missing("Кружки с марками есть, но не выстроены в ряды или колонки: оси не найдены")
    rejected = len(found) - len(best) - o_used
    n_v = sum(1 for it in items if it["orient"] == "vertical")
    n_h = len(items) - n_v
    # направления: вертикаль, горизонталь и семьи осей под углом (по углу)
    directions = int(n_v > 0) + int(n_h > 0) + n_o
    conflicts = sorted({*conflicts, *o_conflicts})
    if o_items:
        if not best_d:
            best_d = sum(b.d for b in slanted) / len(slanted)
        items = [*items, *o_items]
    # одна подтверждённая марка на листе - случайное совпадение: номер позиции на узле у прямой
    if len({it["label"] for it in items if it["confirmed"]}) < p.count("axis_min_in_line"):
        items = [{**it, "confirmed": False} for it in items]
    message: str | None = None
    status = "found"
    if directions < 2:
        status = "partial" if items else "missing"
        if not items:
            message = "Все найденные оси конфликтуют по положению"
        elif o_items:
            message = "Найдены только оси одного направления (под углом к листу)"
        else:
            side = "горизонтальные" if n_v else "вертикальные"
            message = f"Найдены только оси одного направления: не найдены {side}"
    if conflicts:
        tail = f"Марки с конфликтом положения исключены: {', '.join(conflicts)}"
        message = f"{message}. {tail}" if message else tail
    return {
        "status": status,
        "message": message,
        "diameter_pt": _r2(best_d) if items else None,
        "items": items,
        "conflicts": conflicts,
        "rejected": rejected,
    }


def read_axes(
    pdf: Path | None,
    page: int | None,
    p: Params,
    zone: tuple[float, float, float, float] | None = None,
) -> dict[str, object]:
    """Блок `axes`; без PDF — статус `missing` с текстом, нечитаемый PDF — ошибка входа."""
    if pdf is None or page is None:
        return _missing("PDF плана не передан: оси не определены")
    try:
        doc = pymupdf.open(str(pdf))
    except (OSError, RuntimeError, ValueError) as exc:
        raise WallsError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if not 0 <= page < doc.page_count:
            raise WallsError("bad_page", f"в PDF нет страницы с индексом {page}")
        return read_axes_page(doc[page], p, zone)
    finally:
        doc.close()
