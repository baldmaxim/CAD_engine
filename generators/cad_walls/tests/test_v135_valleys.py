"""cad_walls v1.35: скаты участка кровли по линиям ендов и водоразделов (`roof_valleys`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations, pairwise

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import LineString, Polygon, box

from cad_walls.levels import Frame
from cad_walls.params import Params, load_params
from cad_walls.roof_valleys import split_area

# Кадр синтетики: М1:200, начало координат смещено.
FRAME = Frame(100.0, 900.0, 200 * 25.4 / 72)
Pt = tuple[float, float]
Seg = tuple[Pt, Pt]

ROOF = box(0, 0, 20000, 12000)
CORNERS: list[Pt] = [(0, 0), (20000, 0), (20000, 12000), (0, 12000)]


@pytest.fixture(scope="module")
def params() -> Params:
    return load_params(None)


def _split(
    area: Polygon, lines: Sequence[Seg], params: Params, turn: float = 0.0, frame: Frame = FRAME
) -> list[Polygon]:
    """Деление участка: линии (мм вида) переводятся в пт листа с округлением чтения PDF."""
    if turn:
        area = affinity.rotate(area, turn, origin=(0, 0))
        turned = [affinity.rotate(LineString(s), turn, origin=(0, 0)).coords for s in lines]
        lines = [((a[0], a[1]), (b[0], b[1])) for a, b in turned]
    rows = [
        [v for x, y in seg for v in (x / frame.k + frame.ox, frame.oy - y / frame.k)]
        for seg in lines
    ]
    strokes = np.round(np.array(rows, dtype=np.float64).reshape(-1, 4), 1)
    return split_area(area, strokes, frame, params)


def _check(area: Polygon, facets: Sequence[Polygon]) -> None:
    """Скаты покрывают участок без наложений, у каждого есть общая сторона с соседом."""
    assert sum(f.area for f in facets) == pytest.approx(area.area, rel=0.005)
    assert all(f.is_valid for f in facets)
    assert all(a.intersection(b).area < 1.0 for a, b in combinations(facets, 2))
    for f in facets:
        assert max(f.intersection(g).length for g in facets if g is not f) > 1000


def _m2(facets: Sequence[Polygon]) -> list[int]:
    return sorted(round(f.area / 1e6) for f in facets)


def _circle(x: float, y: float, r: float = 80.0) -> list[Seg]:
    pts = [(x + r * math.cos(math.pi * i / 4), y + r * math.sin(math.pi * i / 4)) for i in range(9)]
    return list(pairwise(pts))


def _outline(poly: Polygon) -> list[Seg]:
    return [((a[0], a[1]), (b[0], b[1])) for a, b in pairwise(poly.exterior.coords)]


def _hip(at: Pt, corners: Sequence[Pt] = CORNERS) -> list[Seg]:
    """Воронка с кружком и ендовы к углам."""
    return [*_circle(*at), *((at, c) for c in corners)]


def _pair() -> list[Seg]:
    """Пара воронок, соединённых линией, с двумя ендовами у каждой."""
    a, b = (8000.0, 6000.0), (12000.0, 6000.0)
    left, right = [CORNERS[0], CORNERS[3]], [CORNERS[1], CORNERS[2]]
    return [*_outline(ROOF), *_hip(a, left), *_hip(b, right), (a, b)]


ONE = [*_outline(ROOF), *_hip((9000, 6000))]


def test_envelope_with_one_drain(params: Params) -> None:
    out = _split(ROOF, ONE, params)
    _check(ROOF, out)
    assert _m2(out) == [54, 60, 60, 66]


def test_pair_of_drains_with_valleys(params: Params) -> None:
    out = _split(ROOF, _pair(), params)
    _check(ROOF, out)
    assert _m2(out) == [48, 48, 72, 72]


def test_two_drains_with_watershed(params: Params) -> None:
    top, low = (10000.0, 12000.0), (10000.0, 0.0)
    lines = [
        *_outline(ROOF),
        *_hip((5000, 6000), [CORNERS[0], low, top, CORNERS[3]]),
        *_hip((15000, 6000), [CORNERS[1], CORNERS[2], top, low]),
    ]
    out = _split(ROOF, [*lines, (low, top)], params)
    _check(ROOF, out)
    assert _m2(out) == [30] * 8
    # водораздел не начерчен: средний скат выходил бы к двум воронкам
    assert _split(ROOF, lines, params) == []


def test_watershed_apart_from_valley_ends(params: Params) -> None:
    lines = [
        *_outline(ROOF),
        *_hip((5000, 6000), [CORNERS[0], (9000, 0), (9000, 12000), CORNERS[3]]),
        *_hip((15000, 6000), [CORNERS[1], CORNERS[2], (11000, 12000), (11000, 0)]),
    ]
    first, second = ((10000.0, 0.0), (10000.0, 12000.0)), ((10500.0, 0.0), (10500.0, 12000.0))
    out = _split(ROOF, [*lines, first], params)
    _check(ROOF, out)
    assert len(out) == 8
    # две линии подходят одинаково — выбора нет
    assert _split(ROOF, [*lines, first, second], params) == []


def _part(a: Pt, b: Pt, start: float, end: float) -> Seg:
    """Кусок отрезка между долями длины."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (a[0] + dx * start, a[1] + dy * start), (a[0] + dx * end, a[1] + dy * end)


def test_broken_lines_reach_contour(params: Params) -> None:
    at = (9000.0, 6000.0)
    lines = [*_outline(ROOF), *_circle(*at)]
    for corner in CORNERS:
        # разрыв около 1 м и недоход до угла около 200 мм
        lines += [_part(at, corner, 0, 0.4), _part(at, corner, 0.5, 0.98)]
    out = _split(ROOF, lines, params)
    _check(ROOF, out)
    assert _m2(out) == [54, 60, 60, 66]


def test_lines_crossing_contour_are_cut(params: Params) -> None:
    at = (9000.0, 6000.0)
    over = [_part(at, corner, 0, 1.03) for corner in CORNERS]
    out = _split(ROOF, [*_outline(ROOF), *_circle(*at), *over], params)
    _check(ROOF, out)
    assert _m2(out) == [54, 60, 60, 66]


@pytest.mark.parametrize("turn", [27.0, 63.5, 90.0, 180.0])
def test_rotated_area(params: Params, turn: float) -> None:
    out = _split(ROOF, _pair(), params, turn)
    _check(affinity.rotate(ROOF, turn, origin=(0, 0)), out)
    assert _m2(out) == [48, 48, 72, 72]


def test_scale_of_sheet_does_not_matter(params: Params) -> None:
    # тот же рисунок на листе М1:100: кружок и допуски узла вдвое меньше в мм вида
    frame = Frame(0.0, 0.0, 100 * 25.4 / 72)
    assert _m2(_split(ROOF, _pair(), params, frame=frame)) == [48, 48, 72, 72]


def test_hatch_on_valley(params: Params) -> None:
    # люк 2,4×2,4 м на ендове: линия прервана, внутри — косой рисунок крышки
    hatch = box(3000, 2000, 5400, 4400)
    area = Polygon(ROOF.exterior.coords, [hatch.exterior.coords])
    at = (9000.0, 6000.0)
    lines = [
        *_outline(ROOF),
        *_outline(hatch),
        *_hip(at, CORNERS[1:]),
        ((0.0, 0.0), (3000.0, 2000.0)),
        (at, (5400.0, 3600.0)),
        ((3100.0, 2100.0), (5300.0, 3100.0)),
        ((3100.0, 4300.0), (5300.0, 3100.0)),
    ]
    out = _split(area, lines, params)
    _check(area, out)
    assert len(out) == 4


def test_foreign_lines_are_ignored(params: Params) -> None:
    at = (9000.0, 6000.0)
    unit = box(12500, 5000, 14500, 6500)
    lines = [
        *ONE,
        *_outline(unit),
        # диагонали оборудования
        ((12500.0, 5000.0), (14500.0, 6500.0)),
        ((12500.0, 6500.0), (14500.0, 5000.0)),
        # выноска воронки с полкой и выноска отметки вдоль стороны до стены
        (at, (9600.0, 4300.0)),
        ((9600.0, 4300.0), (10800.0, 4300.0)),
        (at, (-900.0, 6000.0)),
        # ось и размерная линия через весь участок
        ((6000.0, -4000.0), (6000.0, 16000.0)),
        ((-3000.0, 9500.0), (24000.0, 9500.0)),
        # штриховка
        *(((2000.0 + 150 * i, 7000.0), (2600.0 + 150 * i, 7600.0)) for i in range(8)),
    ]
    out = _split(ROOF, lines, params)
    _check(ROOF, out)
    assert _m2(out) == [54, 60, 60, 66]


def test_drain_at_wall(params: Params) -> None:
    lines = [*_outline(ROOF), *_hip((20000, 6000), [CORNERS[0], CORNERS[3]])]
    out = _split(ROOF, lines, params)
    _check(ROOF, out)
    assert _m2(out) == [60, 60, 120]
    # без кружка схождение двух линий на контуре воронкой не считается
    bare = [s for s in lines if LineString(s).length > 200]
    assert _split(ROOF, bare, params) == []


def test_contour_slit(params: Params) -> None:
    # прорезь от древка стрелки
    area = ROOF.difference(box(15000, 0, 15200, 2000))
    assert isinstance(area, Polygon)
    out = _split(area, ONE, params)
    _check(area, out)
    assert len(out) == 4


def test_facet_torn_from_drain(params: Params) -> None:
    # прорезь пересекла ендову: дальний кусок ската не касается воронки
    area = ROOF.difference(box(15000, 0, 15200, 3500))
    assert isinstance(area, Polygon)
    assert _split(area, ONE, params) == []


def test_no_valleys(params: Params) -> None:
    axis = ((0.0, 6000.0), (20000.0, 6000.0))
    arrow = ((3000.0, 3000.0), (4500.0, 4000.0))
    assert _split(ROOF, [*_outline(ROOF), axis, arrow, *_circle(9000, 6000)], params) == []
    assert _split(ROOF, [], params) == []


def test_valley_ending_in_the_middle(params: Params) -> None:
    at = (9000.0, 6000.0)
    lines = [*_outline(ROOF), *_hip(at, CORNERS[:3]), _part(at, CORNERS[3], 0, 0.6)]
    assert _split(ROOF, lines, params) == []


def test_missing_valley_leaves_reflex_angle(params: Params) -> None:
    pair = _pair()
    gone = ((8000.0, 6000.0), CORNERS[0])
    assert gone in pair
    assert _split(ROOF, [s for s in pair if s != gone], params) == []


def test_unused_line_between_contours(params: Params) -> None:
    # косая линия от контура до контура отрезает полосу, не касающуюся воронки
    assert _split(ROOF, [*ONE, ((20000.0, 7000.0), (17000.0, 12000.0))], params) == []


def test_order_of_strokes_does_not_matter(params: Params) -> None:
    forward = _split(ROOF, _pair(), params)
    backward = _split(ROOF, [(b, a) for a, b in reversed(_pair())], params)
    assert [f.wkb for f in forward] == [f.wkb for f in backward]
