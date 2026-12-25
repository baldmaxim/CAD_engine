"""cad_walls v1.35: плоскости скатов и объём подъёма — ответы посчитаны руками."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from cad_walls.params import load_params
from cad_walls.roof_contacts import contacts
from cad_walls.roof_planes import Rise, SlopeHint, solve_rise

P = load_params(None)
A = 12000.0
C = A / 2
M3 = 1e9
Pt = tuple[float, float]
ALONG_X, ALONG_Y = (1.0, 0.0), (0.0, 1.0)
CORNERS: list[Pt] = [(0, 0), (A, 0), (A, A), (0, A)]
SQUARE = box(0, 0, A, A)


def envelope(size: float = A, dx: float = 0.0) -> list[Polygon]:
    """Скаты квадратного конверта: нижний, правый, верхний, левый; воронка в центре."""
    ring = [(dx, 0.0), (dx + size, 0.0), (dx + size, size), (dx, size)]
    middle = (dx + size / 2, size / 2)
    return [Polygon([ring[i], ring[(i + 1) % 4], middle]) for i in range(4)]


def hint(x: float, y: float, permille: int, axis: Pt = ALONG_X) -> SlopeHint:
    return SlopeHint(Point(x, y), permille, axis)


def four(permille: Sequence[int]) -> list[SlopeHint]:
    """Подписи скатов квадрата: нижний, правый, верхний, левый."""
    return [
        hint(C, 2000, permille[0], ALONG_Y),
        hint(A - 2000, C, permille[1], ALONG_X),
        hint(C, A - 2000, permille[2], ALONG_Y),
        hint(2000, C, permille[3], ALONG_X),
    ]


def check(rise: Rise, volume_m3: float, top_mm: float) -> None:
    assert rise.volume_mm3 is not None and rise.mean_mm is not None and rise.max_mm is not None
    assert rise.volume_mm3 / M3 == pytest.approx(volume_m3, rel=2e-3)
    assert rise.max_mm == pytest.approx(top_mm, abs=1)


# h = i·max(|x|, |y|): объём под поверхностью — куб минус пирамида, V = i·a³/3 (i·a³/6 — пирамида).
SQUARE_M3 = 0.02 * A**3 / 3 / M3
EDGE_MM = 0.02 * C
# Подъём только по подписям: число есть, но допущения в нём остаются.
ASSUMED = ("partial", "assumed_levels", "labels")


def test_square_envelope_by_labels() -> None:
    rise = solve_rise(SQUARE, envelope(), four([20] * 4), [], P)
    check(rise, SQUARE_M3, EDGE_MM)
    # высот на листе нет: горизонтальный край и сток внутрь участка приняты
    assert (rise.status, rise.reason, rise.basis) == ASSUMED
    assert (rise.residual_mm, rise.drains, rise.label_conflicts) == (0, 1, 0)
    assert rise.mean_mm == pytest.approx(EDGE_MM * 2 / 3, abs=0.2)


def test_one_label_is_enough_when_valleys_come_to_corners() -> None:
    rise = solve_rise(SQUARE, envelope(), [hint(2000, C, 20)], [], P)
    check(rise, SQUARE_M3, EDGE_MM)
    assert ((rise.status, rise.reason, rise.basis), rise.drains) == (ASSUMED, 1)


def test_horizontal_text_on_vertical_flow() -> None:
    # текст вдоль X, а сток нижнего ската — вдоль Y: ось даёт наружная сторона
    rise = solve_rise(SQUARE, envelope(), [hint(C, 2000, 20, ALONG_X)], [], P)
    check(rise, SQUARE_M3, EDGE_MM)
    assert (rise.status, rise.reason, rise.basis) == ASSUMED


@pytest.mark.parametrize("labels", [[], [20], [10]])
def test_marks_rule_over_labels(labels: list[int]) -> None:
    # воронка 0, край +200 мм; подпись 10 ‰ дала бы край 60 мм, 20 ‰ — 120 мм
    marks = [(Point(C, C), 99000), (Point(0, 0), 99200)]
    rise = solve_rise(SQUARE, envelope(), [hint(2000, C, v) for v in labels], marks, P)
    check(rise, 200 * 2 / 3 * A * A / M3, 200)
    assert (rise.status, rise.basis, rise.residual_mm) == ("ok", "marks", 0)
    assert rise.label_conflicts == len(labels)


def test_rectangle_with_two_drains() -> None:
    # 20×8 м, воронки (4,4) и (16,4): h = i·max(|y'|, |x'| - 6000)
    long, short = 20000.0, 8000.0
    one, two = (4000.0, 4000.0), (16000.0, 4000.0)
    facets = [
        Polygon([(0, 0), (long, 0), two, one]),
        Polygon([(long, 0), (long, short), two]),
        Polygon([(long, short), (0, short), one, two]),
        Polygon([(0, short), (0, 0), one]),
    ]
    slopes = [hint(10000, 1000, 15, ALONG_Y), hint(1000, 4000, 15)]
    rise = solve_rise(box(0, 0, long, short), facets, slopes, [], P)
    # два торца вместе — конверт 8×8 м, между ними жёлоб 12 м: треугольное сечение 8 м × 60 мм
    volume = 0.015 * short**3 / 3 + 12000 * short * 60 / 2
    check(rise, volume / M3, 60)
    assert ((rise.status, rise.reason, rise.basis), rise.drains) == (ASSUMED, 2)


def test_two_bowls_share_watershed() -> None:
    facets = envelope() + envelope(dx=A)
    area = box(0, 0, 2 * A, A)
    rise = solve_rise(area, facets, [hint(2000, C, 20), hint(2 * A - 2000, C, 20)], [], P)
    check(rise, 2 * SQUARE_M3, EDGE_MM)
    assert ((rise.status, rise.reason, rise.basis), rise.drains) == (ASSUMED, 2)


def test_higher_drain_means_thicker_layer() -> None:
    # правая воронка на 60 мм выше, край общий: h отсчитывается от низшей точки участка
    facets = envelope() + envelope(dx=A)
    area = box(0, 0, 2 * A, A)
    marks = [(Point(C, C), 1000), (Point(A + C, C), 1060), (Point(0, 0), 1120)]
    rise = solve_rise(area, facets, [], marks, P)
    left = 120 * 2 / 3 * A * A
    right = (60 + 60 * 2 / 3) * A * A
    check(rise, (left + right) / M3, 120)
    assert (rise.status, rise.drains, rise.basis) == ("ok", 2, "marks")


def test_contradicting_label_is_partial() -> None:
    rise = solve_rise(SQUARE, envelope(), four([20, 20, 40, 20]), [], P)
    assert (rise.status, rise.reason) == ("partial", "residual,assumed_levels")
    assert rise.basis == "labels"
    assert rise.residual_mm is not None and rise.residual_mm > 30


def test_no_data_is_missing_not_zero() -> None:
    rise = solve_rise(SQUARE, envelope(), [], [], P)
    assert (rise.status, rise.reason) == ("missing", "no_slopes")
    assert (rise.volume_mm3, rise.mean_mm, rise.max_mm, rise.residual_mm) == (None,) * 4
    assert solve_rise(SQUARE, [], [], [], P).reason == "no_facets"


def test_undetermined_facet_gives_no_number() -> None:
    # второй скат держится одной стороной и не имеет ни подписи, ни наружной стороны без наклона
    facets = [box(0, 0, 6000, 6000), Polygon([(6000, 0), (9000, 3000), (6000, 6000)])]
    area = shapely.union_all(facets)
    assert isinstance(area, Polygon)
    marks = [(Point(0, 0), 0), (Point(6000, 0), 100), (Point(0, 6000), 0)]
    rise = solve_rise(area, facets, [], marks, P)
    assert (rise.status, rise.volume_mm3) == ("partial", rise.volume_mm3)


def test_walkway_and_hatch_do_not_change_height() -> None:
    # дорожка 1 м вокруг воронки разрезала каждый скат на два куска одной заливки; люк 1×1 м
    band = box(3000, 3000, 9000, 9000).difference(box(4000, 4000, 8000, 8000))
    hatch = box(5500, 500, 6500, 1500)
    facets: list[Polygon] = []
    planes: list[int] = []
    for n, facet in enumerate(envelope()):
        for part in shapely.get_parts(facet.difference(band).difference(hatch)):
            facets.append(part)
            planes.append(n)
    facets.append(band)
    planes.append(4)
    area = SQUARE.difference(hatch)
    rise = solve_rise(area, facets, [hint(2000, C, 20)], [], P, planes=planes)
    # подъём в середине люка 20 ‰ × 5 м
    check(rise, SQUARE_M3 - 100 * 1e6 / M3, EDGE_MM)
    assert ((rise.status, rise.reason, rise.basis), rise.drains) == (ASSUMED, 1)


def test_seam_between_facets() -> None:
    facets = [f.buffer(-20, join_style="mitre") for f in envelope()]
    rise = solve_rise(SQUARE, facets, [hint(2000, C, 20)], [], P)
    assert rise.volume_mm3 is not None
    assert rise.volume_mm3 / M3 == pytest.approx(SQUARE_M3, rel=0.02)
    assert ((rise.status, rise.reason, rise.basis), rise.drains) == (ASSUMED, 1)


def test_rotated_roof_gives_same_answer() -> None:
    turn = math.radians(25)

    def move(x: float, y: float) -> Pt:
        c, s = math.cos(turn), math.sin(turn)
        return x * c - y * s + 1e5, x * s + y * c - 2e5

    facets = [Polygon([move(x, y) for x, y in f.exterior.coords]) for f in envelope()]
    area = Polygon([move(x, y) for x, y in CORNERS])
    at = Point(move(2000, C))
    rise = solve_rise(area, facets, [SlopeHint(at, 20, (1.0, 0.0))], [], P)
    check(rise, SQUARE_M3, EDGE_MM)


def test_drain_at_the_wall() -> None:
    # воронка (5,6) на стене 5×12 м: сторона, на которой она стоит, от неё поднимается
    drain = (5000.0, 6000.0)
    facets = [
        Polygon([(0, 0), drain, (0, A)]),
        Polygon([(0, 0), (5000, 0), drain]),
        Polygon([(0, A), drain, (5000, A)]),
    ]
    marks = [(Point(drain), 99000), (Point(0, 0), 99120)]
    slopes = [hint(1000, C, 10), hint(3500, 1000, 10, ALONG_Y)]
    rise = solve_rise(box(0, 0, 5000, A), facets, slopes, marks, P)
    check(rise, 120 * 2 / 3 * 5000 * A / M3, 120)
    assert (rise.status, rise.reason, rise.basis) == ("partial", "assumed_levels", "marks")
    assert rise.label_conflicts == 2


def test_blunt_valley_of_line_facets_is_not_a_walkway() -> None:
    # узкая кровля 24×3 м: угол ската у воронки 166°, почти прямая сторона. По заливкам такой скат
    # похож на дорожку поверх соседних, у скатов по линиям дорожек нет (`overlaid=False`)
    long, short = 24000.0, 3000.0
    ring = [(0.0, 0.0), (long, 0.0), (long, short), (0.0, short)]
    drain = (long / 2, short / 2)
    facets = [Polygon([ring[i], ring[(i + 1) % 4], drain]) for i in range(4)]
    marks = [(Point(drain), 99000), (Point(0, 0), 99100)]
    rise = solve_rise(box(0, 0, long, short), facets, [], marks, P, overlaid=False)
    check(rise, 100 * 2 / 3 * long * short / M3, 100)
    assert (rise.status, rise.basis, rise.drains) == ("ok", "marks", 1)


def test_label_agreeing_with_marks_goes_before_level_side() -> None:
    # воронка на стене, подписи отметкам не противоречат (24 и 20 ‰): высоту дальнего угла даёт
    # подпись, а не горизонтальная сторона; куда по ней сток — допущение
    drain = (5000.0, 6000.0)
    facets = [
        Polygon([(0, 0), drain, (0, A)]),
        Polygon([(0, 0), (5000, 0), drain]),
        Polygon([(0, A), drain, (5000, A)]),
    ]
    marks = [(Point(drain), 99000), (Point(0, 0), 99120)]
    slopes = [hint(3500, 1000, 20, ALONG_Y), hint(3500, A - 1000, 20, ALONG_Y)]
    rise = solve_rise(box(0, 0, 5000, A), facets, slopes, marks, P)
    check(rise, 120 * 2 / 3 * 5000 * A / M3, 120)
    assert (rise.status, rise.reason, rise.basis) == ("partial", "assumed_levels", "mixed")
    assert (rise.residual_mm, rise.label_conflicts) == (0, 0)


@pytest.mark.parametrize(("bend", "points"), [(0, 2), (50, 2), (900, 3)])
def test_small_bend_of_common_line_is_straight(bend: float, points: int) -> None:
    line = [(0.0, 0.0), (bend, 5000.0), (0.0, 10000.0)]
    left = Polygon([*line, (-5000, 10000), (-5000, 0)])
    right = Polygon([*line, (9000, 10000), (9000, 0)])
    (found,) = contacts([left, right], 1.0, 100.0)
    assert len(found.points()) == points
