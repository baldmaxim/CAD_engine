"""Участки другой толщины: свой замкнутый край и своя подпись, иначе — неясная зона."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import pymupdf
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from cad_monolith.plate_zones import Plate, Zone, find, origin, record, tones
from cad_monolith.sheet_marks import Seg, ThicknessNote

K = 35.28
PLATE = box(0, 0, 600, 400)
type Ring = list[tuple[float, float]]


def _ring(x0: float, y0: float, x1: float, y1: float) -> Ring:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _segs(points: Ring, pen: float = 3.5) -> list[Seg]:
    return [Seg(LineString(q), pen, True, 0.0) for q in pairwise(points)]


def _dashes(points: Ring) -> list[Seg]:
    result = []
    for a, b in pairwise(points):
        line = LineString([a, b])
        at = 0.0
        while at < line.length:
            ends = [line.interpolate(at), line.interpolate(min(at + 10, line.length))]
            result.append(Seg(LineString(ends), 2.0, True, 0.0))
            at += 17
    return result


def _note(
    mm: int, x: float, y: float, top: float = 3.0, to: tuple[float, float] | None = None
) -> ThicknessNote:
    frame = box(x - 18, y - 12, x + 18, y + 12)
    return ThicknessNote(mm, top, frame.buffer(-3), frame, (to or (x, y),), to is not None)


def _fill(level: int, gray: float, *rings: Ring, clip: bool = False) -> dict[str, Any]:
    items = [("l", pymupdf.Point(a), pymupdf.Point(b)) for ring in rings for a, b in pairwise(ring)]
    if clip:
        return {"type": "clip", "level": level, "items": items, "even_odd": False}
    return {
        "type": "f",
        "level": level,
        "items": items,
        "even_odd": False,
        "fill": (gray, gray, gray),
        "fill_opacity": 1.0,
    }


def _found(
    segs: list[Seg],
    notes: list[ThicknessNote],
    fills: list[dict[str, Any]] | None = None,
    plate: Polygon = PLATE,
    walls: Polygon | None = None,
) -> Plate:
    return find(plate, walls or Polygon(), segs, fills or [], notes, K)


def test_thick_line_and_own_label_make_a_zone() -> None:
    found = _found(_segs(_ring(100, 100, 250, 300)), [_note(200, 400, 50), _note(500, 170, 200)])
    assert (found.mm, found.top, found.unresolved) == (200, 3.0, ())
    (zone,) = found.zones
    assert zone.mm == 500 and zone.shape.area == pytest.approx(150 * 200, rel=0.01)
    out = record(zone, found, K)
    assert out["volume_delta_m3"] == pytest.approx(150 * 200 * K * K * 300 / 1e9, rel=0.01)


def test_zone_without_own_label_or_with_open_edge_is_not_accepted() -> None:
    ring = _ring(100, 100, 250, 300)
    assert _found(_segs(ring), [_note(200, 400, 50)]).zones == ()
    opened = _found(_segs(ring)[:-1], [_note(200, 400, 50), _note(500, 170, 200)])
    assert opened.zones == () and opened.mm is None
    assert {z.reason for z in opened.unresolved} == {"no_region"}


def test_two_different_labels_in_one_region_stay_unresolved() -> None:
    notes = [_note(200, 400, 50), _note(500, 170, 160), _note(300, 170, 240)]
    found = _found(_segs(_ring(100, 100, 250, 300)), notes)
    assert found.mm == 200 and found.zones == ()
    assert sorted(z.mm or 0 for z in found.unresolved) == [300, 500]


def test_dashed_edge_closes_the_region_of_a_leader() -> None:
    notes = [_note(200, 400, 50), _note(500, 400, 300, to=(170, 200))]
    found = _found(_dashes(_ring(100, 100, 250, 300)), notes)
    assert [z.mm for z in found.zones] == [500] and found.mm == 200


def test_leader_without_a_region_does_not_spoil_the_plate() -> None:
    found = _found([], [_note(200, 400, 50), _note(500, 400, 300, to=(170, 200))])
    assert found.mm == 200 and found.zones == ()
    (mark,) = found.unresolved
    assert mark.reason == "no_region" and mark.shape.contains(Point(170, 200))


def test_pit_keeps_its_own_level() -> None:
    notes = [_note(900, 400, 50, -10.75), _note(400, 170, 300, -11.55, to=(110, 110))]
    found = _found(_segs(_ring(100, 100, 122, 122)), notes)
    (pit,) = found.zones
    assert (found.mm, pit.mm, pit.top) == (900, 400, -11.55)


def test_clip_limits_the_fill_and_later_paint_covers_it() -> None:
    ring = _ring(100, 100, 250, 300)
    fills = [
        _fill(1, 0, ring, clip=True),
        _fill(2, 0.9, _ring(0, 0, 600, 400)),
        _fill(1, 1.0, _ring(100, 100, 250, 150)),
    ]
    (shape,) = tones(fills, PLATE).values()
    assert shape.area == pytest.approx(150 * 150)


def test_painted_zone_needs_a_drawn_edge() -> None:
    ring, notes = _ring(100, 100, 250, 300), [_note(200, 400, 50), _note(500, 170, 200)]
    fills = [_fill(1, 0.9, ring)]
    assert [z.mm for z in _found(_segs(ring)[:-1], notes, fills).zones] == []
    # Просвет до двух метров — проём: край заливки виден и сам.
    gap = [*_segs(ring)[:-1], *_segs([(100, 300), (100, 145)])]
    assert [z.mm for z in _found(gap, notes, fills).zones] == [500]


def test_painted_zones_do_not_become_the_main_thickness() -> None:
    ring = _ring(20, 20, 420, 380)
    notes = [_note(450, 200, 200, 3.05), _note(200, 520, 200)]
    assert _found(_segs(ring), notes, [_fill(1, 0.86, ring)]).mm == 200
    assert _found(_segs(ring), notes).mm == 450


def test_label_on_a_fill_never_names_the_plate_around_it() -> None:
    # Подписан только залитый участок: о плите лист молчит, участок остаётся своим.
    ring, fill = _ring(20, 20, 250, 380), [_fill(1, 0.75, _ring(20, 20, 250, 380))]
    alone = _found(_segs(ring), [_note(500, 130, 200)], fill)
    row = origin(PLATE, alone)
    assert (alone.mm, row["mm"], row["reason"]) == (None, None, "zone_labels")
    assert (row["labels_mm"], row["zones"], [z.mm for z in alone.zones]) == ([500], [1], [500])
    # Залита меньшая часть: её толщина о плите не говорит и справочно.
    assert "candidate_mm" not in row
    # Край участка не замкнут: подпись всё равно стоит на заливке.
    opened = _found([], [_note(500, 130, 200)], fill)
    assert (opened.zones, origin(PLATE, opened)["reason"]) == ((), "zone_labels")
    # Подписи самой плиты спорят между собой: подпись участка их не заменяет.
    notes = [_note(500, 130, 200), _note(200, 400, 100), _note(300, 400, 300)]
    row = origin(PLATE, _found(_segs(ring), notes, fill))
    assert (row["mm"], row["reason"], row["zones"]) == (None, "labels_conflict", [1])


def test_fill_without_a_drawn_edge_leaves_the_plate_unproven() -> None:
    # Заливка 500 без начерченного края: место другой толщины есть, а границы нет.
    fill = [_fill(1, 0.75, _ring(20, 20, 250, 380))]
    row = origin(PLATE, _found([], [_note(500, 130, 200), _note(200, 400, 200)], fill))
    assert (row["mm"], row["reason"], row["candidate_mm"]) == (None, "labels_conflict", 200)


def test_label_beside_a_fill_names_the_plate() -> None:
    ring, fill = _ring(20, 20, 250, 380), [_fill(1, 0.75, _ring(20, 20, 250, 380))]
    # Подпись только у плиты: заливка без подписи толщины не меняет.
    assert origin(PLATE, _found(_segs(ring), [_note(200, 400, 200)], fill))["mm"] == 200
    # Обе: у каждой своё место, даже если край вокруг подписи плиты не прочитан.
    notes = [_note(500, 130, 200), _note(200, 400, 200)]
    found = _found(_segs(ring), notes, fill)
    assert (found.mm, [z.mm for z in found.zones]) == (200, [500])
    region = found.labelled[:1]
    assert region[0].mm == 500
    alone = Plate(PLATE, notes=tuple(notes), labelled=region, fills=found.fills, walls=found.walls)
    row = origin(PLATE, alone)
    assert (row["mm"], row["source"]) == (200, "label")


def test_wholly_painted_plate_keeps_the_label_on_its_fill() -> None:
    ring = _ring(0, 0, 600, 400)
    found = _found(_segs(ring), [_note(1200, 300, 200)], [_fill(1, 0.75, ring)])
    row = origin(PLATE, found)
    assert (found.mm, row["mm"], row["source"], found.zones) == (1200, 1200, "region", ())
    # Под стенами вдоль края заливки не видно: плита от этого незалитой не становится.
    inner, wall = _ring(0, 0, 600, 340), box(0, 340, 600, 400)
    note = [_note(1200, 300, 200)]
    found = _found(_segs(ring), note, [_fill(1, 0.75, inner)], walls=wall)
    assert origin(PLATE, found)["mm"] == 1200


def _shell(x: float, y: float, u: float, v: float) -> Polygon:
    """Стены по краю прямоугольника, наружу."""
    return Polygon(_ring(x - 10, y - 10, u + 10, v + 10), [_ring(x, y, u, v)])


@pytest.mark.parametrize("wide", [70, 240])
@pytest.mark.parametrize("closed", [True, False])
def test_unlabelled_cell_between_walls_disputes_a_painted_plate(wide: int, closed: bool) -> None:
    # Залито больше половины и подписано 500, белая клетка — 12 % или 40 % плиты — без подписи.
    # Стены вокруг клетки не говорят, есть ли в ней плита и какой она толщины.
    cell = _ring(600 - wide, 0, 600, 400)
    walls = _shell(600 - wide, 0, 600, 400) if closed else None
    fill = [_fill(1, 0.75, _ring(0, 0, 600 - wide, 400))]
    segs = _segs(_ring(0, 0, 600 - wide, 400))
    found = _found(segs, [_note(500, 60, 60)], fill, walls=walls)
    row = origin(PLATE, found)
    assert (found.mm, row["mm"], row["reason"], row["zones"]) == (None, None, "zone_labels", [1])
    # Залита большая часть плиты: её подпись — справка, но не толщина всей плиты.
    assert row["candidate_mm"] == 500
    # Подпись в самой клетке делает участком её: основная толщина — у незалитого.
    notes = [_note(500, 60, 60), _note(200, 600 - wide / 2, 200)]
    found = _found([*segs, *_segs(cell)], notes, fill, walls=walls)
    assert (origin(PLATE, found)["mm"], [z.mm for z in found.zones]) == (200, [500])


def test_walls_around_the_whole_plate_do_not_hide_its_bare_part() -> None:
    # Подвал: плита целиком в наружных стенах, 500 подписано на заливке в ядре.
    core = _ring(200, 100, 400, 300)
    walls = _shell(200, 100, 400, 300).union(_shell(10, 10, 590, 390))
    found = _found(_segs(core), [_note(500, 300, 200)], [_fill(1, 0.75, core)], walls=walls)
    row = origin(PLATE, found)
    assert (row["mm"], row["reason"]) == (None, "zone_labels")


def test_same_thickness_at_two_levels_keeps_the_thickness() -> None:
    found = _found([], [_note(250, 100, 100, 97.4), _note(250, 400, 100, 97.5)])
    assert (found.mm, found.top, found.zones) == (250, None, ())


def test_column_inside_belongs_to_the_zone_and_a_hole_does_not() -> None:
    column, hole = box(150, 220, 170, 240), box(200, 220, 240, 260)
    plate = PLATE.difference(hole)
    segs = _segs(_ring(100, 100, 250, 300)) + _segs(_ring(200, 220, 240, 260))
    notes = [_note(200, 400, 50), _note(500, 170, 160)]
    (zone,) = _found(segs, notes, plate=plate, walls=column).zones
    assert zone.shape.area == pytest.approx(150 * 200 - 40 * 40, rel=0.01)


def test_under_splits_the_area_by_thickness() -> None:
    found = _found(_segs(_ring(100, 100, 250, 300)), [_note(200, 400, 50), _note(500, 170, 200)])
    parts = {p.mm: p.shape.area for p in found.under(box(200, 200, 700, 210))}
    assert parts == pytest.approx({500: 500, 200: 3500, 0: 1000}, rel=0.02)


def test_fill_of_a_zone_without_its_own_label_is_reported() -> None:
    first, second = _ring(100, 100, 250, 300), _ring(400, 100, 500, 200)
    notes = [_note(200, 400, 50), _note(500, 170, 200)]
    fills = [_fill(1, 0.86, first), _fill(1, 0.86, second)]
    found = _found([*_segs(first), *_dashes(second)], notes, fills)
    assert [z.mm for z in found.zones] == [500] and found.mm == 200
    (doubt,) = found.unresolved
    details = record(doubt, found, K)
    assert (doubt.reason, details["mm"], details["volume_delta_m3"]) == ("no_label", None, None)
    assert details["candidate_mm"] == 500
    assert details["volume_candidate_m3"] == pytest.approx(100 * 100 * K * K * 300 / 1e9, rel=0.02)
    # Тот же тон у самой плиты ничего не говорит о толщине.
    plain = [_fill(1, 0.86, _ring(0, 0, 600, 400))]
    assert _found([*_segs(first), *_dashes(second)], notes, plain).unresolved == ()
    # Другой тон — другое обозначение: участком он не считается.
    other = [_fill(1, 0.86, first), _fill(1, 0.92, second)]
    assert _found([*_segs(first), *_dashes(second)], notes, other).unresolved == ()


def test_origin_names_the_label_of_the_main_region() -> None:
    notes = [_note(200, 400, 50), _note(500, 170, 200, 3.5)]
    found = _found(_segs(_ring(100, 100, 250, 300)), notes)
    row = origin(PLATE, found)
    assert (row["mm"], row["top_mm"], row["source"]) == (200, 3000, "region")
    assert row["label_pt"] == [385.0, 41.0, 415.0, 59.0]
    assert (row["labels_mm"], row["zones"], row["unresolved"]) == ([200, 500], [1], [])


def test_different_labels_without_an_edge_leave_the_thickness_undefined() -> None:
    row = origin(PLATE, _found([], [_note(200, 100, 100), _note(300, 400, 100, 2.7)]))
    assert (row["mm"], row["top_mm"], row["reason"]) == (None, None, "labels_conflict")
    assert row["labels_mm"] == [200, 300]
    assert origin(PLATE, _found([], []))["reason"] == "no_label"


def test_each_plate_of_the_view_has_its_own_thickness() -> None:
    left, right = box(0, 0, 200, 400), box(300, 0, 600, 400)
    segs = [*_segs(_ring(0, 0, 200, 400)), *_segs(_ring(300, 0, 600, 400))]
    notes = [_note(250, 100, 100), _note(200, 450, 100, 2.0)]
    found = _found(segs, notes, plate=left.union(right))
    rows = [origin(g, found) for g in (left, right)]
    assert [(r["mm"], r["top_mm"]) for r in rows] == [(250, 3000), (200, 2000)]
    # Плита соседа не подтверждает толщину плиты без своей подписи.
    alone = _found(segs, notes[:1], plate=left.union(right))
    assert origin(right, alone)["reason"] == "no_label"


def test_zone_is_compared_with_its_own_plate_and_not_with_the_first_one() -> None:
    # Участок 200 плиты 250 равен по толщине соседней плите: своей плите он всё равно поправка.
    left, right, pit = box(0, 0, 320, 400), box(340, 0, 600, 400), _ring(380, 100, 480, 200)
    segs = [
        *_segs(_ring(0, 0, 320, 400)),
        *_segs(_ring(340, 0, 600, 400)),
        *_segs(pit),
    ]
    notes = [_note(200, 100, 100), _note(250, 560, 300), _note(200, 430, 150)]
    found = _found(segs, notes, plate=left.union(right))
    assert found.mm == 200
    (zone,) = found.zones
    assert (zone.mm, zone.shape.area) == (200, pytest.approx(100 * 100, rel=0.02))
    rows = [origin(g, found) for g in (left, right)]
    assert [(r["mm"], r["zones"]) for r in rows] == [(200, []), (250, [1])]
    details = record(zone, found, K)
    assert (details["plate_mm"], details["plate_top_mm"]) == (250, 3000)
    assert details["volume_delta_m3"] == pytest.approx(-(100 * 100 * K * K * 50) / 1e9, rel=0.02)
    # Балка и капитель на второй плите отсчитываются от её толщины, а не от толщины первой.
    under = {p.mm: p.shape.area for p in found.under(box(300, 300, 400, 310))}
    assert under == pytest.approx({200: 200, 0: 200, 250: 600})
    # Та же толщина на своей отметке — тоже участок своей плиты.
    level = _found(segs, [notes[0], notes[1], _note(250, 430, 150, 2.5)], plate=left.union(right))
    assert [(z.mm, z.top) for z in level.zones] == [(250, 2.5)]
    assert origin(right, level)["zones"] == [1]


def test_tone_of_another_plate_without_a_label_stays_doubtful() -> None:
    # Тон плиты 400 на плите 600 толщину не определяет, а на своей плите 400 ничего не меняет.
    left, right = box(0, 0, 320, 400), box(340, 0, 600, 400)
    same, alien = _ring(360, 280, 460, 380), _ring(100, 200, 200, 300)
    slab = _ring(340, 0, 600, 260)
    segs = [*_segs(_ring(0, 0, 320, 400)), *_segs(slab)]
    notes = [_note(600, 60, 60), _note(400, 560, 130)]
    fills = [_fill(0, 0.7, slab, same, alien)]
    found = _found(segs, notes, fills, plate=left.union(right))
    # Четверть правой плиты не залита и не подписана: 400 — толщина залитого, а не всей плиты.
    rows = [origin(g, found) for g in (left, right)]
    assert [(r["mm"], r.get("reason")) for r in rows] == [(600, None), (None, "zone_labels")]
    assert [(z.reason, z.hint_mm) for z in found.unresolved] == [("no_label", 400)] * 2
    # Правая плита залита вся.
    fills = [_fill(0, 0.7, slab, _ring(340, 260, 600, 400), alien)]
    found = _found(segs, notes, fills, plate=left.union(right))
    assert [origin(g, found)["mm"] for g in (left, right)] == [600, 400]
    (doubt,) = found.unresolved
    assert (doubt.reason, doubt.hint_mm) == ("no_label", 400)
    assert left.contains(doubt.shape.representative_point())
    # И наоборот: тон участка 600 на плите 400 — тоже вопрос.
    fills = [_fill(0, 0.7, _ring(0, 0, 320, 400), same)]
    notes = [_note(600, 60, 60), _note(400, 560, 130)]
    other = _found(segs, notes, fills, plate=left.union(right))
    (doubt,) = other.unresolved
    assert (doubt.hint_mm, record(doubt, other, K)["plate_mm"]) == (600, 400)


def test_touching_plates_keep_their_own_thickness() -> None:
    # Плиты без зазора сливаются в один контур: сравнивать всё равно нужно со своей.
    left, right = box(0, 0, 350, 400), box(350, 0, 600, 400)
    segs = [*_segs(_ring(0, 0, 350, 400)), *_segs(_ring(350, 0, 600, 400))]
    segs += _segs(_ring(400, 100, 500, 200))
    notes = [_note(200, 100, 100), _note(250, 560, 300), _note(200, 450, 150)]
    found = find(PLATE, Polygon(), segs, [], notes, K, slabs=[left, right])
    assert [z.mm for z in found.zones] == [200]
    assert [origin(g, found)["mm"] for g in (left, right)] == [200, 250]


def test_single_label_counts_when_only_other_regions_are_closed() -> None:
    # Подпись 500 — в своей замкнутой области, у подписи 200 край не найден: спора толщин нет.
    notes = (_note(500, 115, 115), _note(200, 400, 100))
    region = _found(_segs(_ring(100, 100, 130, 130)), list(notes[:1])).labelled[:1]
    row = origin(PLATE, Plate(PLATE, notes=notes, labelled=region))
    assert (row["mm"], row["source"], row["labels"]) == (200, "label", 1)
    assert origin(PLATE, Plate(PLATE, notes=notes))["reason"] == "labels_conflict"


def test_zone_belongs_only_to_the_plate_it_lies_in() -> None:
    # Островок стоит в вырезе большой плиты: участок островка чужой плите не добавляется.
    island = box(250, 150, 350, 250)
    around = Polygon(PLATE.exterior.coords, [island.buffer(10, join_style="mitre").exterior.coords])
    zone = Zone(island, 200, 2.0, None, 1.0)
    found = Plate(around.union(island), 250, 3.0, (zone,), labelled=(zone,))
    assert (origin(around, found)["zones"], origin(island, found)["zones"]) == ([], [1])


# Две плиты без зазора: шов на x = 300.
LEFT, RIGHT = box(0, 0, 300, 400), box(300, 0, 900, 400)


def _seam(
    zones: list[Ring], notes: list[ThicknessNote]
) -> tuple[Plate, dict[str, Any], dict[str, Any]]:
    segs = [s for ring in zones for s in _segs(ring)]
    fills = [_fill(1, 0.9, ring) for ring in zones]
    found = find(LEFT.union(RIGHT), Polygon(), segs, fills, notes, K, slabs=[LEFT, RIGHT])
    return found, origin(LEFT, found), origin(RIGHT, found)


def test_zone_over_the_seam_belongs_to_each_plate_by_its_own_part() -> None:
    # Участок 500 подписан на левой плите, сама она не подписана; правая — 200.
    notes = [_note(500, 200, 200), _note(200, 700, 200)]
    found, left, right = _seam([_ring(120, 0, 420, 400)], notes)
    assert (left["mm"], left["reason"], left["zones"]) == (None, "zone_labels", [1])
    assert (right["mm"], right["zones"]) == (200, [2])
    assert [z.shape.area for z in found.zones] == pytest.approx([180 * 400, 120 * 400], rel=0.01)
    assert all(z.mm == 500 and z.top == 3.0 for z in found.zones)
    assert found.zones[0].shape.intersection(RIGHT).area == pytest.approx(0)


def test_parts_over_the_seam_do_not_renumber_the_other_zones() -> None:
    notes = [_note(500, 260, 75), _note(200, 850, 200), _note(700, 700, 200)]
    whole = _ring(600, 100, 800, 300)
    alone = _seam([whole], [notes[1], notes[2]])[0].zones
    found, left, right = _seam([_ring(220, 0, 420, 150), whole], notes)
    assert [z.mm for z in found.zones] == [500, 700, 500]
    assert (left["zones"], right["zones"]) == ([1], [2, 3])
    assert found.zones[1] == alone[0] and found.zones[1].shape.wkb == alone[0].shape.wkb


def test_shard_behind_the_seam_does_not_cut_the_zone() -> None:
    # За швом 0,1 пункта — меньше наименьшего куска участка: контур остаётся как начерчен.
    zone = _ring(120, 100, 300.1, 300)
    found, _, right = _seam([zone], [_note(500, 200, 200), _note(200, 700, 200)])
    (own,) = found.zones
    assert own.shape.bounds == pytest.approx((120, 100, 300.1, 300), abs=0.05)
    assert right["zones"] == []


@pytest.mark.parametrize(
    ("left", "right", "label", "tops"),
    [
        # Верх плит подписан одинаково: уступ участка общий.
        (3.0, 3.0, 3.3, (3.3, 3.3)),
        # Участок вровень с правой плитой, ровный он или идёт по плите.
        (2.7, 3.0, 3.0, (3.0, 3.0)),
        # Ровный участок или идёт по плите — на листе не названо.
        (3.0, 2.7, 3.0, (3.0, None)),
        (3.0, 2.7, 3.3, (3.3, None)),
    ],
)
def test_level_of_a_part_without_the_label_is_taken_only_when_proved(
    left: float, right: float, label: float, tops: tuple[float | None, ...]
) -> None:
    notes = [_note(200, 50, 200, left), _note(300, 700, 200, right), _note(500, 200, 200, label)]
    found, one, two = _seam([_ring(120, 0, 420, 400)], notes)
    assert (one["mm"], one["zones"], two["mm"], two["zones"]) == (200, [1], 300, [2])
    assert [(z.mm, z.top) for z in found.zones] == [(500, top) for top in tops]


def test_part_on_an_unnamed_plate_without_the_label_has_no_level() -> None:
    # Подпись участка стоит на правой плите; о левой лист не говорит ничего.
    found, left, right = _seam(
        [_ring(120, 0, 420, 400)], [_note(500, 360, 200), _note(200, 700, 200)]
    )
    assert (left["mm"], left["zones"], right["zones"]) == (None, [1], [2])
    assert [(z.mm, z.top) for z in found.zones] == [(500, None), (500, 3.0)]


def test_region_of_the_plate_itself_behind_the_seam_is_not_a_new_zone() -> None:
    # Область с толщиной и отметкой левой плиты заходит на правую, о которой лист молчит.
    segs = _segs(_ring(120, 0, 340, 400))
    found = find(
        LEFT.union(RIGHT), Polygon(), segs, [], [_note(200, 200, 200)], K, slabs=[LEFT, RIGHT]
    )
    assert (found.mm, found.zones) == (200, ())
    assert origin(RIGHT, found)["reason"] == "no_label"


def test_region_of_one_plate_on_the_other_keeps_its_number() -> None:
    # Область левой плиты (200) заходит на правую (300): участок — только этот её кусок.
    notes = [_note(200, 200, 75), _note(300, 870, 350), _note(700, 700, 200)]
    segs = _segs(_ring(120, 0, 420, 150)) + _segs(_ring(600, 50, 850, 300))
    segs += _segs([(300, 150), (300, 400)])
    found = find(LEFT.union(RIGHT), Polygon(), segs, [], notes, K, slabs=[LEFT, RIGHT])
    left, right = origin(LEFT, found), origin(RIGHT, found)
    assert (left["mm"], right["mm"]) == (200, 300)
    assert [z.mm for z in found.zones] == [200, 700]
    assert (left["zones"], right["zones"]) == ([], [1, 2])
