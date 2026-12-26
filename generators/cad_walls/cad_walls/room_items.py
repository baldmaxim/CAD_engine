"""Помещение и кухонная зона строкой блока `rooms` (v1.38): контур, проёмы, сверка с экспликацией.

Площадь экспликации и число подписи дают только причину для `check`: контур от них не меняется.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import shapely
from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from cad_walls.constructions import Construction
from cad_walls.params import Params
from cad_walls.room_contacts import Contact
from cad_walls.room_doors import KIND_DOOR, KIND_WINDOW, TOUCH_MM
from cad_walls.room_marks import Label, RoomRow, ZoneNote
from cad_walls.room_open import open_edges

STATUS_OK = "ok"
ITEM_CHECK = "check"
KIND_ROOM = "room"
KIND_ZONE = "kitchen_zone"
ZONE_NAME = "Кухонная зона"
R_AREA = "area_mismatch"
R_CUT = "wall_cut"
R_UNVERIFIED = "area_unverified"
R_CLOSED = "no_opening"
R_TWO = "two_marks"
R_GAP = "gap_unknown"
R_ASSUMED = "open_edge_assumed"


def _r(x: float) -> float:
    return round(float(x), 1) + 0.0


def _pt(p: Sequence[float]) -> list[float]:
    return [_r(p[0]), _r(p[1])]


def walls_near(
    face: Polygon, walls: Sequence[Construction], tree: STRtree, params: Params
) -> list[str]:
    least = params.num("room_wall_contact_mm")
    ids = [
        walls[int(i)].id
        for i in tree.query(face, predicate="dwithin", distance=TOUCH_MM)
        if face.boundary.intersection(walls[int(i)].polygon.buffer(TOUCH_MM)).length >= least
    ]
    return sorted(set(ids))


def _mismatch(area_mm2: float, row: RoomRow, params: Params) -> bool:
    limit = max(params.num("room_area_check_m2"), params.num("room_area_check_share") * row.area_m2)
    return abs(area_mm2 / 1e6 - row.area_m2) > limit


def _wall_cut(face: Polygon, row: RoomRow, params: Params) -> bool:
    """Помещение меньше экспликации примерно на площадь одного выреза у стены (короба стояка).

    Пол под коробом в контур не входит верно; сошлась ли экспликация без него, решает человек.
    """
    loss = row.area_m2 - face.area / 1e6
    least = max(params.num("room_cut_loss_m2"), params.num("room_cut_loss_share") * row.area_m2)
    if loss <= least:
        return False
    half = params.num("room_cut_max_mm") / 2
    # вырез посреди стены затягивается смыканием, угловой виден в описанном прямоугольнике
    closed = face.buffer(half, join_style="mitre").buffer(-half, join_style="mitre")
    near = params.num("room_cut_match_share") * loss
    return any(
        abs(piece.area / 1e6 - loss) <= near
        for whole in (closed, face.minimum_rotated_rectangle)
        for piece in shapely.get_parts(whole.difference(face))
    )


def _ring(coords: Sequence[Sequence[float]]) -> list[list[float]]:
    return [_pt(c) for c in list(coords)[:-1]]


def room_item(
    label: Label,
    face: Polygon,
    contacts: Sequence[Contact],
    borders: Sequence[LineString],
    wall_ids: list[str],
    params: Params,
) -> dict[str, object]:
    gates = [c for c in contacts if c.closer.kind != KIND_WINDOW]
    edges = open_edges(face, borders, params, [part for c in gates for part in c.parts])
    reasons = list(label.reasons)
    if label.row is None or label.row.area_m2 <= 0:
        reasons.append(R_UNVERIFIED)
    elif _mismatch(face.area, label.row, params):
        reasons.append(R_AREA)
    elif _wall_cut(face, label.row, params):
        reasons.append(R_CUT)
    if any(c.closer.kind != KIND_DOOR for c in contacts):
        reasons.append(R_GAP)
    if not gates and not edges:
        reasons.append(R_CLOSED)
    shape = orient(face, 1.0)
    return {
        "id": "",
        "mark": label.mark,
        "name": label.row.name if label.row else "",
        "section_title": label.row.section_title if label.row else "",
        "expl_area_m2": label.row.area_m2 if label.row else None,
        "status": ITEM_CHECK if reasons else STATUS_OK,
        "reasons": sorted(set(reasons)),
        "kind": KIND_ROOM,
        "zone_label_m2": None,
        "mark_mm": [_r(label.at.x), _r(label.at.y)],
        "shell": _ring(shape.exterior.coords),
        "holes": [_ring(h.coords) for h in shape.interiors],
        "area_mm2": _r(shape.area),
        "perimeter_mm": _r(shape.exterior.length),
        "holes_perimeter_mm": _r(sum(h.length for h in shape.interiors)),
        "openings": [
            {
                "opening_id": c.closer.opening_id,
                "kind": c.closer.kind,
                "width_mm": _r(c.width),
                "line": [_pt(c.line[0]), _pt(c.line[1])],
            }
            for c in gates
        ],
        "open_edges": [
            {"line": [_pt(p) for p in line.coords], "length_mm": _r(length)}
            for length, line in edges
        ],
        "wall_ids": wall_ids,
    }


def unplaced_item(label: Label, reason: str) -> dict[str, object]:
    return {
        "mark": label.mark,
        "name": label.row.name if label.row else "",
        "section_title": label.row.section_title if label.row else "",
        "expl_area_m2": label.row.area_m2 if label.row else None,
        "mark_mm": [_r(label.at.x), _r(label.at.y)],
        "reason": reason,
    }


def lost_item(row: RoomRow) -> dict[str, object]:
    return {
        "mark": row.mark,
        "name": row.name,
        "section_title": row.section_title,
        "expl_area_m2": row.area_m2,
    }


def zone_item(item: dict[str, object], note: ZoneNote, params: Params) -> dict[str, object]:
    """Помещение -> кухонная зона: сверка с подписью, а не с экспликацией; подпись без числа сверить
    не с чем."""
    by_row = (R_AREA, R_CUT, R_UNVERIFIED)
    reasons = [x for x in cast(list[str], item["reasons"]) if x not in by_row]
    if note.area_m2 is None:
        reasons.append(R_UNVERIFIED)
    else:
        off = abs(cast(float, item["area_mm2"]) / 1e6 - note.area_m2) - note.rounding_m2
        share = params.num("room_area_check_share") * note.area_m2
        if off > max(params.num("room_area_check_m2"), share):
            reasons.append(R_AREA)
    return item | {
        "name": ZONE_NAME,
        "expl_area_m2": None,
        "status": ITEM_CHECK if reasons else STATUS_OK,
        "reasons": sorted(reasons),
        "kind": KIND_ZONE,
        "zone_label_m2": note.area_m2,
    }
