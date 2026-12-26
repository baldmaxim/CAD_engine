"""Плиты листа по местам заливки: одно место — одна плита со своей подписью толщины.

Тон у всех плит листа один, поэтому соседние заливки сливаются в общий контур. Подпись толщины и
отметки относится только к тому месту заливки, на котором стоит: контур делится обратно. Место за
стеной — другая плита, даже если залито тем же путём PDF. Общий путь при этом назван номером
заливки: принять по нему толщину соседнего места — предположение, и решает его расчёт объёма.
"""

from collections.abc import Sequence
from typing import Final

import pymupdf
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith import page_cache
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint
from cad_monolith.plan_evidence import Line, slab_tags
from cad_monolith.plan_masks import Layers, MaskProfile

# Заливка под стеной: свободной от стен площади меньше этой доли.
_FREE_SHARE: Final = .25
# Заливки одного чертежа стыкуются с точностью печати координат.
_JOINT_PT: Final = .05
# Шов между кусками одной плиты затягивается на столько с каждой стороны.
_CLOSE_PT: Final = _JOINT_PT / 5
# Щель между заливками уже этой — их стык, а не проём.
_SEAM_PT: Final = .1


def close_seams(layers: Layers) -> None:
    """Щели на стыках заливок — не проёмы: контур с кольцом без площади объёма не имеет."""
    def seam(g: Polygon) -> bool:
        return bool(g.buffer(-_SEAM_PT / 2).is_empty)

    layers.slab = [
        Polygon(g.exterior, [r for r in g.interiors if not seam(Polygon(r))]) for g in layers.slab
    ]
    # Доказательство ищется по номеру места: номера и доказательства сдвигаются вместе.
    kept = [(f, layers.evidence.pop(f"review-{i}", None)) for i, f in enumerate(layers.review)
            if f.origin != "ring" or f.reason != "small_ring" or not seam(f.shape)]
    layers.evidence = {key: proof for key, proof in layers.evidence.items()
                       if not key.startswith("review-")}
    layers.evidence |= {f"review-{i}": proof for i, (_, proof) in enumerate(kept) if proof}
    layers.review = [f for f, _ in kept]


def _attach(groups: dict[int, list[Polygon]], rest: list[Polygon]) -> list[Polygon]:
    """Отдать кусок плите, с которой у него самая длинная общая граница; вернуть ничьи."""
    while rest:
        edges = {key: unary_union(parts).boundary for key, parts in groups.items()}
        placed: list[tuple[int, Polygon]] = []
        left: list[Polygon] = []
        for part in rest:
            near = part.buffer(_JOINT_PT)
            length, key = max(((near.intersection(edge).length, key)
                               for key, edge in edges.items()), default=(0., 0))
            if length > 2 * _JOINT_PT:
                placed.append((key, part))
            else:
                left.append(part)
        if not placed:
            return left
        for key, part in placed:
            groups[key].append(part)
        rest = left
    return []


def _places(fill: BaseGeometry) -> list[list[Polygon]]:
    """Места одной заливки: куски через щель печати — одно место, через стену — разные."""
    parts = [p for g in getattr(fill, "geoms", [fill]) for p in polygons_of(g)]
    whole = unary_union([p.buffer(_CLOSE_PT, join_style="mitre") for p in parts])
    found = [[p for p in parts if p.representative_point().within(place)]
             for place in polygons_of(whole)]
    return [place for place in found if place]


def _links(
    groups: dict[int, list[Polygon]], source: dict[int, int], rest: Sequence[Polygon],
) -> dict[int, tuple[int, int]]:
    """Места одной заливки, между которыми только подложка стен: заливка и номер связной части."""
    found: dict[int, tuple[int, int]] = {}
    for index in sorted(set(source.values())):
        own = [key for key, at in source.items() if at == index]
        if len(own) < 2:
            continue
        parts = [*rest, *(p for key in own for p in groups[key])]
        whole = polygons_of(unary_union([p.buffer(_JOINT_PT) for p in parts]))
        for number, place in enumerate(whole):
            inside = [key for key in own if place.contains(groups[key][0].representative_point())]
            if len(inside) > 1:
                found |= dict.fromkeys(inside, (index, number))
    return found


def _pieces(
    slab: Polygon, paints: Sequence[Paint], walls: BaseGeometry, least: float,
) -> list[tuple[Polygon, tuple[int, int] | None]]:
    """Плиты контура. Второе — заливка и её связная часть, если мест у неё несколько."""
    taken: BaseGeometry = Polygon()
    groups: dict[int, list[Polygon]] = {}
    source: dict[int, int] = {}
    rest: list[Polygon] = []
    # Поздняя заливка напечатана поверх ранней: общее место принадлежит ей.
    for index in range(len(paints) - 1, -1, -1):
        shape = paints[index].shape
        if not shape.intersects(slab):
            continue
        own = shape.intersection(slab).difference(taken)
        taken = taken.union(shape)
        for place in _places(own):
            area = sum(part.area for part in place)
            free = sum(part.difference(walls).area for part in place)
            if free >= least and free >= _FREE_SHARE * area:
                source[len(groups)] = index
                groups[len(groups)] = place
            else:
                rest.extend(place)
    if len(groups) < 2:
        return [(slab, None)]
    links = _links(groups, source, rest)
    # Кусок без общей границы с плитами остаётся отдельной плитой: площадь не теряется.
    found: list[tuple[Polygon, tuple[int, int] | None]] = [
        (part, None) for part in _attach(groups, rest)
    ]
    for key, parts in groups.items():
        # Швы между кусками одной плиты затягиваются, её кромка не сдвигается.
        whole = (unary_union([g.buffer(_CLOSE_PT, join_style="mitre") for g in parts])
                 .buffer(-_CLOSE_PT, join_style="mitre").intersection(slab))
        found += [(part, links.get(key)) for part in polygons_of(whole)
                  if not part.buffer(-_SEAM_PT / 2).is_empty]
    return found


def split(
    layers: Layers, paints: Sequence[Paint], profile: MaskProfile, k: float,
) -> list[int | None]:
    """Разделить слитые плиты по местам заливки. Общая площадь и проёмы не меняются.

    Заливки под стенами и клочки мельче малого проёма остаются при соседней плите; остальные
    места — отдельные плиты, даже мелкие: чужая толщина им не достаётся.
    Возвращает по плите номер заливки, общей у неё с другой плитой за стеной.
    """
    walls = unary_union(layers.vertical)
    own = [p for p in paints if profile.gray_min <= p.gray <= profile.gray_max]
    least = profile.small_ring_m2 * 1e6 / k**2
    found = [
        (part, None if link is None else (number, *link))
        for number, slab in enumerate(layers.slab)
        for part, link in sorted(_pieces(slab, own, walls, least), key=lambda row: -row[0].area)
    ]
    layers.slab = [part for part, _ in found]
    numbers = {link: i for i, link in enumerate(dict.fromkeys(x for _, x in found if x), 1)}
    return [numbers[link] if link else None for _, link in found]


def unproved(
    page: pymupdf.Page, slabs: Sequence[Polygon], reason: str,
) -> dict[str, dict[str, object]]:
    """Сведения о толщине плит, площадь которых не определена: подпись — только справка."""
    lines = [
        Line("".join(s["text"] for s in line["spans"]).strip(),
             tuple(pymupdf.Rect(line["bbox"]) * page.rotation_matrix))
        for block in page_cache.blocks(page, flags=0) for line in block.get("lines", [])
    ]
    tags = [
        (tag, pymupdf.Point((tag.label.bounds[0] + tag.label.bounds[2]) / 2,
                            (tag.label.bounds[1] + tag.label.bounds[3]) / 2)
         * page.derotation_matrix)
        for tag in slab_tags(lines, (0, 0, page.rect.width, page.rect.height), [])
    ]
    found: dict[str, dict[str, object]] = {}
    for i, slab in enumerate(slabs, 1):
        own = [tag for tag, at in tags if slab.contains(Point(at.x, at.y))]
        depths = sorted({tag.thickness_mm for tag in own})
        tops = {tag.top.z_mm if tag.top else None for tag in own}
        found[f"s{i}"] = {
            "mm": None,
            "top_mm": tops.pop() if len(tops) == 1 else None,
            "labels_mm": depths,
            "reason": reason,
            **({"candidate_mm": depths[0]} if len(depths) == 1 else {}),
        }
    return found
