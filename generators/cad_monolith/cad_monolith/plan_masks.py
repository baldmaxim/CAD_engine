"""Локальные кандидаты одного вида КР. Геометрия PDF в pt, без расчёта итогов."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
import pymupdf
from shapely import intersects_xy
from shapely.errors import ShapelyError
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from cad_monolith import page_cache, view_parts
from cad_monolith.axes import Window
from cad_monolith.capitals import Capital
from cad_monolith.capitals import find as find_capitals
from cad_monolith.context import Ctx
from cad_monolith.contour_plates import contour_plates, foundation_fill
from cad_monolith.edge_bridges import Twin, complete
from cad_monolith.elements import El
from cad_monolith.geom import polygons_of
from cad_monolith.geometry_source import Paint, probe
from cad_monolith.key_plan import KeyCorner, key_corner
from cad_monolith.legend_fill import LegendFill, vertical_fill
from cad_monolith.legend_hatch import HatchMatch, match_hatch
from cad_monolith.off_grid import AxisLines, OffGrid
from cad_monolith.params import Params
from cad_monolith.primitive_review import PrimitiveReview
from cad_monolith.raster_tiles import (
    _assemble_clean_raster,
    _Blob,
    _blobs,
    _extract_vertical_mask_closed_hatch,
    _extract_vertical_mask_thick_contour,
    _mask_to_polygons,
    _morph_close,
    _morph_erode,
    _morph_open,
    _native_tile_px_per_pt,
    _split_blobs,
)
from cad_monolith.scale import ScaleInfo
from cad_monolith.slab_pixels import Palette, mend_seams
from cad_monolith.titled_views import marked_fill, named_uprights, only_plates
from cad_monolith.vertical import run_hatch

# Растр v0.14: в его пикселях заданы close_px/open_px и прежний отсев крапин.
_KERNEL_PX_PER_PT = 2.0
# 30 px² растра v0.14 (min_px очищенной маски плиты).
_MIN_SLAB_BLOB_PT2 = 30 / _KERNEL_PX_PER_PT**2
# Упрощение контура плиты v0.14.
_SLAB_SIMPLIFY_PT = 0.5
# Спорных участков плиты на вид (прежний предел raster_review_budget).
_MAX_REVIEW = 4096
# Отказы полигонизации, при которых теряется только перечень спорных, не маска.
_REVIEW_BUDGETS = {"raster_run_budget", "raster_component_budget", "raster_rect_budget"}
# Сторона плитки перечня, когда вся маска не помещается в бюджет интервалов.
_TILE_PX = 1024
# Интервалов на все плитки вместе: дальше плитки идут прямоугольниками.
_MAX_TILED_RUNS = 1_000_000
# Замкнутая пустота, залитая очисткой целиком: уже этой средней ширины — щель штриховки
# или шов, а не проём.
_MIN_OPENING_WIDTH_MM = 300.
# От этой площади такая пустота всегда в перечне narrow_gap, хоть и мельче ядра в pt.
_MIN_VOID_REVIEW_M2 = .02
# Бюджет поиска пустот выше обычного: белая штриховка плиты даёт сотни тысяч интервалов.
_MAX_VOID_RUNS = 2_000_000


@dataclass(frozen=True)
class MaskProfile:
    """Гипотезы оформления. Подтверждать на опорах каждого семейства чертежей."""

    gray_min: int = 205
    gray_max: int = 243
    chroma: int = 10
    min_slab_m2: float = 5.
    min_vertical_m2: float = .08
    small_ring_m2: float = .35
    hatch_density: float = .05
    edge_overlap: float = .10
    edge_band_pt: float = 2.
    support_share: float = .90
    close_px: int = 7
    open_px: int = 5

    @classmethod
    def from_params(cls, params: Params) -> MaskProfile:
        palette = Palette.from_params(params)
        return cls(gray_min=palette.low, gray_max=palette.high, chroma=palette.chroma)

    def __post_init__(self) -> None:
        if not (0 < self.gray_min < self.gray_max < 255 and 0 <= self.chroma <= 255):
            raise ValueError("invalid_gray")
        if not all(math.isfinite(v) and v > 0 for v in (
            self.min_slab_m2, self.min_vertical_m2, self.small_ring_m2, self.hatch_density,
            self.edge_band_pt,
        )):
            raise ValueError("invalid_threshold")
        if not 0 <= self.edge_overlap < .5 or not .5 < self.support_share <= 1:
            raise ValueError("invalid_overlap")
        if not all(type(v) is int and 0 < v <= 31 and v%2 for v in (self.close_px,self.open_px)):
            raise ValueError("invalid_kernel")


@dataclass(frozen=True)
class Fragment:
    origin: Literal["slab", "vertical", "ring"]
    reason: str
    shape: Polygon
    # Только для narrow_gap / narrow_bridge: правка уже в контуре или лишь предложена.
    applied: bool | None = None


@dataclass
class Layers:
    source: str
    slab: list[Polygon] = field(default_factory=list)
    vertical: list[Polygon] = field(default_factory=list)
    openings: list[Polygon] = field(default_factory=list)
    review: list[Fragment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rings: int = 0
    key_corner: KeyCorner | None = None
    hatch_match: HatchMatch | None = None
    raster_stats: dict[str, int | float] = field(default_factory=dict)
    evidence: dict[str, dict[str, object]] = field(default_factory=dict)
    # Вертикали из vertical, принятые за рамками осей: корпус для них не установлен.
    off_grid: list[Polygon] = field(default_factory=list)
    # Перечень спорных мест неполный. Не заметка: маска вида остаётся годной.
    review_truncated: bool = False
    # Капители плиты и спорные кандидаты: отдельный перечень, в slab и review не входят.
    capitals: list[Capital] = field(default_factory=list)
    # Отказ поиска капителей. Маски вида от него не зависят.
    capital_note: str | None = None
    # Участки толщины и балки: добавка к маскам вида, в плиту и спорные места не входят.
    parts: list[El] = field(default_factory=list)
    parts_log: dict[str, Any] = field(default_factory=dict)
    # Вертикали взяты из сплошной заливки по образцу условных обозначений.
    legend_fill: LegendFill | None = None
    # На виде две группы шагов штриховки: редкая отдана на проверку.
    mixed_hatch: bool = False


def _visible(
    page: pymupdf.Page, win: Window, rate: float, shape: tuple[int, ...],
) -> np.ndarray:
    """Порядок печати, обрезка и прозрачность — по итоговому виду MuPDF."""
    clip = pymupdf.Rect(win) * page.rotation_matrix
    transform = page.derotation_matrix * pymupdf.Matrix(
        rate, 0, 0, rate, -win[0] * rate, -win[1] * rate
    )
    pix = page.get_displaylist(annots=False).get_pixmap(matrix=transform, clip=clip, alpha=False)
    if pix.x or pix.y or (pix.height, pix.width, pix.n) != shape:
        raise ValueError("unregistered_raster")
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(shape)


def _kernel_px(size: int, rate: float) -> int:
    """Ближайшее нечётное ядро того же физического размера, что `size` px в v0.14."""
    return 2 * math.floor(size * rate / _KERNEL_PX_PER_PT / 2) + 1


@dataclass(frozen=True)
class _Delta:
    """Пиксели, по которым нужна проверка человеком.

    Участки мельче side_pt уходят в статистику stat_minor_*; без side_pt остаются все.
    """

    reason: str
    mask: np.ndarray
    side_pt: float | None = None
    stat: str = ""
    applied: bool | None = None


def _delta_blobs(
    mask: np.ndarray, side_pt: float | None, rate: float,
) -> tuple[list[_Blob], int, int]:
    """Участки на проверку и (число, площадь в px) мелких."""
    if side_pt is None:
        return _blobs(mask), 0, 0
    return _split_blobs(mask, side_pt * rate)


def _tiled_blobs(delta: _Delta, rate: float) -> tuple[list[_Blob], int, int]:
    """То же по квадратным плиткам. Плитка вне бюджета — прямоугольник: участок без интервалов."""
    found: list[_Blob] = []
    count = area = kept = 0
    height, width = delta.mask.shape
    for top in range(0, height, _TILE_PX):
        for left in range(0, width, _TILE_PX):
            tile = delta.mask[top:top + _TILE_PX, left:left + _TILE_PX]
            if not tile.any():
                continue
            try:
                if kept > _MAX_TILED_RUNS:
                    raise ValueError("raster_run_budget")
                large, minor, minor_px = _delta_blobs(tile, delta.side_pt, rate)
            except ValueError as exc:
                if str(exc) != "raster_run_budget":
                    raise
                cols, rows = np.flatnonzero(tile.any(axis=0)), np.flatnonzero(tile.any(axis=1))
                large, minor, minor_px = [_Blob(
                    int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1,
                    int(np.count_nonzero(tile)), [],
                )], 0, 0
            kept += sum(len(blob.runs) for blob in large)
            found.extend(
                replace(
                    blob, x0=blob.x0 + left, y0=blob.y0 + top, x1=blob.x1 + left,
                    y1=blob.y1 + top,
                    runs=[(y + top, a + left, b + left) for y, a, b in blob.runs],
                )
                for blob in large
            )
            count += minor
            area += minor_px
    return found, count, area


def _review_deltas(
    layers: Layers, deltas: Sequence[_Delta],
    origin: tuple[float, float], rate: float, allowed: BaseGeometry,
) -> None:
    """Спорные участки плиты из пиксельных масок: крупное — на проверку, мелкое — в статистику.

    Переполнение списка и бюджетов растра не лишает вид маски: сначала остаются правки, уже
    применённые к контуру, затем крупнейшие участки; review_truncated говорит, что перечень
    неполный.
    """
    found: list[tuple[_Delta, _Blob]] = []
    complete = True
    for delta in deltas:
        try:
            large, count, area = _delta_blobs(delta.mask, delta.side_pt, rate)
        except ValueError as exc:
            if str(exc) != "raster_run_budget":
                raise
            complete = False
            large, count, area = _tiled_blobs(delta, rate)
        if delta.side_pt is not None:
            layers.raster_stats[f"{delta.stat}_minor_count"] = count
            layers.raster_stats[f"{delta.stat}_minor_pt2"] = area / rate**2
        found.extend((delta, blob) for blob in large)
    found.sort(key=lambda item: (
        item[0].applied is not True, -item[1].area, item[0].reason, item[1].y0, item[1].x0,
    ))
    for delta, blob in found:
        if len(layers.review) >= _MAX_REVIEW:
            complete = False
            break
        x0, y0 = origin[0] + blob.x0 / rate, origin[1] + blob.y0 / rate
        try:
            shapes = _mask_to_polygons(
                blob.crop(), x0, y0, rate, min_px=1, simplify_pt=0,
            ) if blob.runs else [
                box(x0, y0, origin[0] + blob.x1 / rate, origin[1] + blob.y1 / rate)
            ]
        except ValueError as exc:
            if str(exc) not in _REVIEW_BUDGETS:
                raise
            complete = False
            continue
        if len(shapes) > 1:
            # Перемычка в сотую пикселя склеивает касания углами в один полигон.
            shapes = _parts(unary_union(
                [pg.buffer(.01 / rate, join_style="mitre") for pg in shapes]
            ))
        parts = [part for pg in shapes for part in _parts(pg.intersection(allowed))]
        room = _MAX_REVIEW - len(layers.review)
        complete = complete and len(parts) <= room
        layers.review.extend(
            Fragment("slab", delta.reason, part, applied=delta.applied) for part in parts[:room]
        )
    if not complete:
        layers.review_truncated = True


def _filled_voids(filled: np.ndarray, left: np.ndarray, min_px: float) -> list[_Blob]:
    """Замкнутые пустоты, залитые очисткой целиком, площадью от min_px.

    filled — залитые пиксели, left — оставшиеся пустыми; вместе это пустота до очистки.
    """
    height, width = filled.shape
    near = np.zeros_like(left)
    near[1:] |= left[:-1]
    near[:-1] |= left[1:]
    near[:, 1:] |= left[:, :-1]
    near[:, :-1] |= left[:, 1:]
    return [
        blob for blob in _blobs(filled, max_runs=_MAX_VOID_RUNS)
        if blob.area >= min_px
        and blob.x0 > 0 and blob.y0 > 0 and blob.x1 < width and blob.y1 < height
        and not any(near[y, a:b].any() for y, a, b in blob.runs)
    ]


def _slab_tiles(
    doc: pymupdf.Document, page: pymupdf.Page, win: Window, profile: MaskProfile,
    k: float, rate: float, layers: Layers, allowed: BaseGeometry, pen: float,
    paints: Sequence[Paint],
) -> list[Polygon]:
    arr, x, y, rate = _assemble_clean_raster(doc, page, win, rate)
    palette = Palette(profile.gray_min, profile.gray_max, profile.chroma)
    raw = palette.select(arr)
    shape = arr.shape
    del arr

    def by_size(*deltas: _Delta) -> None:
        _review_deltas(layers, deltas, (x, y), rate, allowed)

    def review(delta: np.ndarray, reason: str, applied: bool | None = None) -> None:
        """Пока всё помещается — порядок и координаты обхода всей маски, иначе крупнейшие."""
        try:
            parts = [
                part for pg in _mask_to_polygons(delta, x, y, rate, min_px=1, simplify_pt=0)
                for part in _parts(pg.intersection(allowed))
            ]
        except ValueError as exc:
            if str(exc) not in _REVIEW_BUDGETS:
                raise
        else:
            if len(parts) <= _MAX_REVIEW - len(layers.review):
                layers.review.extend(Fragment("slab", reason, part, applied) for part in parts)
                return
        by_size(_Delta(reason, delta, applied=applied))

    overlay: list[_Delta] = []
    if layers.source == "mixed":
        visible = _visible(page, win, rate, shape)
        ink = palette.select(visible)
        # Серые пиксели сглаживания текста и осей не являются заливкой.
        # Добавление материала требует и видимой краски, и геометрии заливки
        # с учётом PDF clip. Проверяем только отличающиеся пиксели полосы.
        fills = unary_union([p.shape for p in paints if palette.low <= p.gray <= palette.high])
        for start in range(0, len(raw), 128):
            band = ink[start:start + 128]
            row, col = np.nonzero(band & ~raw[start:start + 128])
            if len(row):
                band[row, col] = intersects_xy(
                    fills, x + (col + .5) / rate, y + (start + row + .5) / rate
                )
        # Тёмные подписи и штрихи на подложке сами по себе не доказывают пустоту.
        ink |= raw & (visible.max(axis=2) < profile.gray_min)
        del visible
        # Мелочь тоньше ядра очистки — в статистику; сама подложка берётся целиком.
        overlay.append(_Delta(
            "mixed_overlay", ink ^ raw,
            min(profile.close_px, profile.open_px) / _KERNEL_PX_PER_PT, "overlay",
        ))
        raw = ink
    if layers.source == "single_raster" and (not raw.any() or raw.all()):
        layers.notes.append("no_plan_contrast")
        return []
    # Шов — до двух пикселей у доказанного стыка. Дальше тайлы и mixed идут через
    # очистку v0.14, один растр сохраняет исходную геометрию.
    fixed = mend_seams(raw, page, win, rate, min(2, profile.close_px - 1))
    single = layers.source == "single_raster"
    if single:
        # Один растр: морфология только предлагает правку, контур остаётся исходным.
        radius = min(math.ceil(rate * pen), math.floor(50 * rate / k))
        close = min(profile.close_px, 2 * radius + 1)
        opening = min(profile.open_px, 2 * radius + 1)
    else:
        close = _kernel_px(profile.close_px, rate)
        opening = _kernel_px(profile.open_px, rate)
    if single:
        closed = _morph_close(fixed, close)
    else:
        # Нули за краем окна: иначе закрытие приклеивает к краю выступ, не дошедший до него.
        closed = _morph_close(np.pad(fixed, close), close)[close:-close, close:-close]
    proposed = _morph_open(closed, opening)
    unjudged = False
    if not single:
        added = proposed & ~fixed
        # Пустоты, залитые целиком: проём возвращается в контур, щель — в перечень всегда.
        gaps = np.zeros_like(added)
        try:
            voids = _filled_voids(
                added, ~fixed & ~proposed, _MIN_VOID_REVIEW_M2 * 1e6 / k**2 * rate**2,
            )
        except ValueError as exc:
            if str(exc) != "raster_run_budget":
                raise
            voids, unjudged = [], True
        for void in voids:
            area = void.area / rate**2 * k**2
            long_side = max(void.x1 - void.x0, void.y1 - void.y0) / rate * k
            is_opening = (
                area >= profile.small_ring_m2 * 1e6 and area / long_side >= _MIN_OPENING_WIDTH_MM
            )
            if is_opening:
                # У сети щелей «средняя ширина» велика: нужен и квадрат той же стороны внутри.
                # Мельче 3 px щель от проёма не отличить: такая пустота идёт в перечень.
                side = max(3, 2 * ((math.ceil(_MIN_OPENING_WIDTH_MM / k * rate) - 1) // 2) + 1)
                is_opening = bool(_morph_erode(np.pad(void.crop(), side), side).any())
            target = proposed if is_opening else gaps
            for row, a, b in void.runs:
                added[row, a:b] = False
                target[row, a:b] = not is_opening
    layers.raster_stats.update(
        px_per_pt=rate, close_px=close, open_px=opening, raw_px=int(raw.sum()),
        fixed_px=int(fixed.sum()), proposed_px=int(proposed.sum()),
    )
    if single:
        review(fixed ^ raw, "tile_seam")
        review(proposed & ~fixed, "narrow_gap", False)
        review(fixed & ~proposed, "narrow_bridge", False)
        polygons = _mask_to_polygons(fixed, x, y, rate, min_px=1, simplify_pt=0.5 / rate)
    else:
        start = len(layers.review)
        # Правки, уже применённые к контуру, берут лимит перечня первыми.
        by_size(
            _Delta("narrow_gap", gaps, applied=True),
            _Delta("narrow_gap", added,
                   profile.close_px / _KERNEL_PX_PER_PT, "added", True),
            _Delta("narrow_bridge", fixed & ~proposed,
                   profile.open_px / _KERNEL_PX_PER_PT, "removed", True),
        )
        mark = len(layers.review)
        seam = fixed ^ raw
        by_size(*overlay)
        review(seam, "tile_seam")
        if layers.review_truncated:
            # Не всё поместилось: прочие участки — общим порядком по площади.
            del layers.review[mark:]
            by_size(*overlay, _Delta("tile_seam", seam))
        # Порядок перечня прежний: подложка, швы, затем правки очистки.
        layers.review[start:] = layers.review[mark:] + layers.review[start:mark]
        if unjudged:
            layers.review_truncated = True
        islands: list[int] = []
        polygons = _mask_to_polygons(
            proposed, x, y, rate, min_px=math.ceil(_MIN_SLAB_BLOB_PT2 * rate**2),
            simplify_pt=_SLAB_SIMPLIFY_PT, skipped=islands,
        )
        layers.raster_stats.update(
            dropped_island_count=len(islands), dropped_island_pt2=sum(islands) / rate**2,
        )
    if single:
        images = [box(*info["bbox"]) for info in page_cache.images(page)]
        if not any(
            pg.area * k**2 >= profile.min_slab_m2 * 1e6
            and any(image.buffer(-0.5 / rate).covers(pg) for image in images)
            for pg in polygons
        ):
            layers.notes.append("no_plan_contrast")
            return []
    return polygons


def _vertical_tiles(
    doc: pymupdf.Document, page: pymupdf.Page, win: Window, k: float, notes: list[str],
) -> list[Polygon]:
    rate = _native_tile_px_per_pt(page,win)
    arr,x,y,rate = _assemble_clean_raster(doc,page,win,rate)
    gray = arr.mean(axis=2,dtype=np.float32).astype(np.uint8)
    del arr
    mask,count = _extract_vertical_mask_thick_contour(gray,k,rate,wx0=x,wy0=y)
    if not count:
        notes.append("fallback_hatch")
        mask = _extract_vertical_mask_closed_hatch(gray,k,rate,wx0=x,wy0=y)
    return _mask_to_polygons(mask,x,y,rate,min_px=12,simplify_pt=.4)


def _parts(shape: BaseGeometry) -> list[Polygon]:
    if shape.geom_type == "GeometryCollection":
        return [p for child in shape.geoms for p in _parts(child)]
    return polygons_of(shape)


def separate(
    layers: Layers, slabs: Sequence[Polygon], uprights: Sequence[Polygon],
    allowed: BaseGeometry, grid: BaseGeometry, k: float, profile: MaskProfile,
    confirm: Callable[[Sequence[Polygon], Sequence[Polygon]], Sequence[bool]] | None = None,
) -> None:
    """Вырезы — ссылки на пустоты заливки. Исключения и вертикали не становятся проёмами.

    confirm решает по спорным вне сетки и принятым этого вида; без него все они спорные.
    """
    material: BaseGeometry = Polygon()
    for shapes, limit, dest in (
        (slabs,profile.min_slab_m2,layers.slab),
        (uprights,profile.min_vertical_m2,layers.vertical),
    ):
        origin: Literal["slab", "vertical"] = "slab" if dest is layers.slab else "vertical"
        parts = _parts(unary_union(shapes).intersection(allowed))
        sized = [pg.area*k*k >= limit*1e6 for pg in parts]
        placed = [
            pg.intersects(grid)
            or material.intersection(pg).area >= profile.support_share*pg.area
            for pg in parts
        ]
        # Образцы — только принятые прежним правилом: принятые за рамкой цепочку не строят.
        samples = [pg for pg, big, at in zip(parts, sized, placed, strict=True) if big and at]
        confirmed: set[int] = set()
        if origin == "vertical" and confirm is not None:
            # Обрезанный границей области контур дал бы edge_cut всему виду.
            doubtful = [
                pg for pg, big, at in zip(parts, sized, placed, strict=True)
                if big and not at and not pg.intersects(allowed.boundary)
            ]
            if doubtful:
                confirmed = {
                    id(pg)
                    for pg, ok in zip(doubtful, confirm(doubtful, samples), strict=True) if ok
                }
        for pg, big, at in zip(parts, sized, placed, strict=True):
            if not big:
                layers.review.append(Fragment(origin, "small_component", pg))
                continue
            off = id(pg) in confirmed
            if not at and not off:
                layers.review.append(Fragment(origin, "outside_grid", pg))
            else:
                (layers.off_grid if off else dest).append(pg)
                if pg.intersects(allowed.boundary) and "edge_cut" not in layers.notes:
                    layers.notes.append("edge_cut")
        if dest is layers.slab:
            material = unary_union(layers.slab)
    # В конец списка: номера прежних вертикалей в id вида не сдвигаются.
    layers.vertical.extend(layers.off_grid)
    vertical = unary_union(layers.vertical)
    seen: BaseGeometry = Polygon()
    for part in sorted(layers.slab,key=lambda p: Polygon(p.exterior).area,reverse=True):
        for ring in part.interiors:
            layers.rings += 1
            void = Polygon(ring)
            # Внутри выреза может находиться другой остров той же плиты.
            if void.intersects(allowed.boundary):
                layers.review.append(Fragment("ring", "exclusion", void))
                continue
            gaps = void.difference(material).difference(seen)
            seen = seen.union(void)
            for gap in _parts(gaps):
                overlap = gap.intersection(vertical)
                inside = gap.buffer(-profile.edge_band_pt)
                if overlap.area > 0 and (
                    overlap.area > gap.area*profile.edge_overlap or inside.is_empty
                    or inside.intersection(overlap).area > 0
                ):
                    layers.review.append(Fragment("ring", "vertical_contact", gap))
                    continue
                for clear in _parts(gap.difference(vertical)):
                    if clear.area*k*k < profile.small_ring_m2*1e6:
                        layers.review.append(Fragment("ring", "small_ring", clear))
                    else:
                        layers.openings.append(clear)


def extract(
    doc: pymupdf.Document, page: pymupdf.Page, win: Window, exclusions: Sequence[Window],
    grids: Sequence[Window], scales: Sequence[ScaleInfo], kind: str, params: Params,
    profile: MaskProfile, *, axis_lines: AxisLines = (), titled: bool = False,
    twin: Twin | None = None,
) -> Layers:
    """axis_lines — по каждой сетке позиции вертикальных (x) и горизонтальных (y) осей в pt.

    titled — тип вида прочитан с его собственного заголовка, легенды у вида нет.
    twin — план вертикалей того же листа: он повторяет край плиты этого вида.
    """
    if kind not in {"foundation","horizontal","vertical","combined"}:
        raise ValueError("unknown_kind")
    if not grids or len(grids) != len(scales):
        raise ValueError("missing_grid")
    values = []
    for scale in scales:
        value = scale.mm_per_pt
        if (not scale.confirmed or value is None or not math.isfinite(value) or value <= 0
                or scale.source not in ("axis_grid","dimension_chains")
                or scale.engine_status != "dimension_checks_passed"):
            raise ValueError("unconfirmed_scale")
        values.append(value)
    if max(values)/min(values) > 1.005:
        raise ValueError("incompatible_scales")
    # Первая сетка — явно назначенная основная. Коэффициент нужен лишь для фильтров.
    k = values[0]
    allowed = box(*win).difference(unary_union([box(*w) for w in exclusions]))
    if any(not box(*g).intersects(allowed) for g in grids) or allowed.is_empty:
        raise ValueError("grid_outside_region")
    grid = unary_union([box(*w) for w in grids])
    q = probe(page,win)
    # Линейный план плиты: заливок у вида нет вовсе, край начерчен.
    source = "vector" if titled and q.source == "unknown" and not q.tile_count else q.source
    result = Layers(source)
    if source not in {"tiles", "single_raster", "mixed", "vector"} or q.unsupported:
        result.notes.append("unsupported_graphics")
        return result
    slabs: list[Polygon] = []
    uprights: list[Polygon] = []
    doubtful: list[tuple[str, Polygon]] = []
    solid: LegendFill | None = None
    want_slab = kind != "vertical"
    want_vertical = kind in {"vertical","combined"}
    if source != "vector":
        rate = _native_tile_px_per_pt(page, win)
        if (win[2]-win[0])*(win[3]-win[1])*rate**2 > 100_000_000:
            result.notes.append("raster_budget")
            return result
        if want_slab:
            slabs = _slab_tiles(
                doc, page, win, profile, k, rate, result, allowed,
                max(params.nums("slab_pens_primary")), q.paints,
            )
        if want_vertical:
            uprights = _vertical_tiles(doc,page,win,k,result.notes)
    if source in {"vector", "mixed"}:
        marked = (marked_fill(page, q.paints, allowed, k)
                  if titled and want_vertical and source == "vector" else ([], []))
        if marked[0]:
            uprights.extend(marked[0])
            doubtful.extend(("upright_unmarked", g) for g in marked[1])
        elif want_vertical:
            ctx = Ctx(page,params,page_cache.drawings(page),win,k,None)
            candidates = run_hatch(ctx)
            if ctx.log.get("hatch_cover_median",0) < profile.hatch_density:
                # Штриховки нет: сплошная заливка годится только с образцом в легенде.
                solid = vertical_fill(page, q.paints, allowed) if source == "vector" else None
                if solid and solid.shapes:
                    result.legend_fill = solid
                    allowed = allowed.difference(solid.legend)
                    uprights.extend(solid.shapes)
                elif not uprights:
                    result.notes.append("weak_hatch")
            else:
                vector = [part for c in candidates for part in _parts(c.poly)]
                doubtful = ctx.doubtful
                if titled:
                    vector, loose = named_uprights(page, vector, allowed)
                    doubtful = [*doubtful, *(("upright_unmarked", g) for g in loose)]
                result.mixed_hatch = bool(ctx.log.get("mixed_hatch_step"))
                if vector and source == "mixed":
                    if not uprights and "fallback_hatch" in result.notes:
                        result.notes.remove("fallback_hatch")
                    occupied = unary_union(vector)
                    for part in uprights:
                        if part.intersects(occupied) and not occupied.covers(part):
                            result.review.append(Fragment("vertical", "mixed_overlay", part))
                    uprights = [p for p in uprights if not p.intersects(occupied)]
                uprights.extend(vector)
        if want_slab and source == "vector":
            # Тон образца вертикалей плитой уже не бывает: одна заливка — одна конструкция.
            upright = solid.tone if solid and solid.shapes else None
            for paint in [] if titled else q.paints:
                if profile.gray_min <= paint.gray <= profile.gray_max and paint.gray != upright:
                    slabs.extend(_parts(paint.shape))
            if kind == "foundation" and not slabs:
                slabs = foundation_fill(page, q.paints, win, allowed, k)
            # Мелкие серые заливки плитой не станут: край ищется по образцу контура.
            outlined = (contour_plates(page, win, allowed, k, titled=titled)
                        if (titled or kind == "horizontal")
                        and sum(g.area for g in slabs) < .1*grid.area
                        else None)
            if titled:
                outlined = complete(page, win, allowed, k, q.paints, outlined, twin,
                                    foundation=kind == "foundation")
            if outlined and (outlined.slabs or titled):
                slabs = outlined.slabs
                result.review.extend(
                    Fragment("slab", reason, part)
                    for reason, shapes in (("slab_unconfirmed", outlined.unsure),
                                           ("sheet_cut", outlined.cuts))
                    for part in shapes
                )
    result.review.extend(
        Fragment("vertical", reason, part)
        for reason, face in doubtful
        for part in _parts(face.intersection(allowed))
    )
    raster = None if source == "vector" else (
        lambda: _assemble_clean_raster(doc, page, win, rate)
    )
    # Сетка по местным маркам неполна; конструкции вида с заголовком доказаны марками и
    # подписями толщины, поэтому граница — рамка вида.
    separate(result,slabs,uprights,allowed,allowed if titled else grid,k,profile,
             OffGrid(page, profile.gray_min, profile.gray_max, axis_lines, raster))
    if titled and result.openings:
        # Просвет между двумя плитами — не проём: проём обведён внутри одной плиты.
        own = unary_union([Polygon(r) for g in slabs for r in g.interiors])
        gaps = [g for g in result.openings if g.intersection(own).area < .5*g.area]
        # Проём с незамкнутым краем уже показан среди спорных.
        doubt = unary_union([f.shape for f in result.review if f.reason == "slab_unconfirmed"])
        result.openings = [
            g for g in result.openings
            if all(g is not h for h in gaps) and g.intersection(doubt).area < .5*g.area
        ]
        result.review.extend(Fragment("slab", "slab_unconfirmed", g) for g in gaps)
    if result.off_grid:
        result.raster_stats.update(
            off_grid_vertical_count=len(result.off_grid),
            off_grid_vertical_pt2=sum(pg.area for pg in result.off_grid),
        )
    subjects = [(f"slab_hole-{i}", pg) for i, pg in enumerate(result.openings)]
    subjects.extend(
        (f"review-{i}", f.shape) for i, f in enumerate(result.review)
        if f.origin == "ring" or f.reason in {"narrow_gap", "mixed_overlay", "tile_seam"}
    )
    if subjects or (result.slab and PrimitiveReview.has_label(page, allowed)):
        primitives = PrimitiveReview(page, win, allowed)
        if primitives.edges or primitives.labels:
            for frame in primitives.missing(unary_union(result.slab), unary_union(result.vertical)):
                subjects.append((f"review-{len(result.review)}", frame))
                result.review.append(Fragment("slab", "missing_opening", frame))
            for key, shape in subjects:
                result.evidence[key] = primitives.evidence(shape, min(1.25, 25 / k))
    if want_slab and result.slab and kind != "foundation":
        # На фундаментной плите рамка с «h=» — приямок или ступень, а не капитель.
        skipped: list[str] = []
        try:
            result.capitals = find_capitals(
                page, win, allowed, k, result.slab,
                result.vertical if want_vertical else None, raster, skipped,
            )
        except (ArithmeticError, LookupError, ValueError, ShapelyError) as exc:
            result.capital_note = str(exc)[:200]
        else:
            if skipped:
                result.capital_note = "capital_geometry: " + ", ".join(skipped)[:180]
    if want_slab and result.slab:
        try:
            added = view_parts.extract(
                doc, page, allowed, result.slab, result.vertical if want_vertical else (),
                params, k,
            )
        except (ArithmeticError, LookupError, ValueError, ShapelyError) as exc:
            result.parts_log = {"failed": type(exc).__name__}
        else:
            result.parts, result.parts_log = added.items, added.log
            result.capitals.extend(added.capitals)
    unproven = titled and any(f.reason == "slab_unconfirmed" for f in result.review)
    if want_slab and not result.slab and not unproven:
        result.notes.append("missing_slab")
    if want_vertical and not result.vertical:
        if titled and kind == "combined" and result.slab and only_plates(page, allowed):
            # Ни одной марки вертикали: на плане только плита, а полосы парапета не доказаны.
            result.notes = [note for note in result.notes if note != "weak_hatch"]
            result.review.extend(
                Fragment("vertical", "upright_unmarked", part)
                for paint in q.paints for part in _parts(paint.shape.intersection(allowed))
                if part.area*k*k >= profile.min_vertical_m2*1e6
            )
        else:
            result.notes.append("missing_vertical")
    return result


def _vertical_samples(page: pymupdf.Page) -> list[tuple[int,Window]]:
    """Образцы слева от явного описания вертикалей. ROI может задеть легенду."""
    paints = probe(page, tuple(page.rect * page.derotation_matrix)).paints
    samples: list[tuple[int,Window]] = []
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip().lower()
            if not re.match(r"^[-–—]\s*монолитные\s+(?:железобетон+ые\s+)?"
                            r"вертикальные\s+конструкции\b", text):
                continue
            x,y,_,v = line["bbox"]
            h = v-y
            matches = []
            for paint in paints:
                a,b,c,d = paint.shape.bounds
                if (0 < x-c < 3*h and abs((b+d-y-v)/2) < .35*h and .5*h <= d-b <= 2*h
                        and 2*(d-b) <= c-a <= 8*h
                        and paint.shape.area >= .99*(c-a)*(d-b)):
                    matches.append(paint.gray)
                    samples.append((paint.gray,(a,b,c,d)))
            if len(matches) != 1:
                raise ValueError("ambiguous_legend")
    return samples


def roof_pair(page: pymupdf.Page, windows: list[Window]) -> tuple[Window,Window] | None:
    """План покрытия и схема парапетов с повторным фоном той же плиты."""
    if len(windows) != 2:
        return None
    slabs: set[Window] = set()
    parapets: set[Window] = set()
    for block in page_cache.blocks(page, flags=0):
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip().lower()
            owners = [w for w in windows if pymupdf.Rect(line["bbox"]) in pymupdf.Rect(w)]
            if re.match(r"^плита\s+покрытия\b", text):
                slabs.update(owners)
            elif re.match(r"^схема\s+\S+\s+парапетов\b", text):
                parapets.update(owners)
    if not parapets:
        return None
    # При пересечении рамок заголовок второй схемы может попасть и в первую.
    if len(slabs) != 1 or len(parapets-slabs) != 1:
        raise ValueError("ambiguous_roof")
    return next(iter(slabs)), next(iter(parapets-slabs))


def control_window(win: Window, neighbor: Window) -> Window:
    """Для масштаба берём только полосу вне соседней схемы."""
    x,y,u,v = win
    a,b,c,d = neighbor
    if min(u,c) <= max(x,a) or min(v,d) <= max(y,b):
        return win
    strips = [(x,y,a,v),(c,y,u,v),(x,y,u,b),(x,d,u,v)]
    return max(strips, key=lambda w: (w[2]-w[0])*(w[3]-w[1]))


def directed_layers(
    page: pymupdf.Page, win: Window, exclusions: Sequence[Window], support: Window,
    scale: ScaleInfo, kind: str, profile: MaskProfile,
    *, neighbor: Window | None = None,
) -> tuple[Layers, list[int]]:
    """Векторная заливка без прямоугольной сетки. Опора — марки и размерные отрезки."""
    k = scale.mm_per_pt
    if (not scale.confirmed or k is None or not math.isfinite(k) or k <= 0
            or scale.source != "dimension_chains"
            or scale.engine_status != "dimension_checks_passed"):
        raise ValueError("unconfirmed_scale")
    if kind not in {"horizontal","foundation","vertical"}:
        raise ValueError("unknown_kind")
    q = probe(page,win,neighbor=neighbor)
    if q.tile_count or (q.unsupported and kind != "vertical") or not q.paints:
        raise ValueError("unsupported_graphics")
    result = Layers("vector")
    vertical = kind == "vertical"
    if vertical:
        refs = _vertical_samples(page)
        shades = {gray for gray,_ in refs}
        samples = [bounds for _,bounds in refs]
        if q.unsupported:
            result.hatch_match = match_hatch(page, win, q, refs, profile.min_vertical_m2*1e6/k**2)
            shades = {result.hatch_match.plan_gray}
    else:
        shades = {p.gray for p in q.paints if profile.gray_min <= p.gray <= profile.gray_max}
        samples = []
    allowed = box(*win).difference(unary_union([box(*w) for w in [*exclusions,*samples]]))
    if result.hatch_match:
        for paint in q.paints:
            if paint.gray not in shades and paint.gray < 230:
                for part in _parts(paint.shape.intersection(allowed)):
                    result.review.append(Fragment("vertical","unconfirmed_hatch",part))
    if not shades:
        raise ValueError("missing_legend" if vertical else "missing_slab")
    shapes = [part for p in q.paints if p.gray in shades for part in _parts(p.shape)]
    separate(result, [] if vertical else shapes, shapes if vertical else [],
             allowed, box(*support), k, profile)
    if (kind == "horizontal" and result.notes == ["edge_cut"] and len(shapes) == 1
            and box(*win).contains_properly(shapes[0])):
        # Возвращаем ровно угол единственной исходной заливки. Ни остальные
        # исключения, ни область поиска смежных заливок не расширяются.
        slab = shapes[0]
        hits = [w for w in exclusions if slab.intersects(box(*w))]
        if len(hits) == 1 and sum(p.shape.intersects(box(*hits[0])) for p in q.paints) == 1:
            corner = key_corner(page, slab, hits[0])
            if corner:
                result = Layers("vector", key_corner=corner)
                separate(result, [slab], [], box(*win), box(*support), k, profile)
    if not (result.slab or result.vertical) or result.notes:
        raise ValueError("incomplete_layers")
    if not vertical:
        # Смежная заливка может быть перепадом с другой отметкой верха.
        material = unary_union(result.slab)
        other = unary_union([p.shape for p in q.paints if p.gray not in shades])
        for pg in _parts(other.intersection(allowed).difference(material)):
            if pg.area*k*k >= profile.min_slab_m2*1e6 and pg.distance(material) <= .25:
                result.review.append(Fragment("slab","adjacent_fill",pg))
    return result, sorted(shades)
