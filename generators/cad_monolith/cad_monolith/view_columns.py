"""Одна рамка распознавания на несколько планов в ряд: рамку делят полосы между их сетками.

Марки такой рамки повторяются, и какая ось своя, решить нельзя. Но каждый план связан своими
осями, а полосу между соседними планами ни одна ось не пересекает. Часть без собственного
заголовка «Схема расположения …» планом не считается, тогда рамка остаётся целой.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import pymupdf

from cad_monolith.mark_grid import Ring
from cad_monolith.plan_regions import Region
from cad_monolith.second_grid import Lines, axis_ends
from cad_monolith.titled_views import view_kind


def split(
    page: pymupdf.Page, bounds: Region, found: Mapping[str, Sequence[Ring]], lines: Lines,
) -> list[Region]:
    """Рамки планов слева направо; [] — рамку делить не по чему."""
    spans: list[tuple[float, float]] = []
    for ring in (ring for group in found.values() for ring in group):
        across = [(pymupdf.Point(point) * page.rotation_matrix).x
                  for point in ((ring.x, ring.y), *axis_ends(ring, lines))]
        spans.append((min(across)-ring.radius, max(across)+ring.radius))
    spans.sort()
    left, top, right, bottom = bounds
    edges = [left]
    reach = spans[0][1] if spans else 0.
    for start, end in spans:
        if start > reach:
            edges.append(round((reach+start)/2/page.rect.width, 6))
        reach = max(reach, end)
    if len(edges) == 1:
        return []
    parts = [(a, top, b, bottom) for a, b in pairwise([*edges, right])]
    return parts if all(view_kind(page, _window(page, part)) for part in parts) else []


def _window(page: pymupdf.Page, bounds: Region) -> tuple[float, float, float, float]:
    width, height = page.rect.width, page.rect.height
    rect = pymupdf.Rect(bounds[0]*width, bounds[1]*height, bounds[2]*width, bounds[3]*height)
    clip = rect * page.derotation_matrix
    return clip.x0, clip.y0, clip.x1, clip.y1
