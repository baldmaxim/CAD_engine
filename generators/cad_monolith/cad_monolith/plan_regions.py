"""Вход диагностики видов: прямоугольники в долях визуальной страницы, без масштаба."""

import json
from collections.abc import Sequence
from pathlib import Path

from cad_monolith.errors import MonolithError

Region = tuple[float, float, float, float]
SCHEMA = "cad_monolith.plan_regions.v1"
MAX_BYTES = 1 << 20
# Предел контракта портала на число видов листа.
MAX_REGIONS = 64


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"повтор ключа {key!r}")
        result[key] = value
    return result


def _rect(raw: object) -> Region:
    if not isinstance(raw, list) or len(raw) != 4:
        raise ValueError("ожидался прямоугольник [x0,y0,x1,y1]")
    coords: list[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int | float) or not 0 <= v <= 1:
            raise ValueError("координата должна быть числом от 0 до 1")
        coords.append(float(v))
    x0, y0, x1, y1 = coords
    if x0 >= x1 or y0 >= y1:
        raise ValueError("требуются x0 < x1 и y0 < y1")
    return x0, y0, x1, y1


def load_plan_regions(path: Path, pages: Sequence[int]) -> dict[int, list[Region]]:
    try:
        with path.open("rb") as f:
            blob = f.read(MAX_BYTES + 1)
        if len(blob) > MAX_BYTES:
            raise ValueError(f"файл больше {MAX_BYTES} байт")
        raw: object = json.loads(blob.decode("utf-8"), object_pairs_hook=_unique)
        if not isinstance(raw, dict) or set(raw) != {"schema", "pages"} or raw["schema"] != SCHEMA:
            raise ValueError(f"ожидался объект {SCHEMA} с полем pages")
        data = raw["pages"]
        if not pages or min(pages) < 1:
            raise ValueError("нужны номера страниц с единицы")
        if not isinstance(data, dict) or set(data) != {str(n) for n in pages}:
            raise ValueError("набор страниц должен точно совпадать с --pages")
        result: dict[int, list[Region]] = {}
        for key, regions in data.items():
            if not isinstance(regions, list) or not 1 <= len(regions) <= MAX_REGIONS:
                raise ValueError(f"страница {key}: требуется от 1 до 64 прямоугольников")
            result[int(key)] = [_rect(region) for region in regions]
        return result
    except (OSError, ValueError, RecursionError) as exc:
        raise MonolithError("bad_plan_regions", f"--plan-regions: {exc}") from exc
