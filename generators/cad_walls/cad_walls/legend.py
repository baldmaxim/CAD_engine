"""Материал стен из условных обозначений листа: текстовый слой PDF, без OCR и растра.

Строки легенды («Внутренние не несущие стены из … блоков 100 мм») читаются из текстового слоя
страницы, материал определяется по ключевым словам, толщина — по «NNN мм». Результат — подсказка
материала для конструкций: проверяемая запись с цитатой строки и её координатами в точках PDF,
а не решение. Конструкции не меняются; сопоставление детерминировано.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from typing import Literal, Protocol, cast

import pymupdf

from cad_walls.constructions import Construction
from cad_walls.errors import WallsError

Bbox = tuple[float, float, float, float]
Matrix = tuple[float, float, float, float, float, float]
HintStatus = Literal["matched", "not_in_legend", "conflict", "no_legend"]

MAX_EVIDENCE_CHARS = 200
BBOX_LEN = 4
MIN_THICKNESS_MM = 40
MAX_THICKNESS_MM = 700
# Окно легенды под заголовком: доли размеров страницы (вертикаль вниз, ширина вправо от заголовка).
BLOCK_HEIGHT_RATIO = 0.5
BLOCK_WIDTH_RATIO = 0.45
BLOCK_LEFT_MARGIN_PT = 30.0
# Сдвиг границ окна: строка попадает в него, если её верх не выше низа заголовка минус допуск.
BLOCK_TOP_TOL_PT = 3.0

_HEADING = re.compile(r"условн\w*\s+обозначен")
_THICKNESS = re.compile(r"(?<!\d)(\d{2,3})\s*мм")
# «100/200/250мм» — одна строка на несколько толщин (v1.36); «390/190/188 мм» — размеры блока
_THICKNESS_LIST = re.compile(r"(?<!\d)(\d{2,3}(?:\s*/\s*\d{2,3})+)\s*мм")
_THICKNESS_WORD = re.compile(r"толщин\w*\W*$")
_SIZE_WORD = re.compile(r"размер|габарит")
_WALL_WORD = re.compile(r"стен|перегород|кладк")

# Порядок важен: более специфичные ключевые слова раньше общих.
_MATERIALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gypsum_tongue_groove", re.compile(r"гипсов\w*\s+блок|пазогреб|\bпгп\b")),
    ("expanded_clay_block", re.compile(r"керамзит")),
    ("ceramic_block", re.compile(r"керамическ\w*\s+(?:камн|блок)|поризован")),
    ("aerated_concrete", re.compile(r"газобетон|газоблок|ячеист")),
    ("silicate_block", re.compile(r"силикатн")),
)
_BRICK = re.compile(r"кирпич")
_BRICK_HOLLOW = re.compile(r"пустотел|щелев")
_BRICK_SOLID = re.compile(r"полнотел")
_MONOLITH = re.compile(r"монолит|железобетон")
# О чём строка монолита: о стенах — если не назван только другой элемент («Колонны монолитные») и
# это не слой на стене («Утеплитель монолитных стен»)
_WALL_ELEMENT = re.compile(r"стен|перегород|пилон|диафрагм")
_OTHER_ELEMENT = re.compile(r"колонн|плит|перекрыт|балк|балок|ригел|фундамент|лестни|перемыч")
_WALL_COVER = re.compile(r"^\W*(?:утепл|изоляц|гидроизол|отделк|штукатур|облицов)")
MONOLITH_CODE = "monolith_concrete"
BASIS_LEGEND = "legend"
BASIS_KIND = "kind"

# Образец монолита в легенде (v1.36): окно слева от подписи, доли точки PDF и предел «белого».
SWATCH_WIDTH_PT = 75.0
SWATCH_ROW_PAD_PT = 8.0
SWATCH_EDGE_TOL_PT = 3.0
SWATCH_MIN_FILL_PT2 = 60.0
SWATCH_WHITE = 0.97
SWATCH_ROW_OVERLAP = 0.3
SWATCH_MAX_DIAGONALS = 1
SWATCH_MIN_STROKE_PT = 1.0
SWATCH_DIAGONAL_MIN_DEG = 5.0
# Плашка номера строки: чёрная и почти квадратная либо с текстом внутри — не образец.
PLATE_BLACK = 0.1
PLATE_MAX_ASPECT = 1.5
# Перенос строки легенды: просвет до строки выше, доля высоты строки.
WRAP_MAX_GAP = 0.5


@dataclass(frozen=True)
class Evidence:
    """Цитата строки легенды: текст (до 200 знаков), страница и рамка в точках PDF."""

    text: str
    page_index: int
    bbox: Bbox

    def to_json(self) -> dict[str, object]:
        return {
            "text": self.text,
            "page_index": self.page_index,
            "bbox": [round(v, 1) for v in self.bbox],
        }


@dataclass(frozen=True)
class LegendLine:
    """Строка текстового слоя (возможно, склеенная из двух) с рамкой."""

    text: str
    page_index: int
    bbox: Bbox
    block: int = -1

    def evidence(self) -> Evidence:
        return Evidence(self.text[:MAX_EVIDENCE_CHARS], self.page_index, self.bbox)


@dataclass(frozen=True)
class LegendEntry:
    code: str
    thickness_mm: int | None
    evidence: Evidence

    def to_json(self) -> dict[str, object]:
        return {
            "code": self.code,
            "thickness_mm": self.thickness_mm,
            "evidence": self.evidence.to_json(),
        }


@dataclass(frozen=True)
class Legend:
    """Материалы стен из легенды листа."""

    masonry: dict[int, LegendEntry] = field(default_factory=dict)
    monolith: LegendEntry | None = None
    conflicts: dict[int, list[LegendEntry]] = field(default_factory=dict)
    unparsed: list[LegendLine] = field(default_factory=list)
    heading_found: bool = False
    # образцы монолита стен — сплошная небелая заливка: диагональ на листе не бетон (v1.36)
    monolith_solid_fill: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.masonry and not self.conflicts and self.monolith is None

    def mentions_brick(self) -> bool:
        """В легенде есть кирпичная кладка (в т. ч. без уточнения пустотелый/полнотелый)."""
        entries = [*self.masonry.values(), *(e for es in self.conflicts.values() for e in es)]
        return any(e.code.startswith("brick") for e in entries) or any(
            _BRICK.search(_norm(line.text)) for line in self.unparsed
        )

    def masonry_thicknesses(self) -> tuple[float, ...]:
        """Толщины кладки из легенды, мм (включая спорные по материалу); легенды нет — пусто."""
        return tuple(float(t) for t in sorted({*self.masonry, *self.conflicts}))

    def to_json(self) -> dict[str, object]:
        return {
            "heading_found": self.heading_found,
            "masonry": {str(t): e.to_json() for t, e in sorted(self.masonry.items())},
            "monolith": None if self.monolith is None else self.monolith.to_json(),
            "conflicts": {
                str(t): [e.to_json() for e in entries]
                for t, entries in sorted(self.conflicts.items())
            },
            # поле есть только у листов, где образец монолита — сплошная заливка (v1.36)
            **({"monolith_solid_fill": True} if self.monolith_solid_fill else {}),
            "unparsed": [
                {"text": u.text[:MAX_EVIDENCE_CHARS], "bbox": [round(v, 1) for v in u.bbox]}
                for u in self.unparsed
            ],
        }


@dataclass(frozen=True)
class MaterialHint:
    """Подсказка материала конструкции из легенды.

    `basis` — на чём стоит значение: `legend` (строка легенды, в JSON не выводится) или `kind`
    (вид конструкции: монолит по слою DXF, строки о монолите в легенде нет).
    """

    value: str | None
    source: str
    status: HintStatus
    evidence: list[Evidence]
    basis: str = BASIS_LEGEND

    def to_json(self) -> dict[str, object]:
        out: dict[str, object] = {
            "value": self.value,
            "source": self.source,
            "status": self.status,
            "evidence": [e.to_json() for e in self.evidence],
        }
        if self.basis != BASIS_LEGEND:
            out["basis"] = self.basis
        return out


def _norm(text: str) -> str:
    return text.lower().replace("ё", "е")


def _classify(text: str) -> tuple[str | None, bool]:
    """Код материала и признак «кирпич без уточнения». Нет ключевого слова — (None, False)."""
    low = _norm(text)
    for code, pattern in _MATERIALS:
        if pattern.search(low):
            return code, False
    if _BRICK.search(low):
        if _BRICK_HOLLOW.search(low):
            return "brick_hollow", False
        if _BRICK_SOLID.search(low):
            return "brick_solid", False
        return None, True
    if _MONOLITH.search(low):
        return MONOLITH_CODE, False
    return None, False


def _thickness(text: str) -> int | None:
    match = _THICKNESS.search(_norm(text))
    if match is None:
        return None
    value = int(match.group(1))
    return value if MIN_THICKNESS_MM <= value <= MAX_THICKNESS_MM else None


def _thicknesses(text: str) -> tuple[int, ...]:
    """Все толщины строки, мм: «100/200/250мм» — три; одиночная — как `_thickness`.

    Числа через дробь бывают и размерами блока. Толщины — по слову «толщиной» перед ними либо по
    возрастанию, если в строке нет слова «размер» и второй величины в мм (тогда толщина названа
    отдельно). Размеры начинают с длины блока, ряд не возрастает: толщина — как у одиночной.
    """
    low = _norm(text)
    single = _thickness(text)
    one = () if single is None else (single,)
    match = _THICKNESS_LIST.search(low)
    if match is None:
        return one
    values = [int(v) for v in re.findall(r"\d+", match.group(1))]
    if not all(MIN_THICKNESS_MM <= v <= MAX_THICKNESS_MM for v in values):
        return one
    if _THICKNESS_WORD.search(low[: match.start()]):
        return tuple(dict.fromkeys(values))
    ascending = all(a < b for a, b in pairwise(values))
    if not ascending or _SIZE_WORD.search(low) or len(_THICKNESS.findall(low)) > 1:
        return one
    return tuple(values)


def _has_material(text: str) -> bool:
    code, ambiguous = _classify(text)
    return code is not None or ambiguous


def _is_complete(text: str) -> bool:
    """Строка законченная: код материала с толщиной либо монолит (ему толщина не нужна).

    «Кирпич без уточнения» незаконченный: уточнение может стоять в соседней строке блока.
    """
    code, _ = _classify(text)
    if code == MONOLITH_CODE:
        return True
    return code is not None and _thickness(text) is not None


def _union(a: Bbox, b: Bbox) -> Bbox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


class _Rect(Protocol):
    width: float
    height: float


class _Page(Protocol):
    rect: _Rect
    rotation_matrix: Iterable[float]

    def get_text(self, option: str, /) -> dict[str, object]: ...

    def get_drawings(self) -> list[dict[str, object]]: ...


class _PdfDoc(Protocol):
    page_count: int

    def __getitem__(self, index: int, /) -> _Page: ...

    def close(self) -> None: ...


# Аннотации PyMuPDF неполны: типизированная граница, дальше код работает с Protocol.
_open_pdf = cast(Callable[[str], _PdfDoc], pymupdf.open)


def _dicts(value: object) -> list[dict[str, object]]:
    """Элементы-словари списка; прочее (в том числе не список) отбрасывается."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _number(value: object, default: float = 0.0) -> float:
    return float(value) if isinstance(value, int | float) else default


def _read_page(pdf_path: Path, page_index: int) -> tuple[list[LegendLine], float, float]:
    """Строки текстового слоя страницы в порядке чтения и размер страницы в точках."""
    try:
        doc = _open_pdf(str(pdf_path))
    except (OSError, RuntimeError, ValueError) as exc:
        raise WallsError("pdf_unreadable", f"PDF не открывается: {exc}") from exc
    try:
        if not 0 <= page_index < doc.page_count:
            raise WallsError("bad_page", f"в PDF нет страницы с индексом {page_index}")
        page = doc[page_index]
        data = page.get_text("dict")
        width, height = float(page.rect.width), float(page.rect.height)
    finally:
        doc.close()
    out: list[LegendLine] = []
    for block in _dicts(data.get("blocks")):
        if block.get("type") != 0:
            continue
        number = round(_number(block.get("number"), -1))
        for line in _dicts(block.get("lines")):
            spans = _dicts(line.get("spans"))
            text = " ".join("".join(str(span.get("text", "")) for span in spans).split())
            box = line.get("bbox")
            if not text or not isinstance(box, list | tuple) or len(box) != BBOX_LEN:
                continue
            x0, y0, x1, y1 = (_number(v) for v in box)
            out.append(LegendLine(text, page_index, (x0, y0, x1, y1), number))
    return out, width, height


def read_lines(pdf_path: Path, page_index: int) -> list[LegendLine]:
    """Строки текстового слоя страницы в порядке чтения: блок, затем строка внутри блока."""
    return _read_page(pdf_path, page_index)[0]


def _merge_broken(lines: Sequence[LegendLine]) -> list[LegendLine]:
    """Склеивает соседние строки одного блока, если лишь вместе они дают материал и толщину."""
    out: list[LegendLine] = []
    i = 0
    while i < len(lines):
        a = lines[i]
        b = lines[i + 1] if i + 1 < len(lines) else None
        if (
            b is not None
            and a.block == b.block
            and not _is_complete(a.text)
            and not _is_complete(b.text)
        ):
            joined = f"{a.text} {b.text}"
            if _is_complete(joined):
                out.append(LegendLine(joined, a.page_index, _union(a.bbox, b.bbox), a.block))
                i += 2
                continue
        out.append(a)
        i += 1
    return out


def _headings(lines: Iterable[LegendLine]) -> list[LegendLine]:
    return [ln for ln in lines if _HEADING.search(_norm(ln.text))]


def _in_block(line: LegendLine, heading: LegendLine, width: float, height: float) -> bool:
    left = heading.bbox[0] - BLOCK_LEFT_MARGIN_PT
    right = heading.bbox[0] + width * BLOCK_WIDTH_RATIO
    top = heading.bbox[3] - BLOCK_TOP_TOL_PT
    bottom = heading.bbox[3] + height * BLOCK_HEIGHT_RATIO
    return line.bbox[0] >= left and line.bbox[0] <= right and top <= line.bbox[1] <= bottom


def _reading_order(lines: Iterable[LegendLine]) -> list[LegendLine]:
    return sorted(lines, key=lambda ln: (round(ln.bbox[1], 1), round(ln.bbox[0], 1), ln.text))


def _material_lines(lines: Sequence[LegendLine]) -> list[LegendLine]:
    return [ln for ln in lines if _has_material(ln.text)]


def _collect(candidates: Sequence[LegendLine], heading_found: bool) -> Legend:
    masonry_all: dict[int, dict[str, LegendEntry]] = {}
    monolith: LegendEntry | None = None
    unparsed: list[LegendLine] = []
    for ln in _reading_order(candidates):
        code, _ = _classify(ln.text)
        thicknesses = _thicknesses(ln.text)
        if code is None:
            unparsed.append(ln)
        elif code == MONOLITH_CODE:
            if monolith is None:
                monolith = LegendEntry(code, _thickness(ln.text), ln.evidence())
        elif not thicknesses:
            unparsed.append(ln)
        else:
            for thickness in thicknesses:
                masonry_all.setdefault(thickness, {}).setdefault(
                    code, LegendEntry(code, thickness, ln.evidence())
                )
    masonry: dict[int, LegendEntry] = {}
    conflicts: dict[int, list[LegendEntry]] = {}
    for thickness in sorted(masonry_all):
        entries = list(masonry_all[thickness].values())
        if len(entries) == 1:
            masonry[thickness] = entries[0]
        else:
            conflicts[thickness] = entries
    return Legend(masonry, monolith, conflicts, unparsed, heading_found)


def _legend_rows(
    lines: Sequence[LegendLine], page_width: float, page_height: float
) -> tuple[list[LegendLine], bool]:
    """Строки с материалом под заголовком легенды (их нет — строки листа о стенах) и есть ли он."""
    heading_lines = _headings(lines)
    if heading_lines:
        in_block = [
            ln
            for ln in lines
            if any(_in_block(ln, h, page_width, page_height) for h in heading_lines)
        ]
        block_lines = _material_lines(_merge_broken(in_block))
        if block_lines:
            return block_lines, True
    page_lines = [
        ln for ln in _material_lines(_merge_broken(lines)) if _WALL_WORD.search(_norm(ln.text))
    ]
    return page_lines, bool(heading_lines)


def parse_legend(lines: Sequence[LegendLine], page_width: float, page_height: float) -> Legend:
    """Легенда по строкам страницы (чистая функция, без чтения файла)."""
    return _collect(*_legend_rows(lines, page_width, page_height))


def _middle(box: Bbox) -> float:
    return (box[1] + box[3]) / 2


def _continues(above: LegendLine, line: LegendLine) -> bool:
    """Строка — перенос строки выше: тот же блок, сразу под ней, со строчной буквы или скобки.

    Названы свой элемент («стены …») или другой материал — это следующая строка легенды.
    """
    low = _norm(line.text)
    own, before = _classify(line.text)[0], _classify(above.text)[0]
    return (
        line.block == above.block
        and (line.text[0].islower() or line.text[0] == "(")
        and not (_WALL_ELEMENT.match(low) or _OTHER_ELEMENT.match(low))
        and (own is None or before is None or own == before)
        and above.bbox[1] < line.bbox[1]
        and line.bbox[1] - above.bbox[3] <= WRAP_MAX_GAP * (line.bbox[3] - line.bbox[1])
    )


def _unwrap(lines: Sequence[LegendLine]) -> list[LegendLine]:
    """Строки с переносами целиком: «Стены из монолитного» + «железобетона» — одна строка."""
    out: list[LegendLine] = []
    for ln in lines:
        if out and _continues(out[-1], ln):
            above = out[-1]
            out[-1] = replace(
                above, text=f"{above.text} {ln.text}", bbox=_union(above.bbox, ln.bbox)
            )
        else:
            out.append(ln)
    return out


def _monolith_wall_rows(
    lines: Sequence[LegendLine], page_width: float, page_height: float
) -> list[LegendLine]:
    """Строки легенды о монолите стен; строка без названного элемента относится и к стенам."""
    rows, _ = _legend_rows(_unwrap(lines), page_width, page_height)
    out: list[LegendLine] = []
    for ln in rows:
        low = _norm(ln.text)
        walls = _WALL_ELEMENT.search(low) or not _OTHER_ELEMENT.search(low)
        if _classify(ln.text)[0] == MONOLITH_CODE and walls and not _WALL_COVER.search(low):
            out.append(ln)
    return out


def _shown_point(x: float, y: float, turn: Matrix) -> tuple[float, float]:
    """Точка неповёрнутой страницы -> система отображаемой страницы (с учётом /Rotate)."""
    a, b, c, d, e, f = turn
    return a * x + c * y + e, b * x + d * y + f


def _shown_box(box: Bbox, turn: Matrix) -> Bbox:
    (xa, ya), (xb, yb) = _shown_point(box[0], box[1], turn), _shown_point(box[2], box[3], turn)
    return (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))


def _drawing_box(drawing: dict[str, object], turn: Matrix) -> Bbox:
    rect = drawing.get("rect")
    x0, y0, x1, y1 = (float(getattr(rect, k, 0.0)) for k in ("x0", "y0", "x1", "y1"))
    return _shown_box((x0, y0, x1, y1), turn)


def _solid_swatch(
    drawings: Sequence[dict[str, object]], turn: Matrix, row: Bbox, lines: Sequence[LegendLine]
) -> bool:
    """Образец слева от строки — сплошная небелая заливка без диагональной штриховки.

    Образца нет, он белый или заштрихован — False: смысл штриховки листа остаётся прежним. Все
    рамки — на отображаемой странице. В плотной легенде рядом стоит образец соседней строки:
    заливка принадлежит ближайшей строке `lines`, штрихи считаются до середины шага строк.
    """
    window = (
        row[0] - SWATCH_WIDTH_PT - SWATCH_EDGE_TOL_PT,
        row[1] - SWATCH_ROW_PAD_PT,
        row[0] + 1.0 + SWATCH_EDGE_TOL_PT,
        row[3] + SWATCH_ROW_PAD_PT,
    )
    others = [ln.bbox for ln in lines if not row[1] <= _middle(ln.bbox) <= row[3]]
    found: tuple[float, float] | None = None  # площадь и середина самой крупной заливки строки
    for d in drawings:
        fill = d.get("fill")
        if d.get("type") not in ("f", "fs") or not isinstance(fill, list | tuple) or not fill:
            continue
        level = max(_number(v) for v in fill)
        x0, y0, x1, y1 = box = _drawing_box(d, turn)
        area, middle = (x1 - x0) * (y1 - y0), _middle(box)
        if (
            level < SWATCH_WHITE
            and window[0] <= x0
            and x1 <= window[2]
            and window[1] <= y0
            and y1 <= window[3]
            and area >= SWATCH_MIN_FILL_PT2
            and min(y1, row[3]) - max(y0, row[1]) >= SWATCH_ROW_OVERLAP * (y1 - y0)
            and not _is_plate(box, level, lines)
            and all(
                abs(_middle(o) - middle) > abs(_middle(row) - middle)
                for o in others
                if x1 - 1.0 <= o[0] <= x1 + SWATCH_WIDTH_PT
            )
            and (found is None or area > found[0])
        ):
            found = (area, middle)
    if found is None:
        return False
    near = [o for o in others if window[0] <= o[0] <= row[2]]
    half = min((abs(_middle(o) - _middle(row)) for o in near), default=math.inf) / 2
    band = (
        window[0],
        max(window[1], found[1] - half),
        window[2],
        min(window[3], found[1] + half),
    )
    # штриховка бывает одним путём, вышедшим за образец (обрезан маской), и залитыми полосками:
    # считаем наклонные отрезки любых путей в полосе
    diagonals = sum(_diagonals(d.get("items"), turn, band) for d in drawings)
    return diagonals <= SWATCH_MAX_DIAGONALS


def _is_plate(box: Bbox, level: float, lines: Sequence[LegendLine]) -> bool:
    """Плашка номера строки, а не образец: с текстом внутри либо чёрная почти квадратная."""
    x0, y0, x1, y1 = box
    if any(
        x0 <= (ln.bbox[0] + ln.bbox[2]) / 2 <= x1 and y0 <= _middle(ln.bbox) <= y1 for ln in lines
    ):
        return True
    width, height = x1 - x0, y1 - y0
    return level <= PLATE_BLACK and max(width, height) < PLATE_MAX_ASPECT * min(width, height)


def _diagonals(items: object, turn: Matrix, band: Bbox) -> int:
    """Число наклонных отрезков пути (не вдоль рамки образца) с серединой в полосе."""
    count = 0
    for item in items if isinstance(items, list) else []:
        if not item or item[0] != "l":
            continue
        xa, ya = _shown_point(float(item[1].x), float(item[1].y), turn)
        xb, yb = _shown_point(float(item[2].x), float(item[2].y), turn)
        dx, dy = xb - xa, yb - ya
        if not (band[0] <= xa + dx / 2 <= band[2] and band[1] <= ya + dy / 2 <= band[3]):
            continue
        angle = math.degrees(math.atan2(abs(dy), abs(dx)))
        if (
            math.hypot(dx, dy) >= SWATCH_MIN_STROKE_PT
            and SWATCH_DIAGONAL_MIN_DEG <= angle <= 90.0 - SWATCH_DIAGONAL_MIN_DEG
        ):
            count += 1
    return count


def _read_drawings(pdf_path: Path, page_index: int) -> tuple[list[dict[str, object]], Matrix]:
    """Векторная графика страницы и матрица её поворота; страница уже проверена чтением текста.

    Текст и графику PyMuPDF отдаёт без /Rotate — на отображаемую страницу их переводит матрица.
    """
    doc = _open_pdf(str(pdf_path))
    try:
        page = doc[page_index]
        a, b, c, d, e, f = (float(v) for v in page.rotation_matrix)
        return _dicts(page.get_drawings()), (a, b, c, d, e, f)
    finally:
        doc.close()


def read_legend(pdf_path: Path, page_index: int) -> Legend:
    """Легенда страницы: материалы стен, монолит и вид его образцов по векторам PDF."""
    lines, width, height = _read_page(pdf_path, page_index)
    legend = parse_legend(lines, width, height)
    if legend.monolith is None:
        return legend
    drawings, turn = _read_drawings(pdf_path, page_index)
    shown = [replace(ln, bbox=_shown_box(ln.bbox, turn)) for ln in lines]
    rows = _monolith_wall_rows(shown, width, height)
    solid = bool(rows) and all(_solid_swatch(drawings, turn, r.bbox, shown) for r in rows)
    return replace(legend, monolith_solid_fill=solid)


def _entries_for_thickness(legend: Legend, thickness: int) -> tuple[HintStatus, list[LegendEntry]]:
    if thickness in legend.conflicts:
        return "conflict", legend.conflicts[thickness]
    if thickness in legend.masonry:
        return "matched", [legend.masonry[thickness]]
    return "not_in_legend", []


def _nearest_thickness(legend: Legend, measured: float, tol: float) -> int | None:
    known = sorted({*legend.masonry, *legend.conflicts})
    near = [t for t in known if abs(t - measured) <= tol]
    return min(near, key=lambda t: (abs(t - measured), t)) if near else None


def _masonry_hint(c: Construction, legend: Legend, tol: float) -> MaterialHint:
    if c.thickness_nominal is not None:
        thickness: int | None = round(c.thickness_nominal)
    else:
        thickness = _nearest_thickness(legend, c.thickness_measured, tol)
    if thickness is None:
        return MaterialHint(None, "legend", "not_in_legend", [])
    status, entries = _entries_for_thickness(legend, thickness)
    value = entries[0].code if status == "matched" else None
    return MaterialHint(value, "legend", status, [e.evidence for e in entries])


def material_hints(
    constructions: Sequence[Construction], legend: Legend, tolerance_mm: float
) -> dict[str, MaterialHint]:
    """Подсказки материала по id конструкции: кладка — по толщине из легенды, монолит — по виду.

    Монолит (`monolith_*`) — всегда `monolith_concrete`: вид конструкции уже задан слоем DXF.
    Строка легенды о монолите — подтверждение (цитата в `evidence`); без неё `basis: "kind"` и
    пустое `evidence`. Другие виды (каркасные перегородки) подсказки не получают. Конструкции не
    меняются.
    """
    out: dict[str, MaterialHint] = {}
    for c in sorted(constructions, key=lambda item: item.id):
        if c.kind == "masonry":
            hint = (
                MaterialHint(None, "legend", "no_legend", [])
                if legend.is_empty
                else _masonry_hint(c, legend, tolerance_mm)
            )
        elif c.kind.startswith("monolith"):
            if legend.monolith is not None:
                hint = MaterialHint(
                    legend.monolith.code, "legend", "matched", [legend.monolith.evidence]
                )
            else:
                hint = MaterialHint(MONOLITH_CODE, "legend", "matched", [], BASIS_KIND)
        else:
            continue
        out[c.id] = hint
    return out


def hints_to_json(hints: dict[str, MaterialHint]) -> dict[str, object]:
    """JSON-представление подсказок в порядке id."""
    return {cid: hints[cid].to_json() for cid in sorted(hints)}
