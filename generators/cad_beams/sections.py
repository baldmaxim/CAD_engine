"""Подписи, ссылки на разрезы и высотные отметки текстового слоя. Масштаб не извлекаем."""

import itertools
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf._text_extraction import mult

LABEL = re.compile(
    r"(\d{2,4})(?:(?:\.{3}|…)(\d{2,4}))?\s*[xх×]\s*(\d{2,4})(?:\s*\([hн]\))?",
    re.IGNORECASE,
)
MARK = re.compile(r"(по)?\s*(\d{1,3})\s*\((\d{1,3})\)", re.IGNORECASE)
TITLE = re.compile(r"(?<!\S)(\d{1,3})\s*[-–—]\s*\1$")
LEVEL = re.compile(r"([+−-])(\d{1,3})[.,](\d{3})")


def dimensions(label):
    m = LABEL.fullmatch(str(label).strip())
    if m:
        lo, hi, h = m.groups()
        if 0 < int(lo) <= int(hi or lo) and int(h) > 0:
            return int(lo), int(hi or lo), int(h)


def words(page):
    if page.rotation not in (0, 90, 180, 270) or page.user_unit != 1:
        return []
    out = []
    locations = []

    def point(cm, tm):
        x, y = mult(tm, cm)[4:]
        x -= float(page.cropbox.left)
        y -= float(page.cropbox.bottom)
        w, h = float(page.cropbox.width), float(page.cropbox.height)
        return {0: (x, h - y), 90: (y, x), 180: (w - x, y), 270: (h - y, w - x)}[
            page.rotation
        ]

    def before(op, args, cm, tm):
        if op in (b"Tj", b"TJ"):
            locations.append(point(cm, tm))

    def visit(text, cm, tm, font, size):
        t = text.strip()
        if not t or len(t) > 300:
            return
        x, y = point(cm, tm)
        if x == 0 and y == 0 and locations:
            x, y = locations[-1]
        # Одна строка бывает склеена из нескольких названий. Координаты
        # отдельных надписей берём только из соответствующих операторов PDF.
        matches = list(re.finditer(r"(\d{1,3})\s*[-–—]\s*\1", t))
        if (
            matches
            and matches[-1].end() == len(t)
            and (len(matches) > 1 or matches[0].start() > 0)
            and all(
                not t[a.end() : b.start()].strip()
                for a, b in itertools.pairwise(matches)
            )
        ):
            same = [p for p in locations if abs(p[1] - y) < 18 and p[0] >= x - 1]
            if len(same) >= len(matches):
                for (u, v), m in zip(same[-len(matches) :], matches):
                    out.append((u, v, m.group()))
            return
        out.append((x, y, t))

    page.extract_text(visitor_text=visit, visitor_operand_before=before)
    return out


@dataclass(frozen=True)
class Cut:
    name: str
    size: tuple | None
    levels: frozenset
    pairs: tuple
    relative: bool
    numbers: frozenset
    span: tuple | None
    step: tuple | None

    def position(self, top, thickness, height):
        if height < thickness:
            return
        if not self.levels and self.relative:
            return top
        if not {top, top - thickness} <= self.levels:
            return
        highs = [
            z
            for z in self.levels
            if z >= top and z - height <= top - thickness and z - height in self.levels
        ]
        if len(highs) == 1:
            return highs[0]
        if (
            not highs
            and len(self.levels) == 2
            and len(self.pairs) == 1
            and thickness in self.pairs[0]
            and sum(self.pairs[0]) == height
        ):
            return top


def refs(tokens):
    return [
        (x, y, bool(m[1]), m[2], int(m[3]))
        for x, y, t in tokens
        if (m := MARK.fullmatch(t))
    ]


def headings(tokens):
    return [(x, y, m[1]) for x, y, t in tokens if (m := TITLE.fullmatch(t))]


def block(tokens, ref, plan, params):
    x, y, linked, num, _ = ref
    titles = headings(tokens)
    own = [q for q in titles if q[2] == num]
    if len(own) != 1:
        return
    tx, ty, _ = own[0]
    nearby = [
        t
        for a, b, t in tokens
        if ty < b <= ty + params["cut_height_pt"]
        and abs(a - tx) < params["cut_half_width_pt"]
        and not any(
            (abs(v - ty) < 18 and abs(u - a) <= abs(tx - a))
            or (v > ty + 18 and v <= b and abs(u - tx) < 170)
            for u, v, n in titles
            if n != num
        )
    ]
    sizes = [s for t in nearby if (s := dimensions(t))]
    if len(sizes) > 1:
        return
    levels = frozenset(
        (1 if m[1] == "+" else -1) * (1000 * int(m[2]) + int(m[3]))
        for t in nearby
        if (m := LEVEL.fullmatch(t))
    )
    pairs = tuple(
        tuple(map(int, t.split()))
        for t in nearby
        if re.fullmatch(r"\d{2,4}\s+\d{2,4}", t)
    )
    numbers = frozenset(int(t) for t in nearby if re.fullmatch(r"\d{2,4}", t))
    relative = any(re.search(r"отм\.?\s*верха плиты", t, re.IGNORECASE) for t in nearby)
    ends = [(a, b) for a, b, t in plan if t == ("по" if linked else "") + num]
    span = step = None
    if sizes:
        vertical = [(a, b) for a, b in ends if abs(a - x) < 8 and b > y]
        if len(vertical) == 1:
            a, b = vertical[0]
            labels = [
                (u, v)
                for u, v, t in plan
                if y < v < b
                and abs(u - x) < 90
                and dimensions(t) == sizes[0]
                and any(
                    w.lower() == "балка" and abs(l - u) < 30 and 0 < v - k < 25
                    for l, k, w in plan
                )
            ]
            if len(labels) == 1:
                span = ((x + a) / 2, y, b, *labels[0])
    elif not linked:
        across = [(a, b) for a, b in ends if a < x and abs(y - b) < 6]
        steps = [
            p
            for p in pairs
            if sum(p) in numbers
            and min(p) > 0
            and (
                len(pairs) == 1 or any(sum(p) in other for other in pairs if p != other)
            )
        ]
        if len(across) == len(steps) == 1:
            a, b = across[0]
            step = (*steps[0], a, x, (b + y) / 2)
    if sizes or step:
        return Cut(
            num,
            sizes[0] if sizes else None,
            levels,
            pairs,
            relative,
            numbers,
            span,
            step,
        )


def read(pdf, pages, params):
    doc = PdfReader(pdf)
    cache = {}

    def sheet(n):
        if n not in cache:
            cache[n] = words(doc.pages[n - 1]) if 0 < n <= len(doc.pages) else []
        return cache[n]

    # Ссылка задаёт номер разреза и печатный номер листа, а не индекс PDF.
    # Ищем строго одну пару в текущей ревизии, независимо от порядка страниц.
    return index({n: sheet(n) for n in sorted(set(pages))}, params)


def index(plans, params):
    targets = {}
    for n, plan in plans.items():
        names = {t[2] for t in headings(plan)}
        for ref in refs(plan):
            if not ref[2] and ref[3] in names:
                targets.setdefault(ref[3:], set()).add(n)
    output = {}
    for n, plan in plans.items():
        cuts = {}
        for ref in refs(plan):
            where = targets.get(ref[3:], set()) if ref[2] else {n}
            if len(where) != 1:
                continue
            key = next(iter(where))
            c = block(plans[key], ref, plan, params)
            if c:
                cuts[key, c.name] = c
        output[n] = list(cuts.values())
    return output
