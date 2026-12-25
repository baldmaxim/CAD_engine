"""Style samples taken from the legend of a sheet, without clicks of a human (ADR-0057, item 4: hatch classes before the outline).

A legend row («Стены из монолитного железобетона») has a swatch on its left. The centre of the swatch with the frame of the
swatch is a sample of style_samples.analyze. Rows are read only inside the block of the legend: under its heading or, without
a heading in the text, in a column of three and more swatches. The insulation row is a negative sample of masonry. Door
samples are taken from the plan itself: opening arcs with a leaf, every pen that draws at least three of them.

Vector data only: no model, no OCR, no raster. Physical sizes are used only for doors and only when mm_per_pt is given.

    python legend_samples.py --pdf sheet.pdf --page 2 --out out_dir [--mm-per-pt 35.2778] [--profile-id id]

Exit codes: 0 profile written; 1 bad input; 2 no profile, only legend.json with the reason in `refused`: legend_block_not_found,
monolith_not_in_legend, monolith_swatch_not_read. A profile of the operator switches off the choice of the built-in profile by
the fills of the sheet, so a profile without a measured monolith reads the walls worse than no profile at all.
"""
from __future__ import annotations
import argparse
import collections
import math
import re
import sys
from pathlib import Path
import pymupdf as fitz
import style_samples as ss

SCHEMA = 'cad_engine.legend_samples.v1'
MATERIALS = (
    ('monolith', re.compile(r'монолит|железобетон')),
    ('masonry', re.compile(r'газобетон|газоблок|ячеист|керамзит|кирпич|силикат|пазогреб|\bпгп\b|керамическ\w*\s+(?:камн|блок)|\bскц\b|пскц|полигран')),
)
INSULATION = re.compile(r'утепл(?!енн)|теплоизоляц|минерал\w*\s*ват|пеностек|пенополист')
SHAFT = re.compile(r'шахт')
# A material after these words is not the material of the wall: «с креплением к монолитным стенам», «по существующей монолитной плите»;
# one in the nominative is: «стена с облицовкой монолитная».
SUBORDINATE = re.compile(r'\b(?:с|со|к|ко|по|на|под|у|от|вдоль|между)\s+(?:\w+(?:ым|им|ой|ей|ом|ем|ому|ему|ых|их|ую|юю)\s+)?$')
NOMINATIVE = re.compile(r'\w*(?:ая|ые|ый|ое)\b')
# Rows about something done to a wall, not about a wall: read by the word that stands before the wall and its material.
NOT_A_WALL = re.compile(r'креплени|примыкани|отверсти|проем|\bниш|штукатурк|отделк|гидроизоляц|пароизоляц|окраск')
NOT_A_CONCRETE_WALL = re.compile(r'плит|перемычк|лестни|балк|ригел')
CLADDING = re.compile(r'облицовк')
WALL_WORD = re.compile(r'стен|перегород|кладк|плит|шахт|конструкц')
# «Плита»/«конструкция» с названием материала, но не стена: пол, засыпка, оборудование. Стеной такой образец не считается.
MASONRY_WORD = re.compile(r'стен|перегород|кладк')
FLOOR_WORD = re.compile(r'\bпол(?:а|у|ом|ы|ов)?\b|стяжк|засыпк|перекрыт|покрыт|кровл|фундамент|оборудован')
ROW_MAX_CHARS = 200
# Block of the legend: a window under its heading, shares of the page (the same window as in cad_walls/legend.py). A sheet
# without a heading in the text: a column of swatches of one size with the texts on one edge, at most this step apart.
HEADING = re.compile(r'условн\w*\s+обозначен')
BLOCK_LEFT_PT = 30.0
BLOCK_TOP_PT = 3.0
BLOCK_WIDTH_RATIO = .45
BLOCK_HEIGHT_RATIO = .5
COLUMN_MIN_SWATCHES = 3
COLUMN_MAX_STEP_PT = 60.0
# A line that continues the row above it: the same block of text, the same edge, a gap below this share of its height.
CONTINUATION_GAP = .6
# Swatch window: to the left of the row text; the swatch must overlap the row by this share of its height.
SWATCH_WIDTH_PT = 75.0
SWATCH_EDGE_TOL_PT = 3.0
SWATCH_MIN_AREA_PT2 = 60.0
SWATCH_MAX_AREA_PT2 = 4000.0
SWATCH_ROW_OVERLAP = .3
# Black fills are text plates, marks and arrows, not a material swatch.
SWATCH_BLACK = .05
# Doors: opening arc of a leaf, degrees and millimetres of the real door.
DOOR_SWEEP_DEG = (70.0, 100.0)
DOOR_RADIUS_MM = (500.0, 1300.0)
DOOR_SAMPLES = 5
DOOR_MIN_ARCS = 3
REFUSALS = {
    'legend_block_not_found': 'Блок условных обозначений на листе не найден',
    'monolith_not_in_legend': 'В условных обозначениях нет строки монолита',
    'monolith_swatch_not_read': 'Образец монолита в условных обозначениях не прочитан',
}


def _norm(text):
    return text.lower().replace('ё', 'е')


def _row_class(text):
    """Class of a legend row by its main word, or None: the first material that is not subordinate to another word."""
    low = _norm(text)
    if len(text) > ROW_MAX_CHARS or not (WALL_WORD.search(low) or INSULATION.search(low)):
        return None
    found = {}
    for name, pattern in MATERIALS:
        start = next((m.start() for m in pattern.finditer(low)
                      if NOMINATIVE.match(low, m.start()) or not SUBORDINATE.search(low, 0, m.start())), None)
        if start is not None:
            found[name] = start
    wall = MASONRY_WORD.search(low)
    head = min([*found.values(), *([wall.start()] if wall else [])], default=len(low))
    if INSULATION.search(low, 0, head):
        return 'insulation'
    if NOT_A_WALL.search(low, 0, head):
        return 'other'
    if CLADDING.search(low, 0, head):
        found.pop('monolith', None)  # «облицовка монолитных стен кирпичом» is brick
    if found:
        name = min(found, key=found.get)
        if name == 'monolith' and NOT_A_CONCRETE_WALL.search(low, 0, wall.start() if wall else len(low)):
            return 'other'
        return 'other' if FLOOR_WORD.search(low) and not wall else name
    if SHAFT.search(low):
        return 'shaft'
    return 'insulation' if INSULATION.search(low) else None


def _lines(page):
    """Rows of the text layer [(text, rects of the lines in displayed points)]: a line broken in two is one row."""
    rows = []
    for block in page.get_text('dict')['blocks']:
        above = None
        for line in block.get('lines', []):
            text = ' '.join(''.join(span['text'] for span in line['spans']).split())
            if not text:
                continue
            rect = fitz.Rect(line['bbox']) * page.rotation_matrix
            if (above is not None and abs(rect.x0 - above[1][-1].x0) <= SWATCH_EDGE_TOL_PT
                    and 0 < rect.y1 - above[1][-1].y1 and rect.y0 - above[1][-1].y1 <= CONTINUATION_GAP * rect.height
                    and (text[0].islower() or _row_class(text) is None)):
                above = (f'{above[0]} {text}', [*above[1], rect])
                rows[-1] = above
            else:
                above = (text, [rect])
                rows.append(above)
    return rows


def _block_rows(page, fills):
    """(rows [(class, text, rect, swatch)] of the legend, how its block is found) or ([], None) without a block."""
    lines = _lines(page)
    named = [(_row_class(text), text, rects) for text, rects in lines]
    edges = [rects[0].x0 for name, _, rects in named if name]
    rows = [(name, text, rects[0], next(filter(None, (_swatch(fills, rect) for rect in rects)), None))
            for name, text, rects in named if any(abs(rects[0].x0 - edge) <= SWATCH_EDGE_TOL_PT for edge in edges)]
    # A swatch belongs to one row, the nearest by height.
    owners = {}
    for number, (_, _, rect, swatch) in enumerate(rows):
        if swatch is not None:
            distance = abs(rect.y0 + rect.y1 - swatch.y0 - swatch.y1)
            owners[tuple(swatch)] = min(owners.get(tuple(swatch), (distance, number)), (distance, number))
    kept = {number for _, number in owners.values()}
    rows = [row if number in kept else (*row[:3], None) for number, row in enumerate(rows)]

    def column(row, among):
        """Rows of the same column of swatches: the edges of the swatch and of the text."""
        return [other for other in among if other[3] is not None and abs(other[2].x0 - row[2].x0) <= SWATCH_EDGE_TOL_PT
                and max(abs(other[3].x0 - row[3].x0), abs(other[3].x1 - row[3].x1)) <= SWATCH_EDGE_TOL_PT]

    headings = [rects[0] for text, rects in lines if HEADING.search(_norm(text))]

    def under_a_heading(rect):
        return any(h.x0 - BLOCK_LEFT_PT <= rect.x0 <= h.x0 + BLOCK_WIDTH_RATIO * page.rect.width
                   and h.y1 - BLOCK_TOP_PT <= rect.y0 <= h.y1 + BLOCK_HEIGHT_RATIO * page.rect.height for h in headings)

    inside = [row for row in rows if under_a_heading(row[2])]
    if any(row[0] and row[3] is not None for row in inside):
        # The window is wide enough to catch a note on the plan: with a column of swatches in it only its rows are taken.
        columns = [row[2].x0 for row in inside if row[3] is not None and len(column(row, inside)) > 1]
        return [row for row in inside if row[0] and (
            not columns or any(abs(row[2].x0 - x0) <= SWATCH_EDGE_TOL_PT for x0 in columns))], 'heading'
    for row in rows:
        if not row[0] or row[3] is None:
            continue
        ys = sorted(other[2].y0 for other in column(row, rows))
        near = [row[2].y0]
        for y in [y for y in ys if y > row[2].y0]:
            if y - near[-1] <= COLUMN_MAX_STEP_PT:
                near.append(y)
        for y in [y for y in reversed(ys) if y < row[2].y0]:
            if near[0] - y <= COLUMN_MAX_STEP_PT:
                near.insert(0, y)
        if len(near) >= COLUMN_MIN_SWATCHES:
            return [other for other in rows if other[0] and abs(other[2].x0 - row[2].x0) <= SWATCH_EDGE_TOL_PT
                    and near[0] - COLUMN_MAX_STEP_PT <= other[2].y0 <= near[-1] + COLUMN_MAX_STEP_PT], 'swatch_column'
    return [], None


def _swatch(fills, row):
    """The fill to the left of the row text that overlaps the row most, or None."""
    best = None
    for rect in fills:
        if rect.x0 < row.x0 - SWATCH_WIDTH_PT - SWATCH_EDGE_TOL_PT or rect.x1 > row.x0 + SWATCH_EDGE_TOL_PT:
            continue
        overlap = min(rect.y1, row.y1) - max(rect.y0, row.y0)
        if overlap >= SWATCH_ROW_OVERLAP * rect.height and (best is None or (overlap, rect.width) > best[0]):
            best = ((overlap, rect.width), rect)
    return best[1] if best else None


def _other_swatches(page, fills, rows):
    """Swatches of the legend that are not masonry: of the other classes and of rows the reader has no class for.

    A row without a class counts only when its swatch stands in the column of a known one (both edges)."""
    known = [fitz.Rect(row['swatch']) for row in rows if row['swatch']]
    masonry = [fitz.Rect(row['swatch']) for row in rows if row['swatch'] and row['class'] == 'masonry']

    def same_column(a, b):
        return max(abs(a.x0 - b.x0), abs(a.x1 - b.x1)) <= SWATCH_EDGE_TOL_PT

    lines = [fitz.Rect(line['bbox']) * page.rotation_matrix
             for block in page.get_text('dict')['blocks'] for line in block.get('lines', [])]
    found = []
    for swatch in filter(None, (_swatch(fills, line) for line in lines)):
        if (any(same_column(swatch, other) for other in known) and swatch not in found
                and not any((swatch.tl + swatch.br) / 2 in other for other in masonry)):
            found.append(swatch)
    return found


def _door_points(sheet, page, mm_per_pt):
    """Displayed points on door arcs of every pen that draws at least DOOR_MIN_ARCS doors: a sheet may have doors of two pens."""
    groups = collections.defaultdict(list)
    for arc in sheet.door_arcs() if mm_per_pt else ():
        sector = arc['sector']
        if (sector is not None and DOOR_SWEEP_DEG[0] <= math.degrees(sector[5]) <= DOOR_SWEEP_DEG[1]
                and DOOR_RADIUS_MM[0] <= sector[2] * mm_per_pt <= DOOR_RADIUS_MM[1]):
            groups[(arc['arc'], round(arc['pen'], 2))].append(arc)
    points = []
    for arcs in groups.values():
        arcs = [arc for arc in arcs if ss._door_leaf_pen(sheet, arc['sector']) is not None]
        if len(arcs) < DOOR_MIN_ARCS:
            continue
        step = max(1, len(arcs) // DOOR_SAMPLES)
        points += [fitz.Point(*arc['points'][len(arc['points']) // 2]) * page.rotation_matrix for arc in arcs[::step][:DOOR_SAMPLES]]
    return points


def collect(page, page_index, profile_id, mm_per_pt=None):
    """(samples or None, evidence): style_samples input made from the legend rows and the door arcs of the page."""
    fills = []
    for drawing in page.get_drawings():
        if drawing['type'] in ('f', 'fs') and drawing.get('fill'):
            rect = fitz.Rect(drawing['rect']) * page.rotation_matrix
            if max(drawing['fill']) <= SWATCH_BLACK:
                continue
            if SWATCH_MIN_AREA_PT2 <= rect.width * rect.height <= SWATCH_MAX_AREA_PT2:
                fills.append(rect)
    samples = []

    def add(name, point, swatch=None, negative=False):
        width, height = page.rect.width, page.rect.height
        frame = swatch and [min(max(v, 0), 1) for v in (swatch.x0 / width, swatch.y0 / height, swatch.x1 / width, swatch.y1 / height)]
        samples.append({'class': name, 'x': point.x / width, 'y': point.y / height,
                        **({'swatch': frame} if frame else {}), **({'negative': True} if negative else {})})

    found, block = _block_rows(page, fills)
    rows = [{'class': name, 'text': text, 'bbox': [round(v, 1) for v in row],
             'swatch': None if swatch is None else [round(v, 1) for v in swatch]} for name, text, row, swatch in found]
    evidence = {'schema': SCHEMA, 'page_index': page_index, 'block': block, 'rows': rows, 'door_samples': 0}
    monolith = [swatch for name, _, _, swatch in found if name == 'monolith']
    if not any(monolith):
        evidence['refused'] = ('legend_block_not_found' if block is None else
                               'monolith_swatch_not_read' if monolith else 'monolith_not_in_legend')
        return None, evidence
    for name, _, _, swatch in found:
        if swatch is not None and name != 'other':
            # Insulation is hatched with the gray of the masonry on many sheets: its pattern tells the two apart.
            add('masonry' if name == 'insulation' else name, (swatch.tl + swatch.br) / 2, swatch, name == 'insulation')
    sheet = ss.Sheet(page)
    # The same speckle at another row of the legend: a negative sample, so the profile does not call it masonry.
    speckles = ss.sample_speckles(sheet, [s for s in samples if s['class'] == 'masonry' and not s.get('negative')])
    insulation = [swatch for name, _, _, swatch in found if name == 'insulation' and swatch is not None]
    for swatch in _other_swatches(page, fills, rows) if speckles else []:
        point = (swatch.tl + swatch.br) / 2
        if ss.is_speckled(sheet, *(point * ~page.rotation_matrix), speckles, sheet.source_box(
                [swatch.x0 / page.rect.width, swatch.y0 / page.rect.height, swatch.x1 / page.rect.width, swatch.y1 / page.rect.height])):
            if swatch not in insulation:
                add('masonry', point, swatch, True)
            evidence.setdefault('speckle_conflicts', []).append([round(v, 1) for v in swatch])
    for point in _door_points(sheet, page, mm_per_pt):
        add('door', point)
        evidence['door_samples'] += 1
    return {'schema': ss.SAMPLES_SCHEMA, 'page_index': page_index, 'profile_id': profile_id, 'profile_version': 1,
            'title': 'Профиль по условным обозначениям листа', **({'mm_per_pt': mm_per_pt} if mm_per_pt else {}),
            'samples': samples}, evidence


def profile(page, page_index, profile_id, mm_per_pt=None):
    """(style_profile or None, preview, samples, evidence); a refusal names its reason in evidence['refused']."""
    samples, evidence = collect(page, page_index, profile_id, mm_per_pt)
    if samples is None:
        return None, None, None, evidence
    ss.validate_samples(samples)
    style, preview = ss.analyze(page, samples)
    if not preview['samples']['accepted']['monolith']:
        # The profile would keep the gray of the built-in one and call a slab or a room of that gray a wall.
        evidence['refused'] = 'monolith_swatch_not_read'
        style = None
    return style, preview, samples, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pdf', required=True)
    parser.add_argument('--page', type=int, required=True, help='page index from 0')
    parser.add_argument('--out', required=True)
    parser.add_argument('--mm-per-pt', type=float)
    parser.add_argument('--profile-id', default='legend')
    args = parser.parse_args(argv)
    out = Path(args.out)
    try:
        with fitz.open(args.pdf) as document:
            if not 0 <= args.page < document.page_count:
                raise ValueError(f'страницы {args.page} нет в PDF (страниц: {document.page_count}).')
            style, preview, samples, evidence = profile(document[args.page], args.page, args.profile_id, args.mm_per_pt)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Ошибка: {error}', file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    ss._dump(out / 'legend.json', evidence)
    if style is None:
        print(f'{REFUSALS[evidence["refused"]]}: профиль не записан.', file=sys.stderr)
        return 2
    ss._dump(out / 'samples.json', samples)
    ss._dump(out / 'preview.json', preview)
    ss._dump(out / 'style_profile.json', style)
    return 0


if __name__ == '__main__':
    sys.exit(main())
