"""Operator style profile from clicked samples on a sheet (ADR-0049, steps 3, 4, 6, 7).

Input  cad_engine.style_samples.v1: normalized clicks (displayed page, top-left origin) with a class.
Output cad_engine.style_profile.v1 (passes material_profiles.validate_operator_profile) and
cad_engine.style_preview.v1: what the profile finds on the whole sheet, rejected samples, warnings, field sources.

Vector data only (page.get_drawings()): no model, no OCR, no raster, no scale detection. Areas in m2 exist only when
the input carries mm_per_pt.

    python style_samples.py --pdf sheet.pdf --samples samples.json --out out_dir [--base-profile style_profile.json]

Exit codes: 0 profile written; 1 bad input; 2 no sample produced a signature (only preview.json is written).
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import sys
from pathlib import Path
import pymupdf as fitz
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree
import hatch_pattern
import masonry_speckle
import material_profiles as mp

SAMPLES_SCHEMA = 'cad_engine.style_samples.v1'
PREVIEW_SCHEMA = 'cad_engine.style_preview.v1'
CLASSES = ('monolith', 'shaft', 'masonry', 'door', 'insulation', 'glazing', 'dimension_tick')
UNSUPPORTED_CLASSES = ('insulation', 'glazing', 'dimension_tick')

# Search radius around a click, PDF points (about 2 mm on paper): a human click is not pixel-exact, but the
# radius must stay smaller than the gap between neighbouring hatch lines and door arcs.
SAMPLE_RADIUS_PT = 6.0
# Gray means max-min of colour components below this (same limit as the audit of ADR-0049).
GRAY_SPREAD_MAX = .012
# White underlays (>= this) are not a monolith/shaft candidate and are skipped when looking for the topmost fill.
WHITE_MIN = .98
# Engine tolerance of gray matching (pipeline.isgray); the same value is used for the preview.
GRAY_TOLERANCE = .018
# Hatch segment: a short straight line; a hatch is >= MASONRY_MIN_LINES parallel ones with the same colour and pen.
MASONRY_MAX_SEGMENT_PT = 60.0
MASONRY_MIN_LINES = 3
PARALLEL_TOLERANCE_DEG = 3.0
# Door pen limit = largest sample pen + margin (pt): sample pens are exact, the margin covers neighbouring leaves of
# the same sheet drawn with the same pen after rounding of the export.
DOOR_PEN_MARGIN_PT = .05
# Above this pen the sheet is not drawn with fine door leaves: stitching flags are not derived, a warning is raised.
DOOR_PEN_STITCH_LIMIT_PT = .4
# Arc made of loose segments (may come from different paths): short segments joined end to end, the turn at a node
# is at most ARC_NODE_TURN_MAX_DEG, the whole chain has at least ARC_MIN_POINTS points and turns by ARC_MIN_TURN_DEG.
ARC_SEGMENT_MAX_PT = 15.0
ARC_JOIN_TOLERANCE_PT = .15
ARC_NODE_TURN_MAX_DEG = 40.0
ARC_MIN_POINTS = 4
ARC_MIN_TURN_DEG = 45.0
# A click counts for a door when it is inside the opening sector: distance to the hinge (arc centre) <= r + radius
# of the click, angle within the arc range widened by DOOR_SECTOR_MARGIN_DEG on both sides.
DOOR_SECTOR_MARGIN_DEG = 10.0
# A leaf side of the sample door: a straight black stroke inside the opening sector, at least this share of the radius long.
DOOR_LEAF_MIN_SHARE = .5
BEZIER_STEPS = 8
# Faces of a wall: strokes on the outline of its white fill (tolerance), the share of the outline they must cover
# (the engine asks min_boundary_fraction 0.45) and the margin under the pen after rounding of the export.
FACE_TOLERANCE_PT = .05
FACE_MIN_SHARE = .45
FACE_PEN_MARGIN_PT = .005
# A white fill is a wall, not a mask of a floor or a room, up to this mean width (2 * area / perimeter): 700 mm at 1:100.
WALL_MAX_WIDTH_PT = 20.0
WALL_MIN_AREA_PT2 = 8.0
# Hatch signature of monolith (colour, pen, angle, pitch): a click needs at least MASONRY_MIN_LINES distinct lines.
HATCH_SAME_LINE_PT = .05
HATCH_MAX_SIGNATURES = 8
HATCH_COLOR_TOLERANCE = .018
HATCH_PEN_TOLERANCE = .03
HATCH_ANGLE_TOLERANCE_DEG = 3.0
HATCH_PITCH_TOLERANCE = .2
# Closed outline of a shaft drawn without fill: area limits, pt2.
OUTLINE_AREA_MIN_PT2 = 100.0
OUTLINE_AREA_MAX_PT2 = 40000.0
OUTLINE_CLOSE_TOLERANCE_PT = .5
# Background fill: bounding box over this share of the page is not counted in unclassified_fill_share.
BACKGROUND_PAGE_SHARE = .5

METHOD = {
    'sample_radius_pt': SAMPLE_RADIUS_PT, 'gray_spread_max': GRAY_SPREAD_MAX, 'white_min': WHITE_MIN,
    'gray_tolerance': GRAY_TOLERANCE, 'masonry_max_segment_pt': MASONRY_MAX_SEGMENT_PT,
    'masonry_min_lines': MASONRY_MIN_LINES, 'parallel_tolerance_deg': PARALLEL_TOLERANCE_DEG,
    'door_pen_margin_pt': DOOR_PEN_MARGIN_PT, 'hatch_same_line_pt': HATCH_SAME_LINE_PT,
    'door_pen_rule': 'max(sample pens) + door_pen_margin_pt, rounded to 3 digits',
    'door_pen_stitch_limit_pt': DOOR_PEN_STITCH_LIMIT_PT, 'door_black_strokes_only': True,
    'fill_pick': 'topmost non-white fill containing the click (paint order, nonzero or even-odd as drawn)',
    'area_method': 'abs(signed shoelace sum of the path subpaths) per fill, Bezier flattened in 8 steps; no union of overlaps',
    'unclassified_fill_share': 'area share of gray fills (not white, not background) outside monolith and shaft grays',
    'door_preview': 'strokes with curves and pen <= door_pen_max_width: candidates, not doors',
    'masonry_speckle': 'masonry sample without a gray hatch: dots (segments <= 1.25 pen) of one ink over the whole white '
                       'fill, at least 8 and half of the segments of this ink, no strokes of a hatch; the density is dots '
                       'per pt2; dropped when the same speckle fills a negative masonry sample',
    'masonry_hatch_samples': 'share of the hatch length in 12 directions of 15 deg and length per area, over the legend swatch '
                             'or the wall under the click; written when the profile needs it: thin faces, a negative masonry '
                             'sample of the same gray, or a black masonry hatch beside a gray one',
    'masonry_face_pen': 'walls of the plan (white fills up to 20 pt wide outside the swatches) with the pattern of the sample: '
                        'the widest black pen covering 0.45 of the outline, median over the walls by the length of the outline; '
                        'the thinnest of the samples minus 0.005; no wall found - no field',
    'legend_swatch': 'a sample with `swatch` (legend_samples) is measured on the whole swatch; a click only within the radius',
    'monolith_hatch': 'no fill at the click: segments <= masonry_max_segment_pt within sample_radius_pt, grouped by '
                      '(colour 3 digits, pen 3 digits), parallel within parallel_tolerance_deg; the group with most '
                      'distinct lines (perpendicular offset closer than hatch_same_line_pt is one line), at least '
                      'masonry_min_lines; any colour including black; angle = circular mean of the group, '
                      'pitch = median gap between neighbouring lines; otherwise no_fill_or_hatch_at_point',
    'hatch_signature_dedupe': 'colour per channel <= 0.018, pen +-0.03, angle +-3 deg modulo 180, pitch +-20%; '
                              'at most 8 signatures kept, extra ones are dropped with a warning',
    'hatch_preview': 'monolith.hatch_segments: segments <= masonry_max_segment_pt with colour, pen and angle of any '
                     'signature; the pitch of an individual segment is not checked',
    'shaft_outline_only': 'no fill at the click: smallest closed stroke contour (re/qu or ends closer than 0.5 pt) of area '
                          '100..40000 pt2 containing the click goes to outline_only_samples; the profile is not changed',
    'door_arc_stitch': 'black segments <= 15 pt from any paths are joined end to end (join 0.15 pt, turn at a node '
                       '<= 40 deg, >= 4 points, total turn >= 45 deg); node with a number of ends other than 2 stops the chain',
    'door_hit': 'arc: click within sample_radius_pt of the arc; sector: click within r + sample_radius_pt of the hinge '
                '(circle through start, middle and end of the arc) and inside the arc angle range widened by 10 deg '
                '(sector only for arcs turning >= 45 deg); the nearest arc wins',
    'door_stitch_segments': 'true when any accepted door arc is made of segments',
}


class Reject(Exception):
    def __init__(self, reason, detail=None):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def validate_samples(data, page_count=None):
    """Check a style_samples object; ValueError with a Russian message."""
    if not isinstance(data, dict):
        raise ValueError('Образцы: нужен объект.')
    allowed = {'schema', 'page_index', 'profile_id', 'profile_version', 'title', 'mm_per_pt', 'samples'}
    extra = set(data) - allowed
    if extra:
        raise ValueError(f'Образцы: лишние поля: {", ".join(sorted(extra))}.')
    if data.get('schema') != SAMPLES_SCHEMA:
        raise ValueError(f'Образцы: schema должна быть {SAMPLES_SCHEMA}.')
    index = data.get('page_index')
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError('Образцы: page_index — целое число от 0.')
    if page_count is not None and index >= page_count:
        raise ValueError(f'Образцы: страницы {index} нет в PDF (страниц: {page_count}).')
    ident = data.get('profile_id')
    if not isinstance(ident, str) or not mp._OPERATOR_ID.fullmatch(ident):
        raise ValueError('Образцы: profile_id — строка 1..64 из символов A-Z, a-z, 0-9, точки, подчёркивания и дефиса.')
    version = data.get('profile_version')
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError('Образцы: profile_version — целое число от 1.')
    if data.get('title') is not None and not isinstance(data['title'], str):
        raise ValueError('Образцы: title должен быть строкой.')
    scale = data.get('mm_per_pt')
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                              or not math.isfinite(scale) or scale <= 0):
        raise ValueError('Образцы: mm_per_pt — положительное число.')
    samples = data.get('samples')
    if not isinstance(samples, list) or not samples:
        raise ValueError('Образцы: samples — непустой список.')
    for number, sample in enumerate(samples):
        where = f'Образцы: образец {number}'
        if not isinstance(sample, dict) or not {'class', 'x', 'y'} <= set(sample) <= {'class', 'x', 'y', 'negative', 'swatch'}:
            raise ValueError(f'{where}: нужен объект с полями class, x, y и необязательными negative, swatch.')
        if sample['class'] not in CLASSES:
            raise ValueError(f'{where}: неизвестный класс {sample["class"]!r}.')
        for axis in ('x', 'y'):
            value = sample[axis]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f'{where}: {axis} — число от 0 до 1.')
        if not isinstance(sample.get('negative', False), bool):
            raise ValueError(f'{where}: negative должен быть булевым.')
        if 'swatch' in sample:
            frame = sample['swatch']
            if (not isinstance(frame, list) or len(frame) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in frame)
                    or not (frame[0] <= sample['x'] <= frame[2] and frame[1] <= sample['y'] <= frame[3])):
                raise ValueError(f'{where}: swatch — рамка образца легенды [x0, y0, x1, y1] от 0 до 1 вокруг точки.')


def _gray_of(color):
    """Mean gray of a colour tuple, or None when it is not gray."""
    if not color:
        return None
    if max(color) - min(color) >= GRAY_SPREAD_MAX:
        return None
    return sum(color) / len(color)


def _dedupe(values):
    result = []
    for value in sorted(values):
        if not mp.is_gray_in((value,), result, GRAY_TOLERANCE):
            result.append(round(value, 3))
    return result


def _flatten_curve(p1, p2, p3, p4):
    points = []
    for step in range(1, BEZIER_STEPS + 1):
        t = step / BEZIER_STEPS
        u = 1 - t
        points.append((u**3 * p1.x + 3 * u * u * t * p2.x + 3 * u * t * t * p3.x + t**3 * p4.x,
                       u**3 * p1.y + 3 * u * u * t * p2.y + 3 * u * t * t * p3.y + t**3 * p4.y))
    return points


def _subpaths_flagged(items):
    """[(points, closed)] subpaths of a drawing's items (source space); closed = re/qu or ends closer than 0.5 pt."""
    result = []
    current = []
    last = None

    def flush():
        if current:
            ends = math.hypot(current[0][0] - current[-1][0], current[0][1] - current[-1][1])
            result.append((current, len(current) >= 3 and ends <= OUTLINE_CLOSE_TOLERANCE_PT))

    for item in items:
        kind = item[0]
        if kind in ('re', 'qu'):
            flush()
            current = []
            last = None
            if kind == 're':
                r = item[1]
                result.append(([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)], True))
            else:
                q = item[1]
                result.append(([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)], True))
            continue
        start = item[1]
        if last is None or abs(last[0] - start.x) > 1e-6 or abs(last[1] - start.y) > 1e-6:
            flush()
            current = [(start.x, start.y)]
        if kind == 'l':
            current.append((item[2].x, item[2].y))
            last = (item[2].x, item[2].y)
        elif kind == 'c':
            current.extend(_flatten_curve(item[1], item[2], item[3], item[4]))
            last = (item[4].x, item[4].y)
    flush()
    return result


def _subpaths(items):
    """Subpaths (lists of (x, y), source space) of a drawing's items."""
    return [points for points, _ in _subpaths_flagged(items)]


def _polygon(points):
    return Polygon(points).buffer(0) if len(points) >= 3 else Polygon()


def _is_wall_wide(polygon):
    return 0 < 2 * polygon.area <= WALL_MAX_WIDTH_PT * polygon.length


def _shoelace(points):
    count = len(points)
    return sum(points[i][0] * points[(i + 1) % count][1] - points[(i + 1) % count][0] * points[i][1]
               for i in range(count)) / 2


def _path_area(subpaths):
    return abs(sum(_shoelace(sub) for sub in subpaths if len(sub) >= 3))


def _contains(subpaths, x, y, even_odd):
    crossings = 0
    winding = 0
    for sub in subpaths:
        if len(sub) < 3:
            continue
        for i in range(len(sub)):
            (x0, y0), (x1, y1) = sub[i], sub[(i + 1) % len(sub)]
            if (y0 <= y) != (y1 <= y):
                at = x0 + (y - y0) / (y1 - y0) * (x1 - x0)
                if at > x:
                    crossings += 1
                    winding += 1 if y1 > y0 else -1
    return crossings % 2 == 1 if even_odd else winding != 0


def _distance_to_segment(x, y, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / length2))
    return math.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))


def _angle(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180


def _parallel(a, b):
    diff = abs(a - b)
    return min(diff, 180 - diff) <= PARALLEL_TOLERANCE_DEG


def _is_black(color):
    return color is not None and max(color) < GRAY_TOLERANCE


class Sheet:
    """Drawings of one page in source space plus the single displayed-to-source conversion."""

    def __init__(self, page):
        self.width = page.rect.width
        self.height = page.rect.height
        self.to_source = ~page.rotation_matrix
        self.drawings = []
        for number, d in enumerate(page.get_drawings()):
            self.drawings.append({'id': number, 'type': d['type'], 'fill': d.get('fill'), 'color': d.get('color'),
                                  'width': d.get('width') or 0, 'items': d['items'], 'rect': d['rect'],
                                  'even_odd': bool(d.get('even_odd')), 'subpaths': None,
                                  'solid': d.get('dashes') in (None, '[] 0', '[ ] 0')})
        self._arcs = None
        self._walls = None

    def source_box(self, frame):
        """Normalized displayed frame [x0, y0, x1, y1] as a box in source points."""
        rect = fitz.Rect(frame[0] * self.width, frame[1] * self.height, frame[2] * self.width, frame[3] * self.height)
        return box(*(rect * self.to_source).normalize())

    def walls(self):
        """[(polygon, strokes [(segment, colour, pen, solid)])] of the wall-wide white fills of the sheet, built once."""
        if self._walls is None:
            polygons = [polygon for d in self.fills() if min(d['fill']) >= WHITE_MIN
                        for polygon in map(_polygon, self.subpaths(d))
                        if polygon.area >= WALL_MIN_AREA_PT2 and _is_wall_wide(polygon)]
            segments = [((a, b), d['color'], d['width'], d['solid']) for d in self.strokes()
                        for points in _subpaths(d['items']) for a, b in zip(points, points[1:]) if a != b]
            tree = STRtree([LineString(segment[0]) for segment in segments])
            self._walls = [(polygon, [segments[int(i)] for i in tree.query(polygon.buffer(FACE_TOLERANCE_PT))])
                           for polygon in polygons]
        return self._walls

    def source_point(self, x, y):
        """Normalized displayed coordinates (top-left origin) to source (unrotated) PDF points; the only conversion."""
        point = fitz.Point(x * self.width, y * self.height) * self.to_source
        return point.x, point.y

    def subpaths(self, drawing):
        if drawing['subpaths'] is None:
            drawing['subpaths'] = _subpaths(drawing['items'])
        return drawing['subpaths']

    def door_arcs(self):
        """Door arc candidates of the sheet (black strokes only), built once: Bezier arcs and arcs stitched from segments."""
        if self._arcs is None:
            self._arcs = _build_arcs(self)
        return self._arcs

    def fills(self):
        return [d for d in self.drawings if d['type'] in ('f', 'fs') and d['fill'] is not None]

    def strokes(self):
        return [d for d in self.drawings if d['type'] in ('s', 'fs') and d['color'] is not None]


def _sample_fill(sheet, x, y, swatch=None):
    topmost = None
    for d in sheet.fills():
        r = d['rect']
        if not (r.x0 - 1e-6 <= x <= r.x1 + 1e-6 and r.y0 - 1e-6 <= y <= r.y1 + 1e-6):
            continue
        if min(d['fill']) >= WHITE_MIN:
            continue
        if _contains(sheet.subpaths(d), x, y, d['even_odd']):
            topmost = d
    if topmost is None:
        raise Reject('no_fill_at_point')
    gray = _gray_of(topmost['fill'])
    if gray is None:
        raise Reject('color_fill_unsupported', {'fill': [round(c, 3) for c in topmost['fill']]})
    return {'gray': round(gray, 3), 'source_path': topmost['id']}


def _sample_hatch(sheet, x, y, swatch=None):
    groups = {}
    outline = _white_outline(sheet, x, y)
    # The frame of a swatch is drawn along its white fill, sometimes twice and a little aside: a stroke that touches the
    # outline with its own width is the frame, not a hatch.
    border = None if outline is None else MultiLineString([list(points) + [points[0]] for points in outline])
    for d in sheet.strokes():
        for item in d['items']:
            if item[0] != 'l':
                continue
            a, b = (item[1].x, item[1].y), (item[2].x, item[2].y)
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if not 0 < length <= MASONRY_MAX_SEGMENT_PT:
                continue
            if _distance_to_segment(x, y, a, b) <= SAMPLE_RADIUS_PT:
                if border is not None and border.buffer(max(FACE_TOLERANCE_PT, d['width'])).covers(LineString((a, b))):
                    continue
                key = (tuple(round(c, 3) for c in d['color']), round(d['width'], 3))
                groups.setdefault(key, []).append((_angle(a, b), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)))
    best = None
    for key, segments in groups.items():
        for angle, _ in segments:
            # Two sides of a frame are two lines however many times they are drawn.
            same = len(_line_offsets([middle for other, middle in segments if _parallel(angle, other)], angle))
            if same >= MASONRY_MIN_LINES and (best is None or same > best[0]):
                best = (same, key)
    if best is None and swatch is not None:
        # A sparse hatch has too few lines near the centre: it is measured on the whole swatch.
        whole = _region_hatch_signature(sheet, swatch)
        if whole is not None:
            best = (whole['lines'], (tuple(whole['color']), whole['pen']))
    if best is None:
        raise Reject('no_hatch_at_point')
    color, width = best[1]
    gray = _gray_of(color)
    if gray is None:
        raise Reject('color_hatch_unsupported', {'color': list(color)})
    return {'gray': round(gray, 3), 'pen': width, 'lines': best[0], 'pattern': _sample_pattern(sheet, x, y, gray, swatch)}


def _sample_region(sheet, x, y, swatch):
    """The swatch of the legend, or the wall under a click: a mask over many walls is not measured as a whole."""
    if swatch is not None:
        return swatch
    outline = _white_outline(sheet, x, y)
    under = [polygon for polygon in map(_polygon, outline or ()) if polygon.covers(Point(x, y))]
    region = min(under, key=lambda polygon: polygon.area, default=None)
    return region if region is not None and _is_wall_wide(region) else None


def _sample_pattern(sheet, x, y, gray, swatch):
    """Entry of `masonry_hatch_samples` measured on the sample, or None when the sample has no outline of its own."""
    region = _sample_region(sheet, x, y, swatch)
    if region is None:
        return None
    pattern = hatch_pattern.measure(region, [row for row in _gray_strokes(sheet, region) if abs(row[1] - gray) < GRAY_TOLERANCE])
    return None if pattern is None else hatch_pattern.as_sample(pattern, gray)


def _sample_negative(sheet, x, y, swatch):
    """Pattern of a symbol that is not masonry, or None: a zigzag of insulation has no three parallel lines near the click."""
    region = _sample_region(sheet, x, y, swatch)
    pattern = None if region is None else hatch_pattern.measure(region, _gray_strokes(sheet, region))
    if pattern is None or pattern['lines'] < MASONRY_MIN_LINES:
        return None
    gray = max(pattern['inks'], key=pattern['inks'].get)
    return {'gray': gray, 'lines': pattern['lines'], 'pattern': _sample_pattern(sheet, x, y, gray, swatch)}


def _gray_strokes(sheet, region):
    return [([(item[1].x, item[1].y), (item[2].x, item[2].y)], gray) for d in _strokes_near(sheet, region)
            if (gray := _gray_of(d['color'])) is not None for item in d['items'] if item[0] == 'l']


def _strokes_near(sheet, region):
    x0, y0, x1, y1 = region.bounds
    return [d for d in sheet.strokes() if not (d['rect'].x1 < x0 or d['rect'].x0 > x1 or d['rect'].y1 < y0 or d['rect'].y0 > y1)]


def _speckle_index(sheet, x, y, signatures=(), swatch=None):
    """(sample region, index of the strokes around it) for the speckle of masonry; (None, None) without a region."""
    region = _sample_region(sheet, x, y, swatch)
    if region is None or region.is_empty:
        return None, None
    index = masonry_speckle.SpeckleIndex(signatures)
    for d in _strokes_near(sheet, region):
        for item in d['items']:
            if item[0] == 'l':
                index.add([(item[1].x, item[1].y), (item[2].x, item[2].y)], _rgb(d['color']), d['width'])
    return region, index


def _sample_masonry(sheet, x, y, swatch=None):
    """Gray hatch of a masonry sample; a sample without one (black or coloured ink) may be a speckle of dots."""
    try:
        found = _sample_hatch(sheet, x, y, swatch)
        if found['gray'] >= GRAY_TOLERANCE:
            return found
        error = None
    except Reject as reject:
        found, error = None, reject
    region, index = _speckle_index(sheet, x, y, swatch=swatch)
    speckle = None if region is None else index.sample(region)
    if speckle is not None:
        return {'kind': 'speckle', 'speckle': speckle}
    if error is not None:
        raise error
    return found


def is_speckled(sheet, x, y, signatures, swatch=None):
    """True when the sample is filled with one of the speckles, by the engine's own rule."""
    region, index = _speckle_index(sheet, x, y, signatures, swatch)
    return region is not None and index.detect(region) is not None


def sample_speckles(sheet, samples):
    """Speckle signatures of masonry samples (normalized displayed points); samples of another look give nothing."""
    speckles = []
    for sample in samples:
        try:
            found = _sample_masonry(sheet, *sheet.source_point(sample['x'], sample['y']),
                                    sheet.source_box(sample['swatch']) if 'swatch' in sample else None)
        except Reject:
            continue
        speckles += [found['speckle']] if found.get('kind') == 'speckle' else []
    return speckles


def _speckle_fields(sheet, accepted, negatives, warnings):
    """Speckle signatures of the masonry samples for the profile; one that also fills a negative sample is dropped."""
    signatures = []
    for speckle in (sig['speckle'] for sig in accepted if sig.get('kind') == 'speckle'):
        # The same ink of about the same density is one signature: the engine admits a wider spread of the density.
        if not any(masonry_speckle.same_ink(speckle['color'], speckle['pen'], kept)
                   and .5 <= speckle['dots_per_pt2'] / kept['dots_per_pt2'] <= 2 for kept in signatures):
            signatures.append(speckle)
    unique = [sig for sig in signatures if not any(is_speckled(sheet, x, y, [sig], swatch) for x, y, swatch in negatives)]
    if len(unique) < len(signatures):
        warnings.append(_warning(
            'masonry_speckle_conflict',
            'Тем же крапом, что и кладка, обозначен другой материал: подпись крапа в профиль не записана.',
            dropped=len(signatures) - len(unique)))
    return unique[:masonry_speckle.SIGNATURES_MAX]


def _white_outline(sheet, x, y):
    """Closed outlines of the smallest white fill under the point, or None."""
    outline = None
    for d in sheet.fills():
        r = d['rect']
        if min(d['fill']) < WHITE_MIN or not (r.x0 - 1e-6 <= x <= r.x1 + 1e-6 and r.y0 - 1e-6 <= y <= r.y1 + 1e-6):
            continue
        paths = sheet.subpaths(d)
        area = _path_area(paths)
        if _contains(paths, x, y, d['even_odd']) and area > 0 and (outline is None or area < outline[0]):
            outline = (area, [points for points in paths if len(points) >= 3])
    return outline[1] if outline and outline[1] else None


def _outline_pen(polygon, strokes):
    """Widest black solid pen for which the strokes of this pen and wider cover FACE_MIN_SHARE of the outline, or None."""
    boundary = polygon.boundary
    zone = boundary.buffer(FACE_TOLERANCE_PT)
    faces = {}
    for points, color, width, solid in strokes:
        if solid and _is_black(color):
            on_edge = LineString(points).intersection(zone)
            if on_edge.length > FACE_TOLERANCE_PT * 4:
                faces.setdefault(round(width, 3), []).append(on_edge)
    drawn = []
    for pen in sorted(faces, reverse=True):
        drawn += faces[pen]
        if boundary.intersection(unary_union(drawn).buffer(FACE_TOLERANCE_PT * 2)).length >= FACE_MIN_SHARE * boundary.length:
            return pen
    return None


def _plan_face_pens(sheet, patterns, negatives, speckles, swatches):
    """Pens of the wall faces, one for each masonry sample whose walls are found on the plan outside the legend swatches.

    The frame of a swatch is drawn with a pen of its own, so only walls are measured: white fills with the hatch (or the
    speckle) of the sample. The pen of a sample is the median over its walls by the length of the outline: a few strips
    beside an axis do not make a thin pen the convention of the sheet."""
    pens = [[] for _ in (*patterns, *speckles)]
    grays = [sample['gray'] for sample in patterns]
    for polygon, strokes in sheet.walls() if pens else ():
        if any(swatch.intersection(polygon).area > .5 * polygon.area for swatch in swatches):
            continue
        found = None
        inside = [([*points], _gray_of(color)) for points, color, _, _ in strokes if mp.is_gray_in(color, grays, GRAY_TOLERANCE)]
        if inside:
            pattern = hatch_pattern.measure(polygon, inside)
            found = next((n for n, sample in enumerate(patterns)
                          if hatch_pattern.judge(pattern, [sample, *negatives]) == hatch_pattern.SAMPLE), None)
        if found is None and speckles:
            index = masonry_speckle.SpeckleIndex(speckles)
            for points, color, width, _ in strokes:
                index.add(points, _rgb(color), width)
            speckle = index.detect(polygon)
            found = None if speckle is None else len(patterns) + speckle['signature_index']
        pen = None if found is None else _outline_pen(polygon, strokes)
        if pen is not None:
            pens[found].append((pen, polygon.length))
    result = []
    for walls in filter(None, pens):
        half, walked = sum(length for _, length in walls) / 2, 0.0
        for pen, length in sorted(walls):
            walked += length
            if walked >= half:
                result.append(pen)
                break
    return result


def _masonry_pattern_fields(sheet, gray_samples, black_samples, negative_samples, speckles, swatches, base_patterns,
                            gray_hatch, warnings):
    """Optional fields of the masonry hatch: the pen of thin faces and the patterns of the samples (hatch_pattern)."""
    fields = {}
    positive = [sig['pattern'] for sig in gray_samples if sig['pattern']]
    black = [sig['pattern'] for sig in black_samples if sig['pattern']] if gray_hatch else []
    negatives = []
    for sig in negative_samples:
        if not mp.is_gray_in((sig['gray'],), [s['gray'] for s in (*gray_samples, *black)], GRAY_TOLERANCE):
            continue  # an ink of its own is not taken for the masonry anyway
        pattern = sig['pattern'] and {**sig['pattern'], 'negative': True}
        if pattern:
            negatives.append(pattern)
        if not pattern or not (positive or black) or hatch_pattern.judge(
                {**pattern, 'inks': {pattern['gray']: 1}}, [*positive, *black, pattern]) != hatch_pattern.NEGATIVE:
            warnings.append(_warning(
                'conflict', 'Отрицательный образец кладки не отличается от положительного ни цветом, ни рисунком штриховки: ' + (
                    'стены с этим рисунком пойдут на проверку, а не в кладку.' if pattern else 'рисунок не измерен, проверьте кладку на листе.'),
                klass='masonry', gray=sig['gray']))
    pens = _plan_face_pens(sheet, positive, negatives, speckles, swatches)
    # A pen exported as 0.2699 is still thinner than the limit: the margin is taken before the comparison.
    if pens and min(pens) - FACE_PEN_MARGIN_PT < mp.WALL_FACE_PEN_PT:
        fields['masonry_face_min_pen_pt'] = round(min(pens) - FACE_PEN_MARGIN_PT, 3)
    if black_samples and not gray_hatch:
        warnings.append(_warning(
            'masonry_hatch_black',
            'Чёрная штриховка кладки в профиль не записана: тем же цветом начерчены грани стен.',
            samples=len(black_samples)))
    elif black_samples:
        warnings.append(_warning(
            'masonry_hatch_black',
            'Кладка на листе и с чёрной, и с серой штриховкой: стены с чёрной ищутся только по рисунку образца, '
            'проверьте их на листе.' if len(black) == len(black_samples) else
            'Кладка на листе и с чёрной, и с серой штриховкой, рисунок чёрной не измерен: стены этого материала не прочитаны.',
            samples=len(black_samples), measured=len(black)))
    patterns = []
    for pattern in (*positive, *negatives, *black, *base_patterns):
        if pattern not in patterns:
            patterns.append(pattern)
    if not patterns or not gray_hatch or not (negatives or black or 'masonry_face_min_pen_pt' in fields):
        return fields
    if len(patterns) > hatch_pattern.SAMPLES_MAX:
        warnings.append(_warning('masonry_hatch_samples_truncated',
                                 f'Образцов рисунка кладки больше {hatch_pattern.SAMPLES_MAX}: лишние в профиль не взяты.',
                                 dropped=len(patterns) - hatch_pattern.SAMPLES_MAX))
    return {**fields, hatch_pattern.FIELD: patterns[:hatch_pattern.SAMPLES_MAX]}


def _rgb(color):
    """Colour tuple of any PDF colour space as (r, g, b); CMYK is converted naively."""
    if len(color) == 1:
        return (color[0],) * 3
    if len(color) == 4:
        c, m, y, k = color
        return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return tuple(color)


def _circular_mean_angle(angles):
    """Mean of axis angles (modulo 180), degrees in [0, 180)."""
    sin = sum(math.sin(math.radians(2 * a)) for a in angles)
    cos = sum(math.cos(math.radians(2 * a)) for a in angles)
    return (math.degrees(math.atan2(sin, cos)) / 2) % 180


def _angle_distance(a, b):
    diff = abs(a - b) % 180
    return min(diff, 180 - diff)


def _line_offsets(mids, angle):
    """Sorted offsets of distinct lines: perpendicular offsets closer than HATCH_SAME_LINE_PT are one line."""
    nx, ny = -math.sin(math.radians(angle)), math.cos(math.radians(angle))
    offsets = sorted(nx * x + ny * y for x, y in mids)
    lines = []
    for value in offsets:
        if lines and value - lines[-1][-1] <= HATCH_SAME_LINE_PT:
            lines[-1].append(value)
        else:
            lines.append([value])
    return [sum(group) / len(group) for group in lines]


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def _hatch_signature(sheet, x, y):
    """Hatch signature at the click: colour, pen, angle and pitch of the best group of parallel lines, or None."""
    groups = {}
    for d in sheet.strokes():
        key = (tuple(round(c, 3) for c in _rgb(d['color'])), round(d['width'], 3))
        for item in d['items']:
            if item[0] != 'l':
                continue
            a, b = (item[1].x, item[1].y), (item[2].x, item[2].y)
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if 0 < length <= MASONRY_MAX_SEGMENT_PT and _distance_to_segment(x, y, a, b) <= SAMPLE_RADIUS_PT:
                groups.setdefault(key, []).append((_angle(a, b), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)))
    best = None
    for key, segments in groups.items():
        for angle, _ in segments:
            parallel = [seg for seg in segments if _parallel(angle, seg[0])]
            mean = _circular_mean_angle([seg[0] for seg in parallel])
            lines = _line_offsets([seg[1] for seg in parallel], mean)
            if len(lines) >= MASONRY_MIN_LINES and (best is None or len(lines) > len(best[2])):
                best = (key, mean, lines)
    if best is None:
        return None
    (color, pen), mean, lines = best
    angle = round(mean, 1)
    return {'color': [round(c, 3) for c in color], 'pen': pen, 'angle_deg': 0.0 if angle >= 180 else angle,
            'pitch_pt': round(_median([b - a for a, b in zip(lines, lines[1:])]), 2), 'lines': len(lines)}


def _region_hatch_signature(sheet, region):
    """Hatch signature of a whole legend swatch, measured by the engine's own code, or None.

    The engine compares the median pitch of a whole region with the profile. A concrete pattern (pairs of lines with dashes
    between them) repeats every 12 pt or more, so the few lines within SAMPLE_RADIUS_PT give an accidental pitch. Only for a
    swatch, whose size is known: the white fill under a click may be a mask of the floor with every hatch of the sheet.
    """
    from plan_layers import HatchStatsIndex
    index = HatchStatsIndex()
    for d in _strokes_near(sheet, region):
        for item in d['items']:
            if item[0] == 'l':
                index.add([(item[1].x, item[1].y), (item[2].x, item[2].y)], _rgb(d['color']), d['width'])
    if not index.raw:
        return None
    index.group()
    found = max(index.candidates(region, 1.0, MASONRY_MIN_LINES), key=lambda row: row['distinct_lines'], default=None)
    if found is None:
        return None
    signature = index.signatures[found['signature_index']]
    angle = round(signature['angle_deg'], 1)
    return {'color': [round(c, 3) for c in signature['color']], 'pen': round(signature['pen'], 3),
            'angle_deg': 0.0 if angle >= 180 else angle, 'pitch_pt': round(found['median_pitch_pt'], 2),
            'lines': found['distinct_lines']}


def _sample_monolith(sheet, x, y, swatch=None):
    try:
        signature = _sample_fill(sheet, x, y)
    except Reject as error:
        if error.reason != 'no_fill_at_point':
            raise
        hatch = (_region_hatch_signature(sheet, swatch) if swatch is not None else None) or _hatch_signature(sheet, x, y)
        if hatch is None or hatch['pen'] <= 0:
            raise Reject('no_fill_or_hatch_at_point') from None
        return {'kind': 'hatch', **hatch}
    return {'kind': 'fill', **signature}


def _same_hatch(a, b):
    return (all(abs(p - q) <= HATCH_COLOR_TOLERANCE for p, q in zip(a['color'], b['color']))
            and abs(a['pen'] - b['pen']) <= HATCH_PEN_TOLERANCE
            and _angle_distance(a['angle_deg'], b['angle_deg']) <= HATCH_ANGLE_TOLERANCE_DEG
            and abs(a['pitch_pt'] - b['pitch_pt']) <= HATCH_PITCH_TOLERANCE * b['pitch_pt'])


def _dedupe_hatch(signatures):
    result = []
    for sig in signatures:
        if not any(_same_hatch(sig, kept) for kept in result):
            result.append({key: sig[key] for key in ('color', 'pen', 'angle_deg', 'pitch_pt')})
    return result


def _sample_shaft(sheet, x, y, swatch=None):
    try:
        return _sample_fill(sheet, x, y)
    except Reject as error:
        if error.reason != 'no_fill_at_point':
            raise
    smallest = None
    for d in sheet.strokes():
        r = d['rect']
        if not (r.x0 - 1e-6 <= x <= r.x1 + 1e-6 and r.y0 - 1e-6 <= y <= r.y1 + 1e-6):
            continue
        for points, closed in _subpaths_flagged(d['items']):
            if not closed:
                continue
            area = abs(_shoelace(points))
            if OUTLINE_AREA_MIN_PT2 <= area <= OUTLINE_AREA_MAX_PT2 and _contains([points], x, y, True):
                if smallest is None or area < smallest:
                    smallest = area
    if smallest is None:
        raise Reject('no_fill_at_point')
    return {'outline_only': True, 'area_pt2': round(smallest, 3)}


def _turning(points):
    total = 0.0
    for i in range(1, len(points) - 1):
        a = math.atan2(points[i][1] - points[i - 1][1], points[i][0] - points[i - 1][0])
        b = math.atan2(points[i + 1][1] - points[i][1], points[i + 1][0] - points[i][0])
        total += abs((b - a + math.pi) % (2 * math.pi) - math.pi)
    return math.degrees(total)


def _circle(p1, p2, p3):
    """Centre (x, y) and radius of the circle through three points, or None when they are collinear."""
    (ax, ay), (bx, by), (cx, cy) = p1, p2, p3
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return ux, uy, math.hypot(ax - ux, ay - uy)


def _norm_angle(value):
    """Radians to [-pi, pi)."""
    return (value + math.pi) % (2 * math.pi) - math.pi


def _arc_sector(points):
    """(cx, cy, r, start angle, direction sign, sweep) of the arc through start, middle (by length) and end; or None."""
    if len(points) < 3 or _turning(points) < ARC_MIN_TURN_DEG:
        return None
    lengths = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    half = sum(lengths) / 2
    walked = 0.0
    middle = points[-1]
    for i, length in enumerate(lengths):
        if walked + length >= half and length > 0:
            t = (half - walked) / length
            middle = (points[i][0] + t * (points[i + 1][0] - points[i][0]),
                      points[i][1] + t * (points[i + 1][1] - points[i][1]))
            break
        walked += length
    circle = _circle(points[0], middle, points[-1])
    if circle is None:
        return None
    cx, cy, r = circle
    angles = [math.atan2(p[1] - cy, p[0] - cx) for p in (points[0], middle, points[-1])]
    first = _norm_angle(angles[1] - angles[0])
    second = _norm_angle(angles[2] - angles[1])
    if first * second <= 0:
        return None
    return cx, cy, r, angles[0], 1 if first > 0 else -1, abs(first) + abs(second)


def _stitch_segments(segments):
    """Chains of segments joined end to end -> [(points, max pen, source drawing id)].

    Local copy of the idea of door_detector.stitch_curves (that function works on engine elements and imports the whole
    pipeline): ends closer than ARC_JOIN_TOLERANCE_PT form a node, a node with exactly two ends of different segments
    joins them when the turn is at most ARC_NODE_TURN_MAX_DEG; a closed ring of segments is not an arc.
    """
    tolerance = ARC_JOIN_TOLERANCE_PT
    ends = []
    cells = {}
    for i, (a, b, _, _) in enumerate(segments):
        for end, point in enumerate((a, b)):
            cells.setdefault((math.floor(point[0] / tolerance), math.floor(point[1] / tolerance)), []).append(len(ends))
            ends.append((i, end, point))
    parent = list(range(len(ends)))

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for n, (_, _, point) in enumerate(ends):
        cx, cy = math.floor(point[0] / tolerance), math.floor(point[1] / tolerance)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for m in cells.get((cx + dx, cy + dy), ()):
                    if m > n and math.dist(ends[m][2], point) <= tolerance:
                        parent[find(m)] = find(n)
    nodes = {}
    for n in range(len(ends)):
        nodes.setdefault(find(n), []).append(n)
    link = {}
    for members in nodes.values():
        if len(members) != 2:
            continue
        (i, ea, pa), (j, eb, pb) = ends[members[0]], ends[members[1]]
        if i == j:
            continue
        into = segments[i][1 - ea]
        out = segments[j][1 - eb]
        d1 = (pa[0] - into[0], pa[1] - into[1])
        d2 = (out[0] - pb[0], out[1] - pb[1])
        n1, n2 = math.hypot(*d1), math.hypot(*d2)
        if n1 == 0 or n2 == 0:
            continue
        cosine = max(-1.0, min(1.0, (d1[0] * d2[0] + d1[1] * d2[1]) / (n1 * n2)))
        if math.degrees(math.acos(cosine)) <= ARC_NODE_TURN_MAX_DEG:
            link[(i, ea)] = (j, eb)
            link[(j, eb)] = (i, ea)
    consumed = set()
    chains = []
    for start in range(len(segments)):
        if start in consumed:
            continue
        head, back, seen = start, 0, {start}
        while (head, back) in link:
            j, eb = link[(head, back)]
            if j in seen:
                break
            seen.add(j)
            head, back = j, 1 - eb
        points = [segments[head][back]]
        pens = [segments[head][2]]
        first_id = segments[head][3]
        current, entry = head, back
        while True:
            consumed.add(current)
            exit_end = 1 - entry
            points.append(segments[current][exit_end])
            pens.append(segments[current][2])
            nxt = link.get((current, exit_end))
            if nxt is None or nxt[0] in consumed:
                break
            current, entry = nxt
        if math.dist(points[0], points[-1]) > tolerance:
            chains.append((points, max(pens), first_id))
    return chains


def _build_arcs(sheet):
    arcs = []
    segments = []
    for d in sheet.strokes():
        if not _is_black(d['color']):
            continue
        for item in d['items']:
            if item[0] == 'c':
                points = [(item[1].x, item[1].y)] + _flatten_curve(*item[1:5])
                arcs.append({'arc': 'curve', 'points': points, 'pen': d['width'], 'source_path': d['id'],
                             'sector': _arc_sector(points)})
            elif item[0] == 'l':
                a, b = (item[1].x, item[1].y), (item[2].x, item[2].y)
                if 0 < math.dist(a, b) <= ARC_SEGMENT_MAX_PT:
                    segments.append((a, b, d['width'], d['id']))
    for points, pen, source in _stitch_segments(segments):
        if len(points) >= ARC_MIN_POINTS and _turning(points) >= ARC_MIN_TURN_DEG:
            arcs.append({'arc': 'segments', 'points': points, 'pen': pen, 'source_path': source,
                         'sector': _arc_sector(points)})
    return arcs


def _in_sector(sector, x, y):
    cx, cy, r, start, sign, sweep = sector
    if math.hypot(x - cx, y - cy) > r + SAMPLE_RADIUS_PT:
        return False
    margin = math.radians(DOOR_SECTOR_MARGIN_DEG)
    along = ((math.atan2(y - cy, x - cx) - start) * sign) % (2 * math.pi)
    return along <= sweep + margin or along >= 2 * math.pi - margin


def _sample_door(sheet, x, y, swatch=None):
    best = None
    for arc in sheet.door_arcs():
        points = arc['points']
        distance = min(_distance_to_segment(x, y, points[i], points[i + 1]) for i in range(len(points) - 1))
        if distance <= SAMPLE_RADIUS_PT:
            hit = 'arc'
        elif arc['sector'] is not None and _in_sector(arc['sector'], x, y):
            hit = 'sector'
        else:
            continue
        if best is None or distance < best[0]:
            best = (distance, hit, arc)
    if best is None:
        raise Reject('no_arc_at_point')
    arc = best[2]
    return {'pen': round(arc['pen'], 3), 'arc': arc['arc'], 'hit': best[1], 'source_path': arc['source_path'],
            'leaf_pen': _door_leaf_pen(sheet, arc['sector'])}


def _door_leaf_pen(sheet, sector):
    """Largest pen of the leaf strokes in the opening sector of a sample door (None: no sector or no stroke).

    A leaf stroke is a black straight line wholly inside the sector (radius + click radius, angle within the arc range
    widened by DOOR_SECTOR_MARGIN_DEG), at least DOOR_LEAF_MIN_SHARE of the radius long; a wall line is longer or outside.
    """
    if sector is None:
        return None
    radius = sector[2]
    pens = []
    for d in sheet.strokes():
        if not _is_black(d['color']):
            continue
        for item in d['items']:
            if item[0] == 'l':
                ends = [(item[1].x, item[1].y), (item[2].x, item[2].y)]
            elif item[0] == 're':
                r = item[1]
                ends = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
            else:
                continue
            if max(math.dist(a, b) for a in ends for b in ends) < DOOR_LEAF_MIN_SHARE * radius:
                continue
            if all(math.hypot(x - sector[0], y - sector[1]) <= SAMPLE_RADIUS_PT or _in_sector(sector, x, y) for x, y in ends):
                pens.append(d['width'])
    return round(max(pens), 3) if pens else None


EXTRACTORS = {'monolith': _sample_monolith, 'shaft': _sample_shaft, 'masonry': _sample_masonry, 'door': _sample_door}


def _warning(code, message, **extra):
    return {'code': code, 'message': message, **extra}


def _preview_fills(sheet, grays, exclude, scale):
    count = 0
    area = 0.0
    for d in sheet.fills():
        if not mp.is_gray_in(d['fill'], grays, GRAY_TOLERANCE):
            continue
        if exclude and mp.is_gray_in(d['fill'], exclude, GRAY_TOLERANCE):
            continue
        count += 1
        area += _path_area(sheet.subpaths(d))
    return {'fills': count, 'area_pt2': round(area, 3),
            'area_m2': None if scale is None else round(area * scale * scale / 1e6, 4)}


def _unclassified_share(sheet, profile):
    page_area = sheet.width * sheet.height
    total = 0.0
    other = 0.0
    classified = list(profile['monolith_fill_gray']) + list(profile['shaft_fill_gray'])
    for d in sheet.fills():
        gray = _gray_of(d['fill'])
        if gray is None or gray >= WHITE_MIN:
            continue
        r = d['rect']
        if (r.x1 - r.x0) * (r.y1 - r.y0) > BACKGROUND_PAGE_SHARE * page_area:
            continue
        area = _path_area(sheet.subpaths(d))
        total += area
        if not mp.is_gray_in(d['fill'], classified, GRAY_TOLERANCE):
            other += area
    return None if total == 0 else round(other / total, 4)


def _preview_hatch_segments(sheet, signatures):
    """Short segments of the sheet drawn with the colour, pen and angle of any signature (pitch is not checked)."""
    if not signatures:
        return 0
    count = 0
    for d in sheet.strokes():
        color = _rgb(d['color'])
        near = [sig for sig in signatures
                if all(abs(p - q) <= HATCH_COLOR_TOLERANCE for p, q in zip(color, sig['color']))
                and abs(d['width'] - sig['pen']) <= HATCH_PEN_TOLERANCE]
        if not near:
            continue
        for item in d['items']:
            if item[0] != 'l' or not 0 < math.dist((item[1].x, item[1].y), (item[2].x, item[2].y)) <= MASONRY_MAX_SEGMENT_PT:
                continue
            angle = _angle((item[1].x, item[1].y), (item[2].x, item[2].y))
            if any(_angle_distance(angle, sig['angle_deg']) <= HATCH_ANGLE_TOLERANCE_DEG for sig in near):
                count += 1
    return count


def _preview(sheet, profile, scale):
    monolith = profile['monolith_fill_gray']
    shaft = profile['shaft_fill_gray']
    hatch = profile['masonry_hatch_gray']
    pen = profile['door_pen_max_width']
    signatures = profile['concrete_hatch_signatures']
    classes = {
        'monolith': {'grays': monolith, **_preview_fills(sheet, monolith, None, scale),
                     'hatch_signatures': signatures, 'hatch_segments': _preview_hatch_segments(sheet, signatures)},
        'shaft': {'grays': shaft, **_preview_fills(sheet, shaft, monolith, scale)},
        'masonry': {'grays': hatch, 'hatch_segments': sum(
            1 for d in sheet.strokes() if mp.is_gray_in(d['color'], hatch, GRAY_TOLERANCE)
            for item in d['items'] if item[0] == 'l')},
        'door': {'pen_max_width': pen, 'candidates_not_doors': sum(
            1 for d in sheet.strokes()
            if _is_black(d['color']) and d['width'] <= pen and any(item[0] == 'c' for item in d['items'])),
            'note': 'candidate strokes with curves, not doors: the engine counts doors'},
    }
    return classes, _unclassified_share(sheet, profile)


def analyze(page, samples, base_profile=None):
    """(style_profile or None, preview) for one page; samples already validated."""
    sheet = Sheet(page)
    scale = samples.get('mm_per_pt')
    if base_profile is not None:
        base_body = mp.validate_operator_profile(base_profile)
        base_label = f'base:{base_profile["id"]}'
    else:
        base_body = mp.default_profile()
        base_label = f'base:{base_body["id"]}'
    accepted = {name: [] for name in EXTRACTORS}
    negatives = {name: [] for name in EXTRACTORS}
    rejected, unsupported, warnings, outline_only = [], [], [], []
    not_masonry = []
    swatches = [sheet.source_box(sample['swatch']) for sample in samples['samples'] if 'swatch' in sample]
    for number, sample in enumerate(samples['samples']):
        record = {'index': number, **sample}
        name = sample['class']
        if name in UNSUPPORTED_CLASSES:
            unsupported.append({**record, 'reason': 'engine_has_no_field_v1'})
            continue
        x, y = sheet.source_point(sample['x'], sample['y'])
        swatch = sheet.source_box(sample['swatch']) if 'swatch' in sample else None
        if name == 'masonry' and sample.get('negative'):
            not_masonry.append((x, y, swatch))
        try:
            signature = EXTRACTORS[name](sheet, x, y, swatch)
        except Reject as error:
            signature = _sample_negative(sheet, x, y, swatch) if name == 'masonry' and sample.get('negative') else None
            if signature is None:
                rejected.append({'sample': record, 'reason': error.reason,
                                 **({'detail': error.detail} if error.detail else {})})
                continue
        if signature.get('outline_only'):
            outline_only.append({'sample': record, 'reason': 'shaft_outline_only', 'area_pt2': signature['area_pt2']})
            continue
        (negatives if sample.get('negative') else accepted)[name].append(signature)

    gray_fields = (('monolith', 'monolith_fill_gray'), ('shaft', 'shaft_fill_gray'), ('masonry', 'masonry_hatch_gray'))
    fields = {}
    fills = {name: [sig for sig in accepted[name] if sig.get('kind', 'fill') == 'fill'] for name in accepted}
    negative_fills = {name: [sig for sig in negatives[name] if sig.get('kind', 'fill') == 'fill'] for name in negatives}
    # Wall faces are black as well: a black gray in masonry_hatch_gray takes every black stroke of the sheet away from the
    # faces and the engine is left without walls. A black hatch is recognised by its own path, without a profile field.
    black_masonry = [sig for sig in fills['masonry'] if sig['gray'] < GRAY_TOLERANCE]
    if black_masonry:
        fills['masonry'] = [sig for sig in fills['masonry'] if sig not in black_masonry]
    for name, field in gray_fields:
        if fills[name]:
            fields[field] = _dedupe([sig['gray'] for sig in fills[name]])
    hatches = [sig for sig in accepted['monolith'] if sig.get('kind') == 'hatch']
    if hatches:
        signatures = _dedupe_hatch(hatches)
        if len(signatures) > HATCH_MAX_SIGNATURES:
            warnings.append(_warning(
                'concrete_hatch_truncated',
                f'Подписей штриховки монолита больше {HATCH_MAX_SIGNATURES}: в профиль взяты первые {HATCH_MAX_SIGNATURES}.',
                dropped=len(signatures) - HATCH_MAX_SIGNATURES))
            signatures = signatures[:HATCH_MAX_SIGNATURES]
        fields['concrete_hatch_signatures'] = signatures
        # An ink of its own names the concrete, so the small marks of its pattern may leave the stroke count of a region. A
        # black signature differs from another black hatch only by angle and pitch: its regions are judged by every stroke.
        if not any(_is_black(sig['color']) for sig in signatures):
            fields['concrete_hatch_pattern_marks'] = True
        else:
            warnings.append(_warning(
                'concrete_hatch_black',
                'Чёрная штриховка монолита: от другой чёрной штриховки отличается только углом и шагом — '
                'проверьте результат на листе.'))
    speckles = _speckle_fields(sheet, accepted['masonry'], not_masonry, warnings)
    if speckles:
        fields[masonry_speckle.FIELD] = speckles
    masonry_sampled = bool(fills['masonry'] or speckles)
    fields.update(_masonry_pattern_fields(
        sheet, fills['masonry'], black_masonry, negative_fills['masonry'], speckles, swatches,
        [] if masonry_sampled else base_body.get(hatch_pattern.FIELD) or [],
        bool(fills['masonry'] or base_profile is not None and base_body['masonry_hatch_gray']), warnings))
    if accepted['door']:
        pens = [s['pen'] for s in accepted['door']]
        # The limit admits the whole door: the leaf may be drawn with a wider pen than the arc.
        leaf_pens = [s['leaf_pen'] for s in accepted['door'] if s.get('leaf_pen') is not None]
        fields['door_pen_max_width'] = round(max(pens + leaf_pens) + DOOR_PEN_MARGIN_PT, 3)
        if any(s['arc'] == 'segments' for s in accepted['door']):
            fields['door_stitch_segments'] = True
        if max(pens) > DOOR_PEN_STITCH_LIMIT_PT:
            warnings.append(_warning(
                'door_stitch_unknown',
                'Перо больше 0,4: door_stitch_segments и door_grid_tolerance оставлены как в основе, '
                'проверьте двери на листе.'))
    if outline_only:
        warnings.append(_warning(
            'shaft_outline_only',
            'Шахты нарисованы только контуром, без заливки: профиль по ним не меняется, '
            'конвертация берёт шахты только по серой заливке.', samples=len(outline_only)))

    for name, field in gray_fields:
        if name == 'masonry':
            continue  # told apart by the pattern, see _masonry_pattern_fields
        for sig in negative_fills[name]:
            if mp.is_gray_in((sig['gray'],), fields.get(field, []), GRAY_TOLERANCE):
                warnings.append(_warning('conflict', f'Отрицательный образец класса {name} совпал по серому с положительным.',
                                         klass=name, gray=sig['gray']))
    for sig in negatives['monolith']:
        if sig.get('kind') == 'hatch' and any(_same_hatch(sig, kept) for kept in fields.get('concrete_hatch_signatures', [])):
            warnings.append(_warning('conflict', 'Отрицательный образец класса monolith совпал со штриховкой положительного.',
                                     klass='monolith', color=sig['color'], pen=sig['pen'], angle_deg=sig['angle_deg'],
                                     pitch_pt=sig['pitch_pt']))
    if 'door_pen_max_width' in fields:
        for sig in negatives['door']:
            if sig['pen'] <= fields['door_pen_max_width']:
                warnings.append(_warning('conflict', 'Перо отрицательного образца двери не больше предела пера дверей.',
                                         klass='door', pen=sig['pen']))
    overlap = [g for g in fields.get('monolith_fill_gray', [])
               if mp.is_gray_in((g,), fields.get('shaft_fill_gray', []), GRAY_TOLERANCE)]
    if overlap:
        warnings.append(_warning('conflict', 'Серый монолита совпал с серым шахт.', klass='monolith/shaft', gray=overlap))

    preview = {'schema': PREVIEW_SCHEMA, 'page_index': samples['page_index'], 'mm_per_pt': scale, 'method': METHOD,
               'samples': {'accepted': {k: len(v) for k, v in accepted.items()},
                           'negative': {k: len(v) for k, v in negatives.items()}},
               'rejected_samples': rejected, 'unsupported_samples': unsupported, 'outline_only_samples': outline_only,
               'warnings': warnings,
               'classes': None, 'field_sources': None, 'unclassified_fill_share': None}
    if not fields:
        return None, preview

    if accepted['masonry'] and not fills['masonry'] and base_profile is None:
        # No masonry sample has a gray hatch, so the gray of the default profile is not the hatch of this volume. Left in the
        # profile it takes any stroke of that gray (dashed borders of parking places) for a gray masonry hatch, and the engine
        # does not look for black hatched walls on such a sheet at all. A gray of a given base profile is kept.
        fields['masonry_hatch_gray'] = []
    if hatches and not fills['monolith'] and base_profile is None and all(
            'swatch' in sample for sample in samples['samples'] if sample['class'] == 'monolith' and not sample.get('negative')):
        # The legend shows the monolith as a hatch: a fill of the default gray is a room or a slab there, not a wall.
        fields['monolith_fill_gray'] = []
    body = {field: copy.deepcopy(base_body[field]) for field in mp.OPERATOR_FIELDS}
    body.update({field: base_body[field] for field in mp.OPTIONAL_FIELDS if base_body.get(field) is not None})
    if 'concrete_hatch_signatures' in fields:
        body.pop('concrete_hatch_pattern_marks', None)  # belongs to the signatures of the base, not to the sampled ones
    if masonry_sampled:
        for field in ('masonry_face_min_pen_pt', hatch_pattern.FIELD):
            body.pop(field, None)  # measured on the masonry of the base, not on the sampled one
    body.update(fields)
    if samples.get('title') is not None:
        body['title'] = samples['title']
    style = {'schema': mp.STYLE_SCHEMA, 'id': samples['profile_id'], 'version': samples['profile_version'],
             'profile': body}
    internal = mp.validate_operator_profile(style)
    preview['field_sources'] = {field: 'samples' if field in fields else base_label
                                for field in (*mp.OPERATOR_FIELDS, *(f for f in mp.OPTIONAL_FIELDS if f in body))}
    preview['classes'], preview['unclassified_fill_share'] = _preview(sheet, internal, scale)
    return style, preview


def run(pdf, samples, base_profile=None):
    with fitz.open(pdf) as document:
        validate_samples(samples, document.page_count)
        return analyze(document[samples['page_index']], samples, base_profile)


def _dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                    encoding='utf-8', newline='\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pdf', required=True)
    parser.add_argument('--samples', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--base-profile')
    args = parser.parse_args(argv)
    try:
        samples = json.loads(Path(args.samples).read_text(encoding='utf-8'))
        base = json.loads(Path(args.base_profile).read_text(encoding='utf-8')) if args.base_profile else None
        style, preview = run(args.pdf, samples, base)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Ошибка: {error}', file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _dump(out / 'preview.json', preview)
    if style is None:
        print('Ни один образец не дал подписи: профиль не записан, причины в preview.json.', file=sys.stderr)
        return 2
    _dump(out / 'style_profile.json', style)
    return 0


if __name__ == '__main__':
    sys.exit(main())
