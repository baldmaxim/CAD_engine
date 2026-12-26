"""Стены без своей белой заливки: тело стены — ячейка между чёрными гранями с рисунком легенды внутри."""
import math
import sys
import unittest
from pathlib import Path

import pymupdf as fitz
from shapely.geometry import LineString, Polygon, box, mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import black_hatched_underlays
import masonry_speckle
import open_wall_cells as owc
import test_black_hatch_sheet_with_gray_dashes as gray_dashes

SCALE = 35.0                    # мм в пункте: лист 1:100
ACCEPTANCE = {'min_area_mm2': 3000, 'min_effective_width_mm': 35}
STEPS = [(45.0, 3.0)]
PLAN = {'source_path': 0, 'geometry': mapping(box(0, 0, 400, 400))}     # одна маска под всем планом


def face(*points):
    return {'source_path': next(face.count), 'part': 0, 'points': list(points)}


face.count = iter(range(1, 10 ** 6))


def outline(x0, y0, x1, y1):
    return [face((x0, y0), (x1, y0)), face((x1, y0), (x1, y1)), face((x1, y1), (x0, y1)), face((x0, y1), (x0, y0))]


def hatch(x0, y0, x1, y1, pitch=3.0):
    """Штрихи 45° от грани до грани прямоугольника."""
    rows, c, step = [], x0 - y1 + .7, pitch * 2 ** .5
    while c < x1 - y0:
        a, b = max(x0, c + y0), min(x1, c + y1)
        if b - a > .2:
            rows.append(face((a, a - c), (b, b - c)))
        c += step
    return rows


WALLS = [(20, 20, 60, 26), (100, 20, 110, 45), (200, 200, 260, 206)]


def run(faces, ink, white=(PLAN,), speckle=None, scale=SCALE):
    return owc.detect(list(white), faces, ink, STEPS, speckle, scale, ACCEPTANCE)


def bounds(rows):
    return sorted(tuple(round(v, 3) for v in shape(r['geometry']).bounds) for r in rows)


class OpenWallCells(unittest.TestCase):
    def setUp(self):
        self.faces = [row for wall in WALLS for row in outline(*wall)]
        self.ink = [row for wall in WALLS for row in hatch(*wall)]

    def test_hatched_cells_of_a_plan_with_one_mask_are_fills(self):
        rows, record = run(self.faces, self.ink)
        self.assertEqual(sorted(shape(r['geometry']).bounds for r in rows), sorted(tuple(map(float, w)) for w in WALLS))
        self.assertEqual(record['cells'], {'hatch': 3, 'speckle': 0, 'own_fill': 0})

    def test_cell_without_hatch_and_wide_hatched_zone_are_not(self):
        faces = self.faces + outline(20, 100, 60, 106) + outline(100, 100, 180, 180)
        rows, _ = run(faces, self.ink + hatch(100, 100, 180, 180))
        self.assertEqual(len(rows), 3)

    def test_wall_with_its_own_white_fill_is_left_to_that_fill(self):
        own = {'source_path': 9, 'geometry': mapping(box(*WALLS[0]))}
        faces = self.faces + outline(300, 20, 340, 26)
        rows, record = run(faces, self.ink + hatch(300, 20, 340, 26), white=(PLAN, own))
        self.assertEqual((len(rows), record['cells']['own_fill']), (3, 1))

    def test_width_of_a_cell_is_limited(self):
        # Эффективная ширина 2S/P: 583 мм — ещё стена или колонна, 615 мм — уже нет.
        for length, count in ((1400, 4), (1600, 3)):
            wide = (300, 300, 300 + 1000 / SCALE, 300 + length / SCALE)
            with self.subTest(length=length):
                self.assertEqual(len(run(self.faces + outline(*wide), self.ink + hatch(*wide))[0]), count)

    def test_few_strokes_in_a_long_cell_are_not_its_hatch(self):
        rows, _ = run(self.faces + outline(20, 300, 220, 306), self.ink + hatch(20, 300, 220, 306)[2:6])
        self.assertEqual(len(rows), 3)

    def test_sparse_lines_are_another_hatch(self):
        for pitch, count in ((4.4, 4), (4.7, 3)):               # шаг подписи 3 pt
            with self.subTest(pitch=pitch):
                rows, _ = run(self.faces + outline(20, 300, 120, 306), self.ink + hatch(20, 300, 120, 306, pitch))
                self.assertEqual(len(rows), count)

    def test_pieces_of_one_dash_dot_diagonal_are_one_line(self):
        size = 300 / SCALE
        boxes = [(20 + 50 * k, 350, 20 + 50 * k + size, 350 + size) for k in range(3)]
        ink = [face((x + p * size, y + p * size), (x + q * size, y + q * size)) for x, y, _, _ in boxes
               for p, q in ((.02, .22), (.27, .47), (.52, .72), (.77, .97))]
        rows, record = run([row for one in boxes for row in outline(*one)], ink)
        self.assertEqual((rows, record['candidates']), ([], 0))

    def test_strokes_of_another_direction_are_not_the_hatch(self):
        ink = [{**row, 'points': [(x, 726 - y) for x, y in row['points']]} for row in hatch(20, 360, 60, 366)]
        self.assertEqual(len(run(self.faces + outline(20, 360, 60, 366), self.ink + ink)[0]), 3)

    def test_few_cells_are_a_convention_only_when_they_are_large(self):
        rows, record = run(outline(*WALLS[0]), hatch(*WALLS[0]))
        self.assertEqual((rows, record['status']), ([], 'insufficient_source_convention_instances'))
        # Связные стены этажа — одна ячейка: 2 м2 при толщине 200 мм — 10 м стен.
        ring = box(20, 20, 220, 220).difference(box(26, 26, 214, 214))
        ink = [face(*part.coords) for row in hatch(20, 20, 220, 220)
               for part in getattr(LineString(row['points']).intersection(ring), 'geoms', [LineString(row['points']).intersection(ring)])
               if part.geom_type == 'LineString' and part.length > .2]
        faces = outline(20, 20, 220, 220) + outline(26, 26, 214, 214)
        (row,), record = run(faces, ink)
        self.assertAlmostEqual(shape(row['geometry']).area, ring.area)
        self.assertEqual(record['status'], 'wall_cells_without_white_fill')
        self.assertEqual(len(black_hatched_underlays.detect([row], faces + ink, SCALE, Polygon())[0]), 1)

    def test_columns_and_pylons_reach_the_detector_of_the_hatch(self):
        for width, length in ((400, 2000), (500, 1000), (500, 500)):
            sizes = [(20 + 100 * k, 20, 20 + 100 * k + width / SCALE, 20 + length / SCALE) for k in range(3)]
            faces = [row for one in sizes for row in outline(*one)]
            ink = [row for one in sizes for row in hatch(*one)]
            with self.subTest(width=width, length=length):
                rows, _ = run(faces, ink)
                found, _ = black_hatched_underlays.detect(rows, faces + ink, SCALE, Polygon())
                self.assertEqual(bounds(found), sorted(tuple(round(v, 3) for v in one) for one in sizes))
                # Своя белая заливка этой ширины перегородкой не была и не стала.
                fills = [{k: v for k, v in row.items() if not k.startswith('cell_')} for row in rows]
                if width == 400:
                    self.assertEqual(black_hatched_underlays.detect(fills, faces + ink, SCALE, Polygon())[0], [])

    def test_opening_inside_a_cell_is_not_its_material(self):
        # Откосы окна — тонкие линии: гранью стены не считаются, и ячейка идёт через проём.
        wall = (20, 300, 140, 306)
        faces = self.faces + outline(*wall)
        ink = self.ink + hatch(20, 300, 60, 306) + hatch(100, 300, 140, 306)
        jambs = [face((60, 300), (60, 306)), face((100, 300), (100, 306))]
        rows, _ = run(faces, ink)
        self.assertIn(wall, bounds(rows))
        found, _ = black_hatched_underlays.detect(rows, faces + ink + jambs, SCALE, Polygon())
        window = next(row for row in found if shape(row['geometry']).bounds == wall)
        self.assertAlmostEqual(shape(window['geometry']).area, 480)
        self.assertEqual(window['source_edge_cells'], 2)
        body = shape(window['geometry']).buffer(.01)
        self.assertTrue(window['hatch_lines'] and all(body.covers(LineString(line['points'])) for line in window['hatch_lines']))

    def test_scrap_of_a_cell_narrower_than_a_wall_is_dropped(self):
        # Поверх стены лежит чужой знак: между его линиями осталась полоска штриховки 31 мм, отдельная от тела.
        rows, _ = run(self.faces + outline(20, 300, 140, 306), self.ink + hatch(20, 300, 140, 306))
        ink = hatch(20, 300, 140, 300.9) + hatch(20, 302, 140, 306)
        strokes = outline(20, 300, 140, 306) + [face((20, y), (140, y)) for y in (300.9, 302)] + ink
        wall = [row for row in rows if shape(row['geometry']).bounds == (20, 300, 140, 306)]
        for width, area in ((None, 120 * 4.9), (ACCEPTANCE['min_effective_width_mm'], 120 * 4)):
            (row,), _ = black_hatched_underlays.detect(wall, strokes, SCALE, Polygon(), part_width_mm=width)
            with self.subTest(width=width):
                self.assertAlmostEqual(shape(row['geometry']).area, area, places=3)

    def test_skew_wall_stops_short_of_the_face_it_abuts(self):
        # Координаты PDF округлены: конец косой грани не лежит на грани, в которую стена упирается.
        lines = [((0, 0), (100, 0)), ((100, 0), (100, 6)), ((100, 6), (0, 6)), ((0, 6), (0, 0)),
                 ((30, 6), (30, 60)), ((30, 60), (36, 60)), ((36, 60), (36, 6))]
        ink = [row['points'] for one in ((0, 0, 100, 6), (30, 6, 36, 60)) for row in hatch(*one)]
        for angle in range(0, 90, 7):
            cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            turned = [[face(*((round(500 + x * cosine - y * sine, 3), round(500 + x * sine + y * cosine, 3)) for x, y in points))
                       for points in group] for group in (lines, ink)]
            for scale in (SCALE, 2 * SCALE):
                rows, _ = owc.detect([PLAN], self.faces + turned[0], self.ink + turned[1], [*STEPS, (45.0 + angle, 3.0)],
                                     None, scale, ACCEPTANCE)
                with self.subTest(angle=angle, scale=scale):
                    self.assertEqual(sorted(round(shape(r['geometry']).area) for r in rows), [240, 250, 324, 360, 600])

    def broken(self, ink, start=20, end=40, between=(), left=0, right=0, scale=SCALE):
        """Четвёртая стена 300…360 x 20…26: в верхней грани разрыв; `left`, `right` — отклонение концов грани."""
        x0, y0, x1, y1 = 300, 20, 360, 26
        faces = [face((x0, y0), (x1, y0)), face((x1, y0), (x1, y1 + right)), face((x0, y1 + left), (x0, y0)),
                 face((x0, y1 + left), (x0 + start, y1)), face((x0 + end, y1), (x1, y1 + right)), *between]
        return run(self.faces + faces, self.ink + ink, scale=scale)

    def assertBreak(self, result, closed):
        rows, record = result
        self.assertEqual((record['closed_face_breaks_mm'], len(rows)), (closed, 3 + bool(closed)))

    def test_break_of_a_face_is_closed_where_the_hatch_ends_on_it(self):
        self.assertBreak(self.broken(hatch(300, 20, 360, 26)), [700])

    def test_break_without_hatch_along_it_stays_open(self):
        # Разрыв 980 мм: у концов штрихи есть, посередине их нет — это проём шириной в три шага штриховки.
        ends = [row['points'][1][0] for row in hatch(300, 20, 360, 26) if 310 < row['points'][1][0] < 338]
        self.assertBreak(self.broken(hatch(300, 20, 360, 26), start=10, end=38), [980])
        ink = [row for row in hatch(300, 20, 360, 26) if row['points'][1][0] not in ends[2:4]]
        self.assertGreaterEqual(len(ends) - 2, owc.MIN_HATCH_LINES)
        self.assertBreak(self.broken(ink, start=10, end=38), [])

    def test_break_longer_than_a_metre_stays_open(self):
        for end, closed in ((48, [980]), (49, [])):             # 980 и 1015 мм
            with self.subTest(end=end):
                self.assertBreak(self.broken(hatch(300, 20, 360, 26), end=end), closed)

    def test_break_joins_only_the_ends_of_one_line(self):
        ink = hatch(300, 20, 360, 26)
        # Грани, отклонённые на 5°: их концы — на прямой другой грани, но сами грани не на одной прямой.
        slope = 20 * math.tan(math.radians(5))
        for left, right in ((slope, 0), (0, slope)):
            with self.subTest(left=left, right=right):
                self.assertBreak(self.broken(ink, left=left, right=right), [])
        # Параллельные грани со смещением 1 pt.
        shifted = [face((300, 20), (360, 20)), face((360, 20), (360, 27)), face((360, 27), (340, 27)),
                   face((320, 26), (300, 26)), face((300, 26), (300, 20))]
        self.assertBreak(run(self.faces + shifted, self.ink + ink), [])

    def test_break_under_a_covered_strip_of_the_wall_is_closed(self):
        # Чужой вид закрыл грань вместе с полосой стены: штрихи кончаются, не доходя до линии грани.
        for strip, closed in ((2, [700]), (4, [])):
            ink = []
            for row in hatch(300, 20, 360, 26):
                (ax, ay), (bx, by) = row['points']
                cut = max(0, by - (26 - strip)) if 318 < bx < 344 else 0
                if by - cut - ay > .2:
                    ink.append(face((ax, ay), (bx - cut, by - cut)))
            with self.subTest(strip=strip):
                self.assertBreak(self.broken(ink), closed)

    def test_scraps_of_the_face_do_not_split_a_break(self):
        # В разрыве остались обрывки грани, короткие и подлиннее: замыкается весь разрыв, одной линией.
        scraps = [face((325, 26), (326, 26)), face((330, 26), (332.5, 26))]
        self.assertBreak(self.broken(hatch(300, 20, 360, 26), between=scraps), [700])

    def test_short_break_needs_three_strokes_on_it(self):
        # 280 мм: два штриха кончаются на разрыве, и без конца не остаётся ни одного промежутка длиннее 1,5 шага.
        step = 3 * 2 ** .5
        for tips, closed in (((323, 326), []), ((322, 324, 326), [280])):
            ink = [row for row in hatch(300, 20, 360, 26) if not 319 < row['points'][1][0] < 329]
            ink += [face((x - 6, 20), (x, 26)) for x in tips]
            self.assertLess(max(b - a for a, b in zip((320, *tips), (*tips, 328))), 1.5 * step)
            with self.subTest(tips=tips):
                self.assertBreak(self.broken(ink, end=28), closed)

    def test_marks_of_a_pattern_are_not_the_ends_of_a_face(self):
        # Точки крапа на одной прямой — не грань, хотя вдоль них кончается штриховка.
        dots = [face((x, 26), (x + 1, 26)) for x in (320, 328, 336)]
        faces = [face((300, 20), (360, 20)), face((360, 20), (360, 26)), face((300, 26), (300, 20)), *dots]
        self.assertBreak(run(self.faces + faces, self.ink + hatch(300, 20, 360, 26)), [])

    def test_axis_along_a_column_does_not_hide_its_through_strokes(self):
        # Ось делит тело вдоль: штрих через всю толщину не лежит ни в одной половине.
        columns = [(20, 20, 45, 28.5), (100, 20, 125, 28.5), (200, 20, 225, 28.5)]
        faces = [row for column in columns for row in outline(*column)]
        ink = [row for column in columns for row in hatch(*column)]
        axis = [face((0, 24.25), (400, 24.25))]
        rows, _ = run(faces, ink)
        found, _ = black_hatched_underlays.detect(rows, faces + ink + axis, SCALE, Polygon())
        self.assertEqual(len(found), 3)
        for row in found:
            longest = max(LineString(line['points']).length for line in row['hatch_lines'])
            self.assertAlmostEqual(longest, 8.5 * 2 ** .5, places=3)

    def test_speckled_cells_are_fills_too(self):
        signature = {'color': [0, 0, 0], 'pen': .28, 'dots_per_pt2': .5}
        index = masonry_speckle.SpeckleIndex([signature])
        for x0, y0, x1, y1 in WALLS:
            for i in range(int((x1 - x0) / 1.41)):
                for j in range(int((y1 - y0) / 1.41)):
                    x, y = x0 + .7 + i * 1.41, y0 + .7 + j * 1.41
                    index.add([(x, y), (x + .1, y)], (0, 0, 0), .28)
        rows, record = run(self.faces, [], speckle=index)
        self.assertEqual((len(rows), record['cells']['speckle']), (3, 3))



class OneMaskSheet(gray_dashes.Sheet):
    """Сквозной прогон листа: под планом одна белая маска, своей заливки у стен и пилонов нет."""
    PYLONS = [(100, 100, 111.3, 128), (150, 100, 161.3, 128), (200, 100, 211.3, 128)]      # 400 x 1000 мм
    LONG = [(60, 60, 360, 65.67), (60, 200, 360, 205.67)]                                 # 200 мм
    PROFILE = {'concrete_hatch_signatures': [{**gray_dashes.SIGNATURE, 'pitch_pt': 3.0}], 'masonry_hatch_gray': [.408]}

    def sheet(self, walls=(), thin=(), own_fill=False, gray=False, window=(), rotation=0):
        doc = fitz.open()
        page = doc.new_page(width=600, height=400)
        page.draw_rect(fitz.Rect(20, 20, 580, 380), color=None, fill=(1, 1, 1))
        for rect in (*self.PYLONS, *walls, *thin):
            if own_fill:
                page.draw_rect(fitz.Rect(*rect), color=None, fill=(1, 1, 1))
            if window and rect == self.LONG[0]:
                x0, y0, x1, y1 = rect
                for part in ((x0, y0, window[0], y1), (window[1], y0, x1, y1)):
                    gray_dashes.hatch(page, part, 3.0, (0, 0, 0))
                for x in window:
                    page.draw_line((x, y0), (x, y1), color=(0, 0, 0), width=.2)
            else:
                gray_dashes.hatch(page, rect, 3.0, (0, 0, 0))
            page.draw_rect(fitz.Rect(*rect), color=(0, 0, 0), width=.2 if rect in thin else .51)
        if gray:
            for k in range(3):
                page.draw_line((300, 250 + k * 5), (310, 250 + k * 5), color=(.408,) * 3, width=.283)
        page.set_rotation(rotation)
        doc.save(self.path)
        doc.close()

    def masonry(self, **fields):
        data = self.analyze(self.path, **fields)
        self.assertEqual(data['monolith'], [])
        rows = sorted((tuple(round(v) for v in shape(row['geometry']).bounds), round(shape(row['geometry']).area)) for row in data['masonry'])
        return rows, data['summary']['source_wall_cell_variant'].get('open_wall_cells')

    @staticmethod
    def rows(*groups):
        return sorted((tuple(round(v) for v in rect), round((rect[2] - rect[0]) * (rect[3] - rect[1]))) for group in groups for rect in group)

    def test_walls_and_pylons_are_masonry(self):
        self.sheet(walls=self.LONG)
        found, cells = self.masonry(**self.PROFILE)
        self.assertEqual(found, self.rows(self.LONG, self.PYLONS))
        self.assertEqual((cells['candidates'], cells['accepted']), (5, {'hatch': 5}))

    def test_rotated_page(self):
        # Угол подписи — на странице без поворота, стены — на показанной: (x, y) -> (400 - y, x).
        self.sheet(walls=self.LONG, rotation=90)
        self.assertEqual(self.masonry(**self.PROFILE)[0], self.rows([(400 - y1, x0, 400 - y0, x1) for x0, y0, x1, y1 in (*self.LONG, *self.PYLONS)]))

    def test_without_the_signatures_nothing_is_read_from_cells(self):
        self.sheet(walls=self.LONG)
        for fields in ({}, {'masonry_hatch_gray': [.408]}):
            with self.subTest(fields=fields):
                self.assertEqual(self.masonry(**fields), (self.rows(self.LONG), None))

    def test_gray_strokes_do_not_switch_the_cells_off(self):
        self.sheet(walls=self.LONG, gray=True)
        self.assertEqual(self.masonry(**self.PROFILE)[0], self.rows(self.LONG, self.PYLONS))

    def test_walls_with_thin_faces_are_found_beside_the_cells(self):
        # Тонкая линия — не грань ячейки; такие стены и без ячеек находит contour_walls.
        self.sheet(thin=self.LONG)
        self.assertEqual(self.masonry(**self.PROFILE)[0], self.rows(self.LONG, self.PYLONS))

    def test_opening_with_thin_jambs_is_not_masonry(self):
        self.sheet(walls=self.LONG, window=(180, 240))
        found, _ = self.masonry(**self.PROFILE)
        self.assertEqual(found, sorted([(self.rows(self.LONG[:1])[0][0], round(240 * 5.67)), *self.rows(self.LONG[1:], self.PYLONS)]))

    def test_walls_with_their_own_fills_are_left_to_them(self):
        self.sheet(walls=self.LONG, own_fill=True)
        found, cells = self.masonry(**self.PROFILE)
        self.assertEqual((cells['candidates'], cells['cells']['own_fill']), (0, 5))
        self.assertEqual(found, self.masonry(masonry_hatch_gray=[.408])[0])


if __name__ == '__main__':
    unittest.main()
