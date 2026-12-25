"""Кладка точечным крапом: подпись крапа с образца легенды (профиль) и стена — две грани и крап между ними."""
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from shapely.affinity import scale as scale_geometry
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legend_samples as ls
import masonry_speckle as speckle
import masonry_thickness as mt
import material_profiles as mp
import style_samples as ss

FONT = str(next((p for p in (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),) if p.is_file()), ''))
SCALE = 35.0                      # мм в пункте: лист 1:100
BROWN, BLACK = (.42, .408, .329), (0, 0, 0)
PEN, FACE = .283, .51
DENSITY = .3                      # точек на пт2 бумаги
SIGNATURE = {'color': list(BROWN), 'pen': PEN, 'dots_per_pt2': DENSITY}
WALL = fitz.Rect(100, 100, 220, 105.4)      # 4200 x 190 мм


def dots(page, rect, color=BROWN, density=DENSITY, pen=PEN, triangles=True):
    """Крап: точки длиной 0,2 пт в случайных местах своей клетки и редкие треугольники той же краски."""
    rng = random.Random(7)
    step = 1 / math.sqrt(density)
    columns, lines = max(1, round(rect.width / step)), max(1, round(rect.height / step))
    for i in range(columns):
        for j in range(lines):
            x = rect.x0 + (i + rng.uniform(.15, .85)) * rect.width / columns
            y = rect.y0 + (j + rng.uniform(.15, .85)) * rect.height / lines
            page.draw_line((x, y), (x + .2, y), color=color, width=pen)
            if triangles and (i + j) % 9 == 0:
                corners = [(x, y), (x + .7, y), (x + .35, y + .6)]
                for a, b in zip(corners, corners[1:] + corners[:1]):
                    page.draw_line(a, b, color=color, width=pen)


def diagonals(page, rect, color, step, pen=PEN):
    x = rect.x0 - rect.height
    while x < rect.x1:
        a, b = max(x, rect.x0), min(x + rect.height, rect.x1)
        if b > a:
            page.draw_line((a, rect.y1 - (a - x)), (b, rect.y1 - (b - x)), color=color, width=pen)
        x += step


def body(page, rect, faces='tblr'):
    page.draw_rect(rect, color=None, fill=(1, 1, 1))
    for side, a, b in (('t', rect.tl, rect.tr), ('b', rect.bl, rect.br), ('l', rect.tl, rect.bl), ('r', rect.tr, rect.br)):
        if side in faces:
            page.draw_line(a, b, color=BLACK, width=FACE)


def new_page():
    document = fitz.open()
    page = document.new_page(width=600, height=400)
    page.draw_line((20, 380), (580, 380), color=BLACK, width=FACE)  # рамка листа: движку нужен хотя бы один чёрный штрих
    return document, page


def analyze(document, signatures, rotation=0):
    import pipeline
    import plan_layers
    template = mp.load_template()
    for profile in template['profiles']:
        if signatures is not None:
            profile[speckle.FIELD] = signatures
    page = document[0]
    page.set_rotation(rotation)
    context = {'pdf_page': 1, 'printed_sheet': '1', 'crop_pdf_display_pt': list(page.rect), 'plan_title': 'synthetic',
               'calibration': {'mm_per_pdf_point': SCALE, 'status': 'dimension_checks_passed'},
               'cladding_reference_color': [.9, .9, .9]}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'sheet.pdf'
        document.save(path)
        with patch.object(pipeline, 'source', lambda: path), patch.object(mp, 'load_template', lambda *_: template):
            return plan_layers.analyze(False, view_context=context, window_bays=[], persist=False)


def speckled(data):
    return [row for row in data['masonry'] if row['geometry_source'] == speckle.GEOMETRY_SOURCE]


class SpeckledWalls(unittest.TestCase):
    def wall(self, rect=WALL, faces='tblr', **ink):
        document, page = new_page()
        body(page, rect, faces)
        dots(page, rect, **ink)
        return document, page

    def test_two_faces_and_the_speckle_of_the_profile_are_a_wall(self):
        for rotation in (0, 90):
            with self.subTest(rotation=rotation):
                row, = speckled(analyze(self.wall()[0], [SIGNATURE], rotation))
                area = sum(abs(ss._shoelace(ring)) for ring in row['geometry']['coordinates'][:1])
                self.assertAlmostEqual(area, WALL.width * WALL.height, delta=1)
                self.assertGreater(len(row['hatch_lines']), 100)

    def test_without_the_field_nothing_is_added(self):
        data = analyze(self.wall()[0], None)
        self.assertEqual(speckled(data), [])
        self.assertNotIn('masonry_speckle', data['summary']['source_wall_cell_variant'])

    def test_another_ink_or_a_much_sparser_speckle_is_not_the_wall(self):
        for ink in ({'color': (.7, .3, .1)}, {'pen': .5}, {'density': .05}):
            with self.subTest(ink=ink):
                self.assertEqual(speckled(analyze(self.wall(**ink)[0], [SIGNATURE])), [])

    def test_dots_between_the_strokes_of_a_hatch_are_concrete(self):
        # The dots of concrete have the ink of the speckle; its strokes have the same ink or another one.
        for color in (BROWN, (0, 0, .5)):
            document, page = self.wall()
            diagonals(page, WALL, color, 3.0)
            with self.subTest(color=color):
                self.assertEqual(speckled(analyze(document, [SIGNATURE])), [])

    def test_a_single_stroke_of_the_same_ink_marks_a_small_piece_of_concrete(self):
        pier = fitz.Rect(100, 100, 108, 105.4)
        document, page = self.wall(pier)
        self.assertEqual(len(speckled(analyze(document, [SIGNATURE]))), 1)
        document, page = self.wall(pier)
        page.draw_line((101, 105), (106, 100.4), color=BROWN, width=PEN)
        self.assertEqual(speckled(analyze(document, [SIGNATURE])), [])

    def test_lines_across_a_wall_are_not_a_hatch(self):
        # Axes and leaders cross a wall in the same direction, but tens of points apart.
        document, page = self.wall()
        for x in range(110, 220, 25):
            page.draw_line((x, 60), (x, 140), color=(.67, .67, .67), width=.24)
        self.assertEqual(len(speckled(analyze(document, [SIGNATURE]))), 1)

    def test_a_floor_and_a_strip_with_one_face_are_not_walls(self):
        for rect, faces, reason in ((fitz.Rect(100, 100, 220, 150), 'tblr', 'wider_than_a_wall'),
                                    (fitz.Rect(100, 100, 120, 120), 'tblr', 'wider_than_a_wall'),
                                    (WALL, 'tlr', 'faces_not_drawn'), (WALL, '', 'faces_not_drawn')):
            data = analyze(self.wall(rect, faces)[0], [SIGNATURE])
            with self.subTest(rect=rect, faces=faces):
                self.assertEqual(speckled(data), [])
                self.assertEqual(data['summary']['source_wall_cell_variant']['masonry_speckle']['rejected'], {reason: 1})

    def test_a_fill_running_past_the_speckle_is_not_a_wall(self):
        # The white fill goes on through a doorway: the speckle ends where the wall ends.
        document, page = new_page()
        body(page, WALL)
        dots(page, fitz.Rect(WALL.x0, WALL.y0, WALL.x0 + 80, WALL.y1))
        self.assertEqual(speckled(analyze(document, [SIGNATURE])), [])

    def test_other_masonry_of_the_sheet_is_found_as_before(self):
        # The branch of black hatched underlays runs only while the sheet has no masonry: the speckle must not turn it off.
        # One hatched wall continues the speckled one: they stay apart, otherwise cad_walls would take both for one construction.
        next_wall = fitz.Rect(WALL.x1, WALL.y0, WALL.x1 + 120, WALL.y1)

        def hatched_sheet():
            document, page = self.wall()
            for rect in (next_wall, *(fitz.Rect(100, 150 + 20 * n, 220, 155.4 + 20 * n) for n in range(6))):
                body(page, rect)
                diagonals(page, rect, BLACK, 3.0)
            return document
        plain, named = analyze(hatched_sheet(), None), analyze(hatched_sheet(), [SIGNATURE])
        self.assertGreaterEqual(len(plain['masonry']), 7)
        row, = speckled(named)
        self.assertEqual([row['geometry'] for row in named['masonry'] if row not in speckled(named)],
                         [row['geometry'] for row in plain['masonry']])
        seam = min(shape(row['geometry']).distance(shape(other['geometry'])) for other in plain['masonry']) * SCALE
        self.assertAlmostEqual(seam, speckle.SEAM_MM, delta=.2)


    def test_the_seam_holds_in_the_thickness_layers_at_a_bevelled_corner(self):
        # Cells of concrete come with bevelled corners; masonry_thickness makes them square again.
        bevelled = Polygon([(0, 0), (100, 0), (100, 5.5), (0.2, 5.5), (0, 5.3)])
        for speckled_wall in (box(-100, 0, 0, 5.4), box(-20, 5.5, 20, 60)):
            rows = [{'geometry': mapping(speckled_wall), 'geometry_source': speckle.GEOMETRY_SOURCE},
                    {'geometry': mapping(bevelled), 'geometry_source': 'cells'}]
            speckle.keep_apart(rows, SCALE)
            in_mm = scale_geometry(unary_union([shape(row['geometry']) for row in rows]), SCALE, SCALE, origin=(0, 0))
            by_class, _ = mt.split_masonry(list(getattr(in_mm, 'geoms', [in_mm])))
            with self.subTest(wall=speckled_wall.bounds):
                self.assertEqual(shape(rows[1]['geometry']), bevelled)
                self.assertAlmostEqual(shape(rows[0]['geometry']).area, speckled_wall.area, delta=1)
                self.assertEqual(unary_union([part for parts in by_class.values() for part in parts]).geom_type, 'MultiPolygon')


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class SpeckleOfTheLegend(unittest.TestCase):
    SWATCH = 48, 10

    def legend(self, *rows):
        """rows: (text, painter of the swatch); a monolith row in front of them, without it there is no profile."""
        document, page = new_page()
        page.insert_text((60, 60), 'Условные обозначения', fontsize=8, fontname='F0', fontfile=FONT)
        page.draw_rect(fitz.Rect(60, 70, 60 + self.SWATCH[0], 80), color=BLACK, fill=(.7, .7, .7), width=.24)
        page.insert_text((120, 79), 'Стены из монолитного железобетона', fontsize=8, fontname='F0', fontfile=FONT)
        for n, (text, paint) in enumerate(rows):
            rect = fitz.Rect(60, 100 + 30 * n, 60 + self.SWATCH[0], 100 + 30 * n + self.SWATCH[1])
            page.insert_text((120, rect.y1 - 1), text, fontsize=8, fontname='F0', fontfile=FONT)
            page.draw_rect(rect, color=None, fill=(1, 1, 1))
            paint(page, rect)
            page.draw_rect(rect, color=(.5, .5, .5), width=.567)
        style, preview, _, evidence = ls.profile(page, 0, 'x')
        return style and style['profile'], preview, evidence

    MASONRY = 'Стены из блока керамзитобетонного ПСКЦ-190', dots

    def test_ink_and_density_come_from_the_swatch(self):
        for color in (BROWN, BLACK):
            profile, preview, _ = self.legend((self.MASONRY[0], lambda page, rect: dots(page, rect, color)))
            signature, = profile[speckle.FIELD]
            with self.subTest(color=color):
                self.assertTrue(speckle.same_ink(color, PEN, signature))
                self.assertAlmostEqual(signature['dots_per_pt2'], DENSITY, delta=.05)
                self.assertNotIn('masonry_hatch_black', [row['code'] for row in preview['warnings']])
                mp.validate_operator_profile({'schema': mp.STYLE_SCHEMA, 'id': 'x', 'version': 1, 'profile': profile})

    def test_a_speckle_of_another_class_is_not_masonry(self):
        hatched = ('Стены из газоблока 100мм', lambda page, rect: diagonals(page, rect, (.5, .5, .5), 3.0))
        for text in ('Стены из монолитного железобетона', 'Утеплитель минераловатные плиты', 'Плита пола из керамзитобетона',
                     'Плиты перекрытия, засыпка керамзитом'):
            profile, _, _ = self.legend(hatched, (text, dots))
            with self.subTest(text=text):
                self.assertEqual(profile['masonry_hatch_gray'], [.5])
                self.assertNotIn(speckle.FIELD, profile)

    def test_the_same_speckle_at_another_row_leaves_the_signature_out(self):
        hatched = ('Перегородки из газоблока 100мм', lambda page, rect: diagonals(page, rect, (.5, .5, .5), 3.0))
        for text in ('Стены из монолитного железобетона', 'Утеплитель минераловатные плиты', 'Засыпка керамзитом'):
            profile, preview, evidence = self.legend(self.MASONRY, hatched, (text, dots))
            with self.subTest(text=text):
                self.assertNotIn(speckle.FIELD, profile)
                self.assertIn('masonry_speckle_conflict', [row['code'] for row in preview['warnings']])
                self.assertEqual(len(evidence['speckle_conflicts']), 1)

    def test_another_speckle_or_a_hatch_with_dots_at_another_row_is_no_conflict(self):
        def concrete(page, rect):
            dots(page, rect, density=.1)
            diagonals(page, rect, BROWN, 4.0)
        for paint in (concrete, lambda page, rect: dots(page, rect, (.67, .62, .45))):
            profile, _, evidence = self.legend(self.MASONRY, ('Стены из монолитного железобетона', paint))
            self.assertEqual(len(profile[speckle.FIELD]), 1)
            self.assertNotIn('speckle_conflicts', evidence)

    def test_a_gray_halftone_stays_a_gray_hatch(self):
        profile, _, _ = self.legend(('Перегородки из ПГП 80мм', lambda page, rect: dots(page, rect, (.471,) * 3, 4.3, .24, False)))
        self.assertEqual(profile['masonry_hatch_gray'], [.471])
        self.assertNotIn(speckle.FIELD, profile)

    def test_a_hatch_with_dots_is_not_a_speckle(self):
        def concrete(page, rect):
            dots(page, rect)
            diagonals(page, rect, BROWN, 4.0)
        profile, _, _ = self.legend((self.MASONRY[0], concrete))
        self.assertNotIn(speckle.FIELD, profile or {})


class SpeckleField(unittest.TestCase):
    def test_the_field_is_optional_and_checked(self):
        base = {field: mp.default_profile()[field] for field in mp.OPERATOR_FIELDS}

        def check(value):
            return mp.validate_operator_profile({'schema': mp.STYLE_SCHEMA, 'id': 'x', 'version': 1, 'profile': {**base, speckle.FIELD: value}})
        self.assertEqual(check([SIGNATURE])[speckle.FIELD], [SIGNATURE])
        self.assertEqual(check([])[speckle.FIELD], [])
        for bad in (None, {}, [SIGNATURE] * 9, [{**SIGNATURE, 'pen': 0}], [{**SIGNATURE, 'dots_per_pt2': True}],
                    [{**SIGNATURE, 'color': [0, 0]}], [{**SIGNATURE, 'color': [0, 0, 2]}], [{**SIGNATURE, 'more': 1}], ['x']):
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, check, bad)


if __name__ == '__main__':
    unittest.main()
