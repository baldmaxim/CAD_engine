"""Style samples from the legend of a synthetic sheet."""
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hatch_pattern as hp
import legend_samples as ls
import material_profiles as mp
import plan_layers as pl
import style_samples as ss

FONT = str(next((p for p in (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),) if p.is_file()), ''))


def hatch(page, rect, color, step=3.0, pen=.24):
    x = rect.x0 - rect.height
    while x < rect.x1:
        a = fitz.Point(max(x, rect.x0), rect.y1 - max(0, rect.x0 - x))
        b = fitz.Point(min(x + rect.height, rect.x1), rect.y1 - (min(x + rect.height, rect.x1) - x))
        if b.x > a.x:
            page.draw_line(a, b, color=color, width=pen)
        x += step


def titled():
    document = fitz.open()
    page = document.new_page(width=600, height=400)
    page.insert_text((60, 285), 'Условные обозначения:', fontsize=8, fontname='F0', fontfile=FONT)
    return document


def sheet(monolith=.5, face_pen=.24, monolith_swatch=True):
    document = titled()
    page = document[0]
    wall = fitz.Rect(100, 100, 220, 105.6)
    page.draw_rect(wall, color=None, fill=(1, 1, 1))
    hatch(page, wall, (.5, .5, .5))
    page.draw_rect(wall, color=(0, 0, 0), width=face_pen)
    rows = ((300, 'Стены из монолитного железобетона'), (330, 'Стены из газоблока 100/200мм'))
    for y, text in rows:
        page.insert_text((120, y + 9), text, fontsize=8, fontname='F0', fontfile=FONT)
    if monolith_swatch:
        page.draw_rect(fitz.Rect(60, 300, 108, 310), color=(0, 0, 0), fill=(monolith,) * 3, width=.24)
    swatch = fitz.Rect(60, 330, 108, 340)
    page.draw_rect(swatch, color=None, fill=(1, 1, 1))
    hatch(page, swatch, (.5, .5, .5))
    page.draw_rect(swatch, color=(0, 0, 0), width=.35)
    return document


def door(page, x, y, pen, radius=25.5):
    k = .5523 * radius
    shape = page.new_shape()
    shape.draw_bezier((x + radius, y), (x + radius, y - k), (x + k, y - radius), (x, y - radius))
    shape.finish(color=(0, 0, 0), width=pen)
    shape.commit()
    page.draw_line((x, y), (x, y - radius), color=(0, 0, 0), width=pen)


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class LegendSamples(unittest.TestCase):
    def profile(self, document, mm_per_pt=None):
        style, preview, _, evidence = ls.profile(document[0], 0, 'x', mm_per_pt)
        return style, preview, evidence

    def test_monolith_gray_hatch_gray_and_face_pen_come_from_the_swatches(self):
        style, _, _ = self.profile(sheet())
        body = style['profile']
        self.assertEqual(body['monolith_fill_gray'], [.5])
        self.assertEqual(body['masonry_hatch_gray'], [.5])
        self.assertAlmostEqual(body['masonry_face_min_pen_pt'], .235, places=3)
        mp.validate_operator_profile(style)

    def test_ordinary_face_pen_adds_no_field(self):
        style, _, _ = self.profile(sheet(face_pen=.5))
        self.assertNotIn('masonry_face_min_pen_pt', style['profile'])

    def test_black_plate_is_not_a_swatch(self):
        _, evidence = ls.collect(sheet(monolith=0.0)[0], 0, 'x')
        self.assertIsNone(next(r for r in evidence['rows'] if r['class'] == 'monolith')['swatch'])

    def test_monolith_without_a_swatch_writes_no_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf = Path(folder) / 'a.pdf'
            sheet(monolith_swatch=False).save(pdf)
            self.assertEqual(ls.main(['--pdf', str(pdf), '--page', '0', '--out', folder]), 2)
            self.assertFalse((Path(folder) / 'style_profile.json').exists())
            self.assertIn('monolith_swatch_not_read', (Path(folder) / 'legend.json').read_text(encoding='utf-8'))

    def test_frame_of_a_swatch_is_not_a_hatch(self):
        # A sparse black hatch in a gray frame drawn twice: the gray of the frame must not become the hatch of masonry.
        for shift in (0, .04, .2):
            document = titled()
            page = document[0]
            page.draw_rect(fitz.Rect(60, 300, 108, 310), color=(0, 0, 0), fill=(.7,) * 3, width=.24)
            for y, text in ((309, 'Стены из монолитного железобетона'), (339, 'Стены из камня Полигран 130 мм')):
                page.insert_text((120, y), text, fontsize=8, fontname='F0', fontfile=FONT)
            swatch = fitz.Rect(60, 330, 108, 337)
            page.draw_rect(swatch, color=None, fill=(1, 1, 1))
            hatch(page, swatch, (0, 0, 0), step=12.0, pen=.283)
            for a, b in ((swatch.tl, swatch.tr), (swatch.bl, swatch.br)):
                for offset in (0, shift):
                    page.draw_line((a.x, a.y + offset), (b.x, b.y + offset), color=(.502,) * 3, width=.567)
            style, preview, _ = self.profile(document)
            with self.subTest(shift=shift):
                # Black is the ink of the wall faces too: it is reported and stays out of the profile (sheet 341 lost every wall).
                self.assertEqual(style['profile']['masonry_hatch_gray'], [])
                self.assertIn('masonry_hatch_black', [row['code'] for row in preview['warnings']])

    def test_concrete_pattern_is_measured_on_the_whole_swatch(self):
        # Triples of lines 3 pt apart, 8 pt between the triples; the centre of the swatch stands between two triples, so
        # within 6 pt of it there are two lines only.
        document = sheet(monolith_swatch=False)
        page = document[0]
        swatch = fitz.Rect(60, 300, 108, 310)
        page.draw_rect(swatch, color=None, fill=(1, 1, 1))
        for offset in (4, 7, 10, 18, -4, -7, -10, -18):
            middle = 84 + offset * 2 ** .5  # where the diagonal crosses the middle line of the swatch
            page.draw_line((middle - 5, 310), (middle + 5, 300), color=(.145, 0, .29), width=.283)
        style, _, _ = self.profile(document)
        signature, = style['profile']['concrete_hatch_signatures']
        self.assertAlmostEqual(signature['angle_deg'], 135, delta=.5)
        self.assertAlmostEqual(signature['pitch_pt'], 3, delta=.02)
        self.assertIsNone(ss._hatch_signature(ss.Sheet(page), 84, 305))

    def test_doors_of_two_pens_are_all_admitted(self):
        document = sheet()
        for x, pen, count in ((40, .12, 6), (330, .35, 3), (480, .5, 2)):
            for k in range(count):
                door(document[0], x + 45 * (k % 6), 60, pen)
        style, _, evidence = self.profile(document, 35.2778)
        self.assertEqual(style['profile']['door_pen_max_width'], .4)  # two doors with the pen .5 are not a convention
        self.assertEqual(evidence['door_samples'], 8)

    def test_a_rotated_page_gives_the_same_profile(self):
        expected = self.profile(sheet())[0]['profile']
        for rotation in (90, 180, 270):
            source = sheet()
            width, height = (400, 600) if rotation % 180 else (600, 400)
            document = fitz.open()
            page = document.new_page(width=width, height=height)
            page.show_pdf_page(page.rect, source, 0, rotate=rotation)
            page.set_rotation(rotation)
            style, _, evidence = self.profile(document)
            with self.subTest(rotation=rotation):
                self.assertEqual([row['class'] for row in evidence['rows']], ['monolith', 'masonry'])
                body = {**style['profile'], 'masonry_hatch_samples': None}
                self.assertEqual(body, {**expected, 'masonry_hatch_samples': None})
                turned, = style['profile']['masonry_hatch_samples']
                self.assertAlmostEqual(turned['density_per_pt'], expected['masonry_hatch_samples'][0]['density_per_pt'], places=2)


class RowClass(unittest.TestCase):
    def test_the_main_word_names_the_class(self):
        for text, expected in (
                ('- Стены из монолитного железобетона (см. раздел КЖ)', 'monolith'),
                ('Наружная стена монолитная железобетонная с утеплением', 'monolith'),
                ('Стена с утеплителем из минераловатных плит, монолитная', 'monolith'),
                ('Стена с облицовкой монолитная', 'monolith'),
                ('Утепленные стены из монолитного железобетона', 'monolith'),
                ('Стены из монолитного железобетона с облицовкой кирпичом', 'monolith'),
                ('Перегородки из газобетона с креплением к монолитным стенам', 'masonry'),
                ('Кладка по существующей монолитной плите из кирпича', 'masonry'),
                ('Облицовка монолитных стен кирпичом', 'masonry'),
                ('Стены шахт из газобетонных блоков', 'masonry'),
                ('Гипсовые пазогребневые плиты - 80мм', 'masonry'),
                ('Утеплитель 150мм стен из газобетона', 'insulation'),
                ('Теплоизоляция монолитных стен', 'insulation'),
                ('Минераловатные плиты', 'insulation'), ('Теплоизоляция 150мм', 'insulation'),
                ('Крепление перегородок из газобетона к монолитным стенам', 'other'),
                ('Отверстия в монолитных стенах', 'other'),
                ('Гидроизоляция монолитных стен', 'other'),
                ('Плита монолитная, отм. +3,300', 'other'),
                ('Плиты перекрытия, засыпка керамзитом', 'other'),
                ('Железобетонные перемычки в стенах из газобетона', 'other'),
                ('Инженерные шахты', 'shaft'), ('Перегородки сантехнические', None), ('Марка помещения', None)):
            with self.subTest(text=text):
                self.assertEqual(ls._row_class(text), expected)


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class LegendBlock(unittest.TestCase):
    def page(self, rows, heading=None):
        """rows: (x of the swatch, y, width of the swatch, text, gray); the text stands 12 pt to the right of the swatch."""
        page = fitz.open().new_page(width=800, height=600)
        if heading:
            page.insert_text(heading, 'Условные обозначения', fontsize=8, fontname='F0', fontfile=FONT)
        for x, y, width, text, gray in rows:
            page.draw_rect(fitz.Rect(x, y, x + width, y + 10), color=None, fill=(gray,) * 3)
            page.insert_text((x + 60, y + 9), text, fontsize=8, fontname='F0', fontfile=FONT)
        return page

    LEGEND = ((400, 300, 48, 'Стены из монолитного железобетона', .5), (400, 330, 48, 'Стены из газоблока 200мм', .9),
              (400, 360, 48, 'Утеплитель', .8))
    NOTES = (100, 120, 40, 'Стена монолитная, см. КЖ', .85), (420, 420, 40, 'Стена монолитная, см. КЖ', .85)

    def test_only_rows_of_the_block_are_read(self):
        for heading, block in (((400, 290), 'heading'), (None, 'swatch_column')):
            _, evidence = ls.collect(self.page((*self.NOTES, *self.LEGEND), heading), 0, 'x')
            with self.subTest(block=block):
                self.assertEqual(evidence['block'], block)
                self.assertEqual([(row['class'], row['swatch'][:2]) for row in evidence['rows']],
                                 [('monolith', [400, 300]), ('masonry', [400, 330]), ('insulation', [400, 360])])

    def test_two_swatches_or_distant_ones_are_not_a_block(self):
        apart = [(x, 100 + 90 * n, width, text, gray) for n, (x, _, width, text, gray) in enumerate(self.LEGEND)]
        for rows in (self.LEGEND[:2], apart):
            samples, evidence = ls.collect(self.page(rows), 0, 'x')
            self.assertIsNone(samples)
            self.assertEqual((evidence['rows'], evidence['refused']), ([], 'legend_block_not_found'))

    def test_a_broken_line_is_one_row_and_its_swatch_is_taken_once(self):
        page = self.page(((400, 300, 48, 'Стены из монолитного железобетона', .5),), (400, 290))
        page.draw_rect(fitz.Rect(400, 330, 448, 350), color=None, fill=(.9,) * 3)
        page.insert_text((460, 339), ['Перегородки из газобетона с креплением к', 'монолитным стенам'],
                         fontsize=8, fontname='F0', fontfile=FONT)
        _, evidence = ls.collect(page, 0, 'x')
        self.assertEqual([row['class'] for row in evidence['rows']], ['monolith', 'masonry'])


class SampleFaceRule(unittest.TestCase):
    SAMPLES = [{'gray': .5, 'directions': [0.0] * 9 + [1.0, 0.0, 0.0], 'density_per_pt': .5}]
    ACCEPTANCE = {'min_area_mm2': 3000, 'min_hatch_lines': 2, 'min_hatch_density': .002}

    def candidate(self, rule, width=80, density=.02, pattern=hp.SAMPLE):
        return pl.thin_face_candidate(1e5, width, density, None, [0, 0, 0], 35.28, self.ACCEPTANCE, rule, pattern)

    def test_rule_comes_only_from_a_thin_pen_of_the_profile(self):
        self.assertIsNone(mp.thin_faces_rule({}, {}))
        self.assertIsNone(mp.thin_faces_rule({'masonry_face_min_pen_pt': .27, hp.FIELD: self.SAMPLES}, {}))
        self.assertIsNone(mp.thin_faces_rule({'masonry_face_min_pen_pt': .235}, {}))  # nothing to compare a wall with
        built_in = {'min_face_width_pt': .23}
        self.assertIs(mp.thin_faces_rule({'masonry_face_min_pen_pt': .2}, {'thin_faces': built_in}), built_in)

    def test_pen_of_the_profile_is_checked(self):
        body = {field: mp.default_profile()[field] for field in mp.OPERATOR_FIELDS}
        for pen, good in ((.235, True), (1, True), (0, False), (-.2, False), (1.5, False), ('0.2', False), (True, False)):
            style = {'schema': mp.STYLE_SCHEMA, 'id': 'x', 'version': 1, 'profile': {**body, 'masonry_face_min_pen_pt': pen}}
            with self.subTest(pen=pen):
                if good:
                    self.assertEqual(mp.validate_operator_profile(style)['masonry_face_min_pen_pt'], pen)
                else:
                    self.assertRaises(ValueError, mp.validate_operator_profile, style)

    def test_wall_width_and_hatch_density_still_decide(self):
        rule = mp.thin_faces_rule({'masonry_face_min_pen_pt': .235, hp.FIELD: self.SAMPLES}, {})
        self.assertTrue(self.candidate(rule))
        self.assertFalse(self.candidate(rule, width=40))
        self.assertFalse(self.candidate(rule, width=500))
        self.assertFalse(self.candidate(rule, density=.001))
        self.assertFalse(self.candidate(rule, pattern=None))
        self.assertFalse(self.candidate(rule, pattern=hp.AMBIGUOUS))
        self.assertFalse(self.candidate(None))


if __name__ == '__main__':
    unittest.main()
