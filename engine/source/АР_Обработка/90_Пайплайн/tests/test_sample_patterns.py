"""Образцы кладки и монолита от легенды или щелчка до стен движка: рисунок штриховки, перо граней, отрицательный образец."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz
from shapely.geometry import box, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hatch_pattern as hp
import legend_samples as ls
import material_profiles as mp
import style_samples as ss

FONT = str(next((p for p in (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),) if p.is_file()), ''))
SCALE = 35.2778                   # мм в пункте: лист 1:100
GRAY, BLACK, VIOLET = (.5,) * 3, (0, 0, 0), (.145, 0, .29)
THIN, THICK = .24, .5


def lines(page, rect, degrees, step, color=GRAY, pen=.18):
    """Параллельные штрихи под углом, обрезанные рамкой."""
    region, slope = box(*rect), math.radians(degrees)
    along, across = (math.cos(slope), -math.sin(slope)), (math.sin(slope), math.cos(slope))
    centre, reach = ((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2), rect.width + rect.height
    for k in range(-int(reach / step), int(reach / step) + 1):
        x, y = centre[0] + k * step * across[0], centre[1] + k * step * across[1]
        cut = shape({'type': 'LineString', 'coordinates': [
            (x - reach * along[0], y - reach * along[1]), (x + reach * along[0], y + reach * along[1])]}).intersection(region)
        if cut.geom_type == 'LineString' and cut.length > .5:
            page.draw_line(*cut.coords, color=color, width=pen)


def diagonal(page, rect, color=GRAY, step=2.0):
    lines(page, rect, 45, step, color)


def slab(page, rect, color=GRAY):
    """Мелкий узор плит ПГП: штрихи нескольких направлений, но не уравновешенный крест утеплителя."""
    for degrees, step in ((0, 2.0), (30, 5.0), (90, 5.0), (135, 5.0)):
        lines(page, rect, degrees, step, color)


def zigzag(page, rect, color=GRAY):
    half, x, up = rect.height, rect.x0, True
    while x + half <= rect.x1 + 1e-6:
        page.draw_line((x, rect.y1 if up else rect.y0), (x + half, rect.y0 if up else rect.y1), color=color, width=.18)
        x, up = x + half, not up


def cross(page, rect, color=GRAY):
    half, x = rect.height * .7, rect.x0
    while x + half <= rect.x1 + 1e-6:
        page.draw_line((x, rect.y1), (x + half, rect.y0), color=color, width=.18)
        page.draw_line((x, rect.y0), (x + half, rect.y1), color=color, width=.18)
        x += half


def violet(page, rect):
    lines(page, rect, 45, 3.0, VIOLET, .28)


class Sheet:
    """План слева, условные обозначения справа."""

    def __init__(self, heading=True):
        self.document = fitz.open()
        self.page = self.document.new_page(width=700, height=600)
        self.names, self.rows = {}, 0
        self.page.draw_line((20, 590), (680, 590), color=BLACK, width=THICK)
        if heading:
            self.text(400, 290, 'Условные обозначения:')

    def text(self, x, y, value):
        self.page.insert_text((x, y), value, fontsize=8, fontname='F0', fontfile=FONT)

    def row(self, text, paint=None, gray=None, frame=THICK, step=30):
        rect = fitz.Rect(400, 300 + self.rows * step, 448, 310 + self.rows * step)
        self.rows += 1
        self.page.draw_rect(rect, color=None, fill=(1, 1, 1) if gray is None else (gray,) * 3)
        if paint:
            paint(self.page, rect)
        self.page.draw_rect(rect, color=BLACK, width=frame)
        self.text(460, rect.y1 - 1, text)
        return self

    def wall(self, name, paint=None, thickness_mm=200, pen=THICK, face=BLACK, gray=None, under=True):
        y = 40 + 35 * len(self.names)
        rect = fitz.Rect(60, y, 230, y + thickness_mm / SCALE)
        self.names[name] = rect
        if under:
            self.page.draw_rect(rect, color=None, fill=(1, 1, 1) if gray is None else (gray,) * 3)
        if paint:
            paint(self.page, rect)
        self.page.draw_rect(rect, color=face, width=pen)
        return self

    def legend(self, **options):
        return ls.profile(self.page, 0, 'x', **options)

    def click(self, *points, base=None):
        """points: (класс, x, y[, отрицательный])."""
        samples = {'schema': ss.SAMPLES_SCHEMA, 'page_index': 0, 'profile_id': 'x', 'profile_version': 1, 'samples': [
            {'class': name, 'x': x / 700, 'y': y / 600, **({'negative': True} if rest else {})} for name, x, y, *rest in points]}
        ss.validate_samples(samples)
        return ss.analyze(self.page, samples, base)

    def materials(self, style):
        """{стена: классы, которым движок отдал больше половины её площади}; сводка движка — в self.summary."""
        import pipeline
        import plan_layers
        context = {'pdf_page': 1, 'printed_sheet': '1', 'crop_pdf_display_pt': list(self.page.rect), 'plan_title': 'synthetic',
                   'calibration': {'mm_per_pdf_point': SCALE, 'status': 'dimension_checks_passed'},
                   'cladding_reference_color': [.9, .9, .9]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sheet.pdf'
            self.document.save(path)
            mp.set_operator_profile(style)
            try:
                with patch.object(pipeline, 'source', lambda: path):
                    data = plan_layers.analyze(False, view_context=context, window_bays=[], persist=False)
            finally:
                mp.clear_operator_profile()
        self.summary, found = data['summary'], {}
        for name, rect in self.names.items():
            region = box(*(rect * self.page.rotation_matrix).normalize())
            found[name] = {kind for kind in ('masonry', 'monolith', 'masonry_underlays_requiring_review')
                           for row in data[kind] if shape(row['geometry']).intersection(region).area > .5 * region.area}
        return found


MASONRY, MONOLITH, REVIEW = {'masonry'}, {'monolith'}, {'masonry_underlays_requiring_review'}


def codes(preview):
    return [row['code'] for row in preview['warnings']]


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class PatternOfTheSample(unittest.TestCase):
    """Находка 1 и отрицательный образец из находки 10."""

    def sheet(self, masonry=diagonal, insulation=zigzag, pen=THIN, row=True):
        sheet = Sheet().row('Стены из монолитного железобетона', gray=.7).row('Стены из газоблока 200мм', masonry)
        if row:
            sheet.row('Утеплитель минераловатные плиты', insulation)
        return sheet.wall('кладка', masonry, pen=pen).wall('утеплитель', insulation, 150, pen=pen).wall('монолит', gray=.7)

    def test_insulation_of_the_same_gray_is_not_masonry(self):
        for insulation in (zigzag, cross):
            for pen in (THIN, THICK):
                sheet = self.sheet(insulation=insulation, pen=pen)
                style, preview, _, _ = sheet.legend()
                with self.subTest(insulation=insulation.__name__, pen=pen):
                    self.assertEqual(codes(preview), [])
                    self.assertEqual([bool(s.get('negative')) for s in style['profile'][hp.FIELD]], [False, True])
                    self.assertEqual(sheet.materials(style), {'кладка': MASONRY, 'утеплитель': REVIEW, 'монолит': MONOLITH})

    def test_thin_faces_need_the_pattern_of_the_sample_without_an_insulation_row_too(self):
        sheet = self.sheet(row=False)
        style, _, _, _ = sheet.legend()
        self.assertEqual(sheet.materials(style), {'кладка': MASONRY, 'утеплитель': REVIEW, 'монолит': MONOLITH})

    def test_a_pattern_of_several_directions_is_read(self):
        sheet = self.sheet(masonry=slab, insulation=diagonal)
        style, _, _, _ = sheet.legend()
        self.assertEqual(sheet.materials(style), {'кладка': MASONRY, 'утеплитель': REVIEW, 'монолит': MONOLITH})

    def test_a_rotated_page_compares_the_strokes_as_drawn(self):
        """Рисунки отличаются поворотом на четверть: на странице с /Rotate 90 кладка и утеплитель не меняются местами."""
        def leaning(page, rect):
            lines(page, rect, 30, 2.0)

        def across(page, rect):
            lines(page, rect, 120, 2.0)
        for rotation in (0, 90, 180, 270):
            sheet = self.sheet(masonry=leaning, insulation=across)
            style, preview, _, _ = sheet.legend()
            sheet.page.set_rotation(rotation)
            with self.subTest(rotation=rotation):
                self.assertEqual(codes(preview), [])
                self.assertEqual(sheet.materials(style), {'кладка': MASONRY, 'утеплитель': REVIEW, 'монолит': MONOLITH})

    def test_a_pen_without_a_sample_is_reported(self):
        sheet = self.sheet()
        style, _, _, _ = sheet.legend()
        self.assertEqual(sheet.materials(style)['кладка'], MASONRY)
        self.assertNotIn('thin_face_pen_without_samples', sheet.summary)
        del style['profile'][hp.FIELD]
        self.assertEqual(sheet.materials(style)['кладка'], REVIEW)
        self.assertEqual(sheet.summary['thin_face_pen_without_samples'], .235)

    def test_a_pattern_that_cannot_be_told_apart_goes_to_review(self):
        sheet = self.sheet(insulation=diagonal, pen=THICK)
        style, preview, _, _ = sheet.legend()
        self.assertIn('conflict', codes(preview))
        self.assertEqual(sheet.materials(style)['кладка'], REVIEW)

    def test_a_wall_of_another_level_stays_out(self):
        for gray in (.5, .35):
            sheet = self.sheet().wall('чужой уровень', diagonal, face=(gray,) * 3)
            rect = sheet.names['чужой уровень']
            for y in (rect.y0, rect.y1):  # ось и край монолита вдоль граней
                sheet.page.draw_line((rect.x0, y), (rect.x1, y), color=BLACK, width=THIN)
            style, _, _, _ = sheet.legend()
            with self.subTest(gray=gray):
                found = sheet.materials(style)
                self.assertEqual((found['кладка'], found['чужой уровень']), (MASONRY, REVIEW))


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class PenOfTheFaces(unittest.TestCase):
    """Находка 2 и перо базового профиля из находки 10."""

    def sheet(self, frame, pen, paint=diagonal):
        return (Sheet().row('Стены из монолитного железобетона', gray=.7).row('Стены из газоблока 200мм', paint, frame=frame)
                .wall('кладка', paint, pen=pen).wall('кладка 2', paint, 100, pen=pen))

    def test_the_pen_comes_from_the_walls_and_not_from_the_frame_of_the_swatch(self):
        for frame, pen, expected in ((THICK, THIN, .235), (THIN, THICK, None)):
            sheet = self.sheet(frame, pen)
            style, _, _, _ = sheet.legend()
            with self.subTest(frame=frame, pen=pen):
                self.assertEqual(style['profile'].get('masonry_face_min_pen_pt'), expected)
                self.assertEqual(sheet.materials(style), {'кладка': MASONRY, 'кладка 2': MASONRY})

    def test_no_wall_of_the_sample_and_no_field(self):
        sheet = Sheet().row('Стены из монолитного железобетона', gray=.7).row('Стены из газоблока 200мм', diagonal, frame=THIN)
        self.assertNotIn('masonry_face_min_pen_pt', sheet.wall('утеплитель', zigzag, pen=THIN).legend()[0]['profile'])

    def test_a_black_sample_left_out_of_the_profile_gives_no_pen(self):
        style, preview, _, _ = self.sheet(THIN, THIN, lambda page, rect: diagonal(page, rect, BLACK)).legend()
        self.assertIn('masonry_hatch_black', codes(preview))
        self.assertNotIn('masonry_face_min_pen_pt', style['profile'])
        self.assertEqual(style['profile']['masonry_hatch_gray'], [])

    def test_a_sampled_masonry_drops_the_pen_and_the_patterns_of_the_base(self):
        base = self.sheet(THIN, THIN).legend()[0]
        self.assertIn(hp.FIELD, base['profile'])
        thick = Sheet().wall('кладка', diagonal)
        style, preview = thick.click(('masonry', 100, 43), base=base)
        self.assertNotIn('masonry_face_min_pen_pt', style['profile'])
        self.assertNotIn(hp.FIELD, style['profile'])
        self.assertNotIn('masonry_face_min_pen_pt', preview['field_sources'])
        kept, _ = Sheet().wall('монолит', gray=.6).click(('monolith', 100, 43), base=base)
        self.assertEqual(kept['profile'][hp.FIELD], base['profile'][hp.FIELD])


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class MonolithSample(unittest.TestCase):
    """Находки 3 и 4."""

    def masked(self):
        """Стены на общей белой маске этажа: своей заливки у них нет."""
        sheet = Sheet()
        sheet.page.draw_rect(fitz.Rect(40, 30, 250, 280), color=None, fill=(1, 1, 1))
        for name in ('кладка 1', 'кладка 2', 'кладка 3'):
            sheet.wall(name, diagonal, under=False)
        return sheet.wall('монолит', violet, under=False)

    def test_a_click_measures_the_hatch_under_it_and_not_the_mask(self):
        sheet = self.masked()
        wall = sheet.names['монолит']
        style, _ = sheet.click(('monolith', 145, (wall.y0 + wall.y1) / 2))
        signature, = style['profile']['concrete_hatch_signatures']
        self.assertEqual(signature['color'], list(VIOLET))
        self.assertAlmostEqual(signature['pitch_pt'], 3.0, delta=.05)

    def test_a_pattern_with_an_uneven_step_is_measured_on_the_swatch_of_the_legend(self):
        def triples(page, rect):
            """Три линии через 3 пт, до следующей тройки 8 пт; центр образца — между тройками."""
            middle, half = (rect.x0 + rect.x1) / 2, rect.height / 2
            for offset in [k * 14 + shift for k in range(-9, 9) for shift in (4, 7, 10)]:
                x = middle + offset * 2 ** .5
                if rect.x0 + half <= x <= rect.x1 - half:
                    page.draw_line((x - half, rect.y1), (x + half, rect.y0), color=VIOLET, width=.28)
        sheet = Sheet().row('Стены из монолитного железобетона', triples).wall('монолит', triples)
        style, _, _, _ = sheet.legend()
        signature, = style['profile']['concrete_hatch_signatures']
        self.assertAlmostEqual(signature['pitch_pt'], 3, delta=.02)
        self.assertEqual(sheet.materials(style), {'монолит': MONOLITH})
        self.assertIsNone(sheet.click(('monolith', 424, 305))[0])

    def test_a_click_on_an_empty_place_of_the_mask_is_rejected(self):
        for name, reason in (('monolith', 'no_fill_or_hatch_at_point'), ('masonry', 'no_hatch_at_point')):
            style, preview = self.masked().click((name, 145, 240))
            with self.subTest(name=name):
                self.assertIsNone(style)
                self.assertEqual([row['reason'] for row in preview['rejected_samples']], [reason])

    def test_the_gray_of_the_built_in_profile_is_not_a_measured_one(self):
        sheet = (Sheet().row('Стены из монолитного железобетона', violet).row('Стены из газоблока 200мм', diagonal)
                 .wall('монолит', violet).wall('помещение', gray=mp.default_profile()['monolith_fill_gray'][0]))
        style, _, _, _ = sheet.legend()
        self.assertEqual(style['profile']['monolith_fill_gray'], [])
        self.assertEqual(sheet.materials(style), {'монолит': MONOLITH, 'помещение': set()})

    def test_monolith_shown_by_a_fill_and_by_a_hatch_is_read_both_ways(self):
        sheet = (Sheet().row('Стены из монолитного железобетона', gray=.7).row('Стены монолитные железобетонные, бетон В40', violet)
                 .wall('заливка', gray=.7).wall('штриховка', violet))
        style, _, _, _ = sheet.legend()
        self.assertEqual(style['profile']['monolith_fill_gray'], [.7])
        self.assertEqual(sheet.materials(style), {'заливка': MONOLITH, 'штриховка': MONOLITH})

    def test_monolith_with_insulation_is_monolith(self):
        sheet = (Sheet().row('Наружная стена монолитная железобетонная с утеплением', gray=.5)
                 .row('Стены из газоблока 200мм', lambda page, rect: diagonal(page, rect, (.6,) * 3)).wall('монолит', gray=.5))
        style, _, _, _ = sheet.legend()
        self.assertEqual(style['profile']['monolith_fill_gray'], [.5])
        self.assertEqual(sheet.materials(style), {'монолит': MONOLITH})

    def test_rows_are_read_by_the_main_word_and_only_in_the_legend(self):
        """Находка 5: строка кладки упоминает монолит, у плана — выноска о монолите рядом с заливкой помещения."""
        sheet = (Sheet().row('Стены из монолитного железобетона', gray=.7)
                 .row('Перегородки из газобетона с креплением к монолитным стенам', diagonal)
                 .wall('монолит', gray=.7).wall('кладка', diagonal).wall('помещение', gray=.85, thickness_mm=900))
        sheet.page.draw_rect(fitz.Rect(400, 100, 440, 112), color=None, fill=(.85,) * 3)
        sheet.text(450, 109, 'Стена монолитная, отм. +3,300')
        style, _, _, _ = sheet.legend()
        self.assertEqual(style['profile']['monolith_fill_gray'], [.7])
        self.assertEqual(sheet.materials(style), {'монолит': MONOLITH, 'кладка': MASONRY, 'помещение': set()})

    def test_a_legend_without_a_measured_monolith_gives_no_profile(self):
        masonry = 'Стены из газоблока 200мм', diagonal
        for reason, sheet in (
                ('monolith_not_in_legend', Sheet().row(*masonry)),
                ('monolith_swatch_not_read', Sheet().row(*masonry).row('Стены из монолитного железобетона')),
                ('legend_block_not_found', Sheet(heading=False).row(*masonry).row('Стены из монолитного железобетона', gray=.7))):
            style, _, _, evidence = sheet.legend()
            with self.subTest(reason=reason):
                self.assertIsNone(style)
                self.assertEqual(evidence['refused'], reason)
                self.assertIn(reason, ls.REFUSALS)


@unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
class BlackAndGrayMasonry(unittest.TestCase):
    """Находка 6."""

    def black(self, page, rect):
        diagonal(page, rect, BLACK, 3.0)

    def test_both_are_read(self):
        sheet = (Sheet().row('Стены из монолитного железобетона', gray=.7).row('Стены из газоблока 200мм', diagonal)
                 .row('Стены из кирпича 120мм', self.black).wall('газоблок', diagonal).wall('кирпич', self.black, 120)
                 .wall('утеплитель', lambda page, rect: zigzag(page, rect, BLACK), 150).wall('монолит', gray=.7))
        style, preview, _, _ = sheet.legend()
        self.assertEqual(style['profile']['masonry_hatch_gray'], [.5])
        self.assertEqual([row['gray'] for row in style['profile'][hp.FIELD]], [.5, 0])
        self.assertIn('masonry_hatch_black', codes(preview))
        self.assertEqual(sheet.materials(style), {'газоблок': MASONRY, 'кирпич': MASONRY, 'утеплитель': set(), 'монолит': MONOLITH})

    def test_black_insulation_beside_black_masonry_is_a_negative_sample(self):
        def black_zigzag(page, rect):
            zigzag(page, rect, BLACK)
        sheet = (Sheet().row('Стены из монолитного железобетона', gray=.7).row('Стены из газоблока 200мм', diagonal)
                 .row('Стены из кирпича 120мм', self.black).row('Утеплитель минераловатные плиты', black_zigzag)
                 .wall('кирпич', self.black, 120).wall('утеплитель', black_zigzag, 150))
        style, _, _, _ = sheet.legend()
        self.assertEqual([(row['gray'], bool(row.get('negative'))) for row in style['profile'][hp.FIELD]],
                         [(.5, False), (0, True), (0, False)])
        self.assertEqual(sheet.materials(style), {'кирпич': MASONRY, 'утеплитель': set()})

    def test_an_unmeasured_black_pattern_is_named_as_not_read(self):
        sheet = Sheet().wall('газоблок', diagonal)
        lines(sheet.page, fitz.Rect(300, 40, 340, 60), 45, 3.0, BLACK)  # штриховка без своей заливки
        style, preview = sheet.click(('masonry', 145, 43), ('masonry', 320, 50))
        self.assertNotIn(hp.FIELD, style['profile'])
        message, = (row['message'] for row in preview['warnings'] if row['code'] == 'masonry_hatch_black')
        self.assertIn('стены этого материала не прочитаны', message)


class PatternField(unittest.TestCase):
    SAMPLE = {'gray': .5, 'directions': [0.0] * 3 + [1.0] + [0.0] * 8, 'density_per_pt': .5}

    def check(self, value):
        body = {field: mp.default_profile()[field] for field in mp.OPERATOR_FIELDS}
        return mp.validate_operator_profile({'schema': mp.STYLE_SCHEMA, 'id': 'x', 'version': 1, 'profile': {**body, hp.FIELD: value}})

    def test_the_field_is_optional_and_checked(self):
        good = [self.SAMPLE, {**self.SAMPLE, 'negative': True}]
        self.assertEqual(self.check(good)[hp.FIELD], good)
        for bad in ({}, [{}], [self.SAMPLE] * 17, [{**self.SAMPLE, 'gray': 2}], [{**self.SAMPLE, 'directions': [1.0]}],
                    [{**self.SAMPLE, 'directions': [.5] * 12}], [{**self.SAMPLE, 'density_per_pt': 0}],
                    [{**self.SAMPLE, 'negative': 1}], [{**self.SAMPLE, 'pen': .2}]):
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, self.check, bad)

    def test_a_pattern_is_compared_as_drawn_and_turned_by_a_quarter(self):
        region = box(0, 0, 60, 6)

        def pattern(degrees, step=2.0):
            slope = math.radians(degrees)
            strokes = [([(x - 9 * math.cos(slope), 3 + 9 * math.sin(slope)), (x + 9 * math.cos(slope), 3 - 9 * math.sin(slope))], .5)
                       for x in [k * step for k in range(-5, 40)]]
            return hp.measure(region, strokes)
        sample = hp.as_sample(pattern(45), .5)
        for degrees, step, expected in ((45, 2.0, hp.SAMPLE), (135, 2.0, hp.SAMPLE), (75, 2.0, None), (45, 6.0, None)):
            with self.subTest(degrees=degrees, step=step):
                self.assertEqual(hp.judge(pattern(degrees, step), [sample]), expected)
        self.assertEqual(hp.judge(pattern(45), [{**sample, 'negative': True}]), hp.NEGATIVE)
        self.assertEqual(hp.judge(pattern(45), [sample, {**sample, 'negative': True}]), hp.AMBIGUOUS)
        self.assertIsNone(hp.judge(None, [sample]))


if __name__ == '__main__':
    unittest.main()
