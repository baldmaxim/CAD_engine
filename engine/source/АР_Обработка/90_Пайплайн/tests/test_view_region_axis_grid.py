"""Область плана растёт до сетки осей: отдельно стоящие пилоты вокруг ядра остаются в виде."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import architecture_transfer as at
import material_profiles as mp
import pipeline as p
import view_regions as vr
from test_axis_scale import NOMINAL, read, sheet
from test_black_hatch_sheet_with_gray_dashes import SIGNATURE, hatch, style
from test_legend_samples import FONT

SCALE = 35.28
CORE = [400, 300, 600, 400]
BLACK = (0, 0, 0)


def grid(xs=(100, 900), ys=(100, 600)):
    return {'accepted': True, 'axes': {'X': [{'pos_pt': x} for x in xs], 'Y': [{'pos_pt': y} for y in ys]}}


def column(page, x, y, width=10, height=25, ink=BLACK, pitch=4.5):
    """Пилон: каждая грань — свой путь с плоским прямоугольником, внутри штриховка железобетона."""
    corners = [(x, y), (x + width, y), (x + width, y + height), (x, y + height), (x, y)]
    for a, b in zip(corners, corners[1:]):
        page.draw_line(a, b, color=BLACK, width=.51)
    if ink:
        hatch(page, (x, y, x + width, y + height), pitch, ink)


class ExtendToAxisGrid(unittest.TestCase):
    def setUp(self):
        self.page = fitz.open().new_page(width=1000, height=700)
        self.region = {'core': CORE, 'crop': [336, 236, 664, 464], 'method': 'structural_stroke_components', 'approved': False}

    def extend(self, axes=None, region=None):
        return vr.extend_to_axis_grid(region or self.region, axes or grid(), self.page, self.page.get_drawings(), SCALE, [SIGNATURE])

    def assertCore(self, region, expected):
        for value, wanted in zip(region['core'], expected, strict=True):
            self.assertAlmostEqual(value, wanted, delta=.1)

    def test_columns_on_the_outer_axes_join_the_view(self):
        column(self.page, 95, 95)
        column(self.page, 895, 595)
        region = self.extend()
        self.assertCore(region, (95, 95, 905, 620))
        self.assertEqual(region['extended_to_axis_grid']['core_before'], CORE)
        self.assertTrue(fitz.Rect(region['crop']).contains(fitz.Rect(region['core'])))

    def test_lines_without_the_concrete_hatch_do_not_grow_the_region(self):
        column(self.page, 95, 95, ink=None)                         # столбец таблицы в пустом углу сетки
        column(self.page, 700, 420, 190, 170, ink=None)             # и сама таблица
        column(self.page, 895, 595, ink=(.5, .5, .5))               # узел с другой штриховкой
        column(self.page, 95, 595, pitch=30)                        # одна черта — не штриховка
        self.assertIs(self.extend(), self.region)

    def test_dash_dot_hatch_in_the_ink_of_the_legend(self):
        # Столб террасы 341: в нём помещаются две линии штрихпунктира, до граней доходят разные куски одной линии.
        dash_dot = ((0, .4), (.5, .52), (.6, 1))
        for sums, pieces, grown in (((198, 204.4, 210.8), dash_dot, True), ((198, 204.4), dash_dot, True),
                                    ((204.4,), dash_dot, False), ((198, 204.4), ((0, 1),), False)):
            self.setUp()
            column(self.page, 95, 95, 10, 13, ink=None)
            for total in sums:
                x0, x1 = max(95, total - 108), min(105, total - 95)
                for a, b in ((x0 + (x1 - x0) * start, x0 + (x1 - x0) * end) for start, end in pieces):
                    self.page.draw_line((a, total - a), (b, total - b), color=SIGNATURE['color'], width=.283)
            with self.subTest(lines=len(sums), pieces=len(pieces)):
                self.assertEqual(self.extend() is not self.region, grown)

    def test_dots_beside_one_face_are_not_lines_of_the_hatch(self):
        column(self.page, 95, 95, ink=None)
        for k in range(5):
            self.page.draw_line((95.1, 100 + 4 * k), (95.2, 99.9 + 4 * k), color=BLACK, width=.283)
        self.assertIs(self.extend(), self.region)

    def test_frame_around_a_column_is_not_a_part_of_it(self):
        column(self.page, 60, 60, 80, 100, ink=None)
        column(self.page, 95, 95)
        self.assertCore(self.extend(grid(xs=(80, 900), ys=(80, 600))), (95, 95, 600, 400))

    def test_hatched_node_outside_the_grid_does_not_grow_the_region(self):
        column(self.page, 100, 660)
        self.assertIs(self.extend(), self.region)

    @unittest.skipUnless(FONT, 'нет шрифта с кириллицей')
    def test_legend_in_the_corner_of_the_grid_does_not_grow_the_region(self):
        column(self.page, 760, 480, 28, 14)
        self.assertCore(self.extend(), (400, 300, 788, 494))        # тот же образец без заголовка — конструкция
        self.page.insert_text((770, 460), 'Условные обозначения', fontsize=9, fontname='F0', fontfile=FONT)
        self.assertIs(self.extend(), self.region)

    def test_grid_that_does_not_hold_the_plan_is_not_its_grid(self):
        column(self.page, 895, 595)
        self.assertIs(self.extend(grid(xs=(700, 950))), self.region)

    def test_rotated_page(self):
        # Угол подписи — на странице без поворота, область и сетка — на показанной.
        column(self.page, 95, 95)
        self.page.set_rotation(90)
        shown = p.displayed_rect(self.page, fitz.Rect(95, 95, 105, 120))
        core = p.displayed_rect(self.page, fitz.Rect(CORE))
        region = self.extend(grid(xs=(100, 600), ys=(100, 900)), {**self.region, 'core': list(core), 'crop': list(core)})
        self.assertCore(region, core | shown)


class SmallCore(unittest.TestCase):
    """Ядро намного меньше сетки: axis_scale.decide не принимает сетку для вида, и масштаб берут размерные цепочки."""
    def setUp(self):
        self.doc, self.page, (xs, ys) = sheet()
        for x, y in ((xs[0], ys[0]), (xs[-1], ys[-1])):
            column(self.page, x - 5, y - 5)
        self.grown = (xs[0] - 5, ys[0] - 5, xs[-1] + 5, ys[-1] + 20)
        self.region = {'core': [700, 450, 900, 560], 'crop': [636, 386, 964, 624], 'method': 'structural_stroke_components', 'approved': False}
        mp.set_operator_profile(style(concrete_hatch_signatures=[SIGNATURE]))
        self.addCleanup(mp.clear_operator_profile)

    def grow(self, scale=NOMINAL, region=None, page=None):
        page = page or self.page
        return at.grown_region(region or self.region, read(page, self.region['crop']), page, page.get_drawings(), scale, [])

    def test_grid_refused_for_its_size_is_read_without_the_view(self):
        view = read(self.page, self.region['crop'])
        self.assertFalse(view['accepted'])
        self.assertIn('does not lie under the view', view['reason'])
        for value, wanted in zip(self.grow()['core'], self.grown, strict=True):
            self.assertAlmostEqual(value, wanted, delta=.1)

    def test_grid_of_another_scale_is_not_taken(self):
        self.assertIsNot(self.grow(NOMINAL * 1.004), self.region)
        self.assertIs(self.grow(NOMINAL * 1.006), self.region)

    def test_grid_that_fails_on_its_own_is_not_taken(self):
        _, page, _ = sheet(y_labels=False)
        column(page, 295, 245)
        self.assertIs(self.grow(page=page), self.region)

    def test_region_of_another_kind_or_without_the_hatch_of_a_legend_is_not_touched(self):
        for region in ({**self.region, 'method': 'source_structural_fill_extent_excluding_text_located_legend'},
                       {**self.region, 'analysis_crop': self.region['crop']}):
            self.assertIs(self.grow(region=region), region)
        mp.set_operator_profile(style())
        self.assertIs(self.grow(), self.region)

    def test_failed_reading_of_the_grid_leaves_the_region(self):
        with patch('axis_scale.read_axis_grid', side_effect=ZeroDivisionError):
            region = at.grown_region(self.region, None, self.page, self.page.get_drawings(), NOMINAL, [])
        self.assertEqual(region, {**self.region, 'axis_grid_extension_error': 'ZeroDivisionError'})

    def test_run_with_fixed_inputs_has_the_region_of_the_first_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'sheet.pdf'
            self.doc.save(path)
            run = {'source_sha256': p.digest(path), 'jobs': []}
            record = {'pdf_page': 1, 'title': 'synthetic', 'scale_labels': [], 'floors': []}
            seen = []

            def bays(page, drawings, core, context_crop, scale):
                seen[-1] += [list(core), list(context_crop), scale]
                raise RuntimeError('stop')

            def view(name, fixed=None):
                seen.append([])
                (root / name).mkdir()
                inputs = {'source_view_inputs': {'1:1': fixed}} if fixed else {}
                with fitz.open(path) as doc:
                    return at.run_view(doc[0], doc[0].get_drawings(), record, self.region, 1, {**run, **inputs, 'jobs': []}, root / name)

            with patch.object(p, 'source', lambda: path), patch.object(at, 'save_run', lambda *a: None), \
                    patch.object(at.sv, 'analyze', lambda *a, **k: {'status': 'needs_review'}), \
                    patch.object(at, 'choose_scale', lambda *a: (NOMINAL, 'dimension_chains', 'needs_review')), \
                    patch('source_profile_connections.prepare_from_pdf', lambda page, crop, **k: seen[-1].append(list(crop))), \
                    patch.object(at, 'fresh_bays', bays):
                first = view('first')
                crop = seen[0][0]
                # Свой `analysis_crop` повторного прогона остаётся главным.
                again = view('again', {'source_sha256': run['source_sha256'], 'mm_per_pdf_point': NOMINAL,
                                       'analysis_crop': [crop[0] + 1, *crop[1:]], 'scale_certificate_sha256': ''})
        self.assertIn('extended_to_axis_grid', first['source_region'])
        self.assertEqual(again['source_region'], first['source_region'])
        self.assertEqual(seen[1][1:], seen[0][1:])
        self.assertEqual(seen[1][0], [crop[0] + 1, *crop[1:]])


if __name__ == '__main__':
    unittest.main()
