"""Underground plan: walls hatched in black, columns in violet with gray marks, and parking places bordered by a gray dashed line.

The gray of the dashes falls into the default masonry hatch gray (0.408), so the engine took the sheet for a gray hatched one
and did not look for black hatched walls. The profile sampled from the legend says that the masonry hatch is black."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import material_profiles as mp
import pipeline
import plan_layers
import style_samples as ss
from shapely.geometry import LineString,box,shape

SCALE=35.27778                       # 1:100
VIOLET=(.145,0,.29)
WALLS=[(60,60,360,65.67),(60,200,360,205.67),(60,65.67,65.67,200),(354.33,65.67,360,200)]     # 200 mm
COLUMN=(150,110,164.17,138.35)       # 500 x 1000 mm
ROAD=(180,90,340,180)
SIGNATURE={'color':list(VIOLET),'pen':.283,'angle_deg':135.0,'pitch_pt':4.5}


def hatch(page,rect,pitch,color,pen=.283):
    x0,y0,x1,y1=rect;c=x0+y0+.3
    while c<x1+y1:
        cut=LineString([(x0-500,c-x0+500),(x1+500,c-x1-500)]).intersection(box(*rect))
        if cut.geom_type=='LineString'and cut.length>.2:page.draw_line(*cut.coords,color=color,width=pen)
        c+=pitch*math.sqrt(2)


def triangles(page,rect,count,color=(.62,.62,.62),side=2.0):
    for k in range(count):
        x,y=rect[0]+3+(k%2)*6,rect[1]+3+k*3
        for a,b in(((x,y),(x+side,y)),((x+side,y),(x+side/2,y+side*.8)),((x+side/2,y+side*.8),(x,y))):
            page.draw_line(a,b,color=color,width=.283)


def draw_walls(page):
    for rect in WALLS:
        page.draw_rect(fitz.Rect(*rect),color=None,fill=(1,1,1));hatch(page,rect,1.6,(0,0,0))
        page.draw_rect(fitz.Rect(*rect),color=(0,0,0),width=.51)


def draw_column(page,rect=COLUMN,marks=8,color=(.62,.62,.62)):
    page.draw_rect(fitz.Rect(*rect),color=None,fill=(1,1,1));hatch(page,rect,4.5,VIOLET);triangles(page,rect,marks,color)
    page.draw_rect(fitz.Rect(*rect),color=(0,0,0),width=.51)


def build(path,dashes=True,column=True):
    doc=fitz.open();page=doc.new_page(width=600,height=400)
    page.draw_rect(fitz.Rect(*ROAD),color=None,fill=(1,1,1));hatch(page,ROAD,4,(0,.27,.6))     # the driveway is hatched too
    draw_walls(page)
    if column:draw_column(page)
    if dashes:                       # borders of parking places: separate 300 mm strokes, 21 m in all
        for k in range(72):
            x,y=70+(k%24)*11.3,230+(k//24)*40;page.draw_line((x,y),(x+8.5,y),color=(.392,)*3,width=.283)
    doc.save(path);doc.close();return path


def style(**fields):
    body={field:mp.default_profile()[field]for field in mp.OPERATOR_FIELDS};body.update(fields)
    return {'schema':mp.STYLE_SCHEMA,'id':'legend','version':1,'profile':body}


class Sheet(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.addCleanup(mp.clear_operator_profile)
        self.path=Path(self.tmp.name)/'sheet.pdf'

    def analyze(self,path,**fields):
        mp.clear_operator_profile()
        if fields:mp.set_operator_profile(style(**fields))
        context={'pdf_page':1,'printed_sheet':'1','crop_pdf_display_pt':[0,0,600,400],'plan_title':'synthetic',
                 'calibration':{'mm_per_pdf_point':SCALE,'status':'dimension_checks_passed'},'cladding_reference_color':[.9,.9,.9]}
        with patch.object(pipeline,'source',lambda:path):
            return plan_layers.analyze(False,view_context=context,window_bays=[],persist=False)

    @staticmethod
    def area(rows):
        return sum(shape(row['geometry']).area for row in rows)


class BlackHatchedWalls(Sheet):
    WALLS_AREA=sum((x1-x0)*(y1-y0)for x0,y0,x1,y1 in WALLS)

    def test_gray_dashes_switch_the_black_hatched_walls_off(self):
        # The cause: the same sheet with and without the dashed borders, the default gray 0.408 in the profile.
        self.assertAlmostEqual(self.area(self.analyze(build(self.path,dashes=False,column=False))['masonry']),self.WALLS_AREA,delta=5)
        data=self.analyze(build(self.path,column=False))
        self.assertEqual(data['masonry'],[])
        self.assertEqual(data['summary']['source_wall_cell_variant']['hatched_face_strips']['status'],'not_run_sheet_masonry_is_grey_hatched')

    def test_profile_without_a_gray_masonry_hatch_finds_the_walls(self):
        data=self.analyze(build(self.path,column=False),masonry_hatch_gray=[])
        found=[shape(row['geometry'])for row in data['masonry']]
        self.assertAlmostEqual(sum(g.area for g in found),self.WALLS_AREA,delta=5)
        walls=[box(*rect).buffer(.1)for rect in WALLS]
        self.assertTrue(all(any(wall.covers(g)for wall in walls)for g in found),'проезд и границы машино-мест — не стены')
        self.assertEqual(data['monolith'],[])


class ConcretePatternMarks(Sheet):
    def column(self,marks_field,**draw):
        doc=fitz.open();page=doc.new_page(width=600,height=400);draw_column(page,**draw);doc.save(self.path);doc.close()
        fields={'concrete_hatch_signatures':[SIGNATURE],**({'concrete_hatch_pattern_marks':True}if marks_field else{})}
        return self.analyze(self.path,**fields)['monolith']

    def test_small_marks_outnumber_the_hatch_of_a_column(self):
        self.assertEqual(self.column(False),[])
        found,=self.column(True)
        self.assertAlmostEqual(shape(found['geometry']).area,(COLUMN[2]-COLUMN[0])*(COLUMN[3]-COLUMN[1]),delta=1)
        self.assertGreaterEqual(found['concrete_hatch_signature']['signature_share'],.9)

    def test_black_short_strokes_are_always_counted(self):
        self.assertEqual(self.column(True,color=(0,0,0)),[])

    def test_marks_longer_than_the_hatch_in_total_are_another_hatch(self):
        # A column and a thin gray hatched wall under one white fill: the region stays mixed.
        rect=(100,100,114,240);doc=fitz.open();page=doc.new_page(width=600,height=400)
        page.draw_rect(fitz.Rect(*rect),color=None,fill=(1,1,1));hatch(page,(100,100,114,128),4.5,VIOLET)
        hatch(page,(100,130,102.5,240),1.2,(.5,.5,.5));page.draw_rect(fitz.Rect(*rect),color=(0,0,0),width=.51)
        doc.save(self.path);doc.close()
        data=self.analyze(self.path,concrete_hatch_signatures=[SIGNATURE],concrete_hatch_pattern_marks=True)
        self.assertEqual(data['monolith'],[])

    def test_field_is_a_boolean(self):
        for value in(1,'yes',None):
            with self.subTest(value=value):self.assertRaises(ValueError,mp.validate_operator_profile,style(concrete_hatch_pattern_marks=value))


class SampledProfile(unittest.TestCase):
    def profile(self,samples,masonry=(0,0,0),monolith=VIOLET,base=None):
        doc=fitz.open();page=doc.new_page(width=600,height=400)
        for number,color in enumerate((monolith,masonry,(.5,.5,.5))):
            rect=(60,100+number*40,108,110+number*40);page.draw_rect(fitz.Rect(*rect),color=None,fill=(1,1,1));hatch(page,rect,2.5,color)
        rows=[{'class':name,'x':84/600,'y':(105+number*40)/400}for name,number in samples]
        document={'schema':ss.SAMPLES_SCHEMA,'page_index':0,'profile_id':'legend','profile_version':1,'samples':rows}
        made,_=ss.analyze(page,document,base);return made['profile']

    def test_black_masonry_sample_leaves_no_gray_of_the_default_profile(self):
        body=self.profile([('monolith',0),('masonry',1)])
        self.assertEqual(body['masonry_hatch_gray'],[]);self.assertIs(body['concrete_hatch_pattern_marks'],True)

    def test_gray_of_a_sample_or_of_the_given_base_stays(self):
        self.assertEqual(self.profile([('monolith',0),('masonry',1),('masonry',2)])['masonry_hatch_gray'],[.5])
        self.assertEqual(self.profile([('monolith',0),('masonry',1)],base=style(masonry_hatch_gray=[.7]))['masonry_hatch_gray'],[.7])
        self.assertEqual(self.profile([('monolith',0)])['masonry_hatch_gray'],mp.default_profile()['masonry_hatch_gray'])

    def test_black_concrete_signature_gets_no_marks_rule(self):
        self.assertNotIn('concrete_hatch_pattern_marks',self.profile([('monolith',0)],monolith=(0,0,0)))
        flagged=style(concrete_hatch_signatures=[SIGNATURE],concrete_hatch_pattern_marks=True)
        self.assertNotIn('concrete_hatch_pattern_marks',self.profile([('monolith',0)],monolith=(0,0,0),base=flagged))


if __name__=='__main__':unittest.main()
