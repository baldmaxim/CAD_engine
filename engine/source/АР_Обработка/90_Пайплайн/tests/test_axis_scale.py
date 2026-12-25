import math
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pymupdf as fitz
import axis_scale as ax

NOMINAL=100*25.4/72
X_SPANS=[4200,3600,5400,4800,3000,6000,4500,3900]
Y_SPANS=[4800,3300,5100,4200,3600]
X_ORIGIN,ROW_Y=300.,1000.
COLUMN_X,Y_ORIGIN=100.,250.
D=22.68


def _write(page,text,point,size=8,rotate=0):
    page.insert_text(point,text,fontsize=size,fontname='helv',rotate=rotate)


def _bubble(page,cx,cy,text,d=D,size=8,twice=False):
    n=24;pts=[(cx+d/2*math.cos(2*math.pi*k/n),cy+d/2*math.sin(2*math.pi*k/n))for k in range(n)]
    page.draw_polyline([*pts,pts[0]],color=(0,0,0),fill=(1,1,1))
    width=fitz.get_text_length(text,fontname='helv',fontsize=size)
    for _ in range(2 if twice else 1):_write(page,text,(cx-width/2,cy+size*.35),size)


def sheet(x_spans=X_SPANS,y_spans=Y_SPANS,*,scale=NOMINAL,x_marks=None,y_marks=None,skip_x=(),skip_y=(),x_labels=True,y_labels=True,
        twice=(),doubled=(),apartments=0,origin=(X_ORIGIN,Y_ORIGIN),gabarit=True,lines=True,end_offset=0.,
        page=None,row_y=ROW_Y,column_x=COLUMN_X,mark_d=D):
    """A plan sheet: a row of marks under the plan (vertical axes), a column of marks left of it (horizontal axes),
    dimension chains between the marks and the plan. Spans are in millimetres, `scale` is mm per point."""
    doc=None
    if page is None:doc=fitz.open();page=doc.new_page(width=1800,height=1300)
    x0,y0=origin;xs=[x0];ys=[y0]
    for v in x_spans:xs.append(xs[-1]+v/scale)
    for v in y_spans:ys.append(ys[-1]+v/scale)
    x_marks=x_marks or[str(i+1)for i in range(len(xs))]
    y_marks=y_marks or list('ABCDEFGH')[:len(ys)]
    top,bottom=ys[0]-30,ys[-1]
    for i,(x,mark)in enumerate(zip(xs,x_marks)):
        if i in skip_x:continue
        if lines:page.draw_line((x,row_y-mark_d/2),(x,top),color=(0,0,0),width=.3)
        text=mark*2 if mark in doubled else mark
        _bubble(page,x,row_y,text,d=mark_d,twice=mark in twice)
    for j,(y,mark)in enumerate(zip(ys,y_marks)):
        if j in skip_y:continue
        offset=end_offset if j==len(ys)-1 else 0.
        if lines:page.draw_line((column_x+offset+mark_d/2,y),(xs[-1]+30,y),color=(0,0,0),width=.3)
        _bubble(page,column_x+offset,y,mark,d=mark_d)
    # a plan wall so that the sheet is not empty
    page.draw_rect(fitz.Rect(xs[0]+20,ys[0]+20,xs[-1]-20,ys[-1]-20),color=(0,0,0),width=1.5)
    if x_labels:
        for a,b,v in zip(xs,xs[1:],x_spans):
            text=str(v);w=fitz.get_text_length(text,fontname='helv',fontsize=8)
            _write(page,text,((a+b)/2-w/2,bottom+60))
        if gabarit:
            text=str(sum(x_spans));w=fitz.get_text_length(text,fontname='helv',fontsize=8);_write(page,text,((xs[0]+xs[-1])/2-w/2,bottom+90))
    if y_labels:
        for a,b,v in zip(ys,ys[1:],y_spans):
            text=str(v);w=fitz.get_text_length(text,fontname='helv',fontsize=8)
            _write(page,text,(column_x+60,(a+b)/2+w/2),rotate=90)
        if gabarit:
            text=str(sum(y_spans));w=fitz.get_text_length(text,fontname='helv',fontsize=8);_write(page,text,(column_x+90,(ys[0]+ys[-1])/2+w/2),rotate=90)
    # apartment numbers: circles of a smaller diameter, scattered, more than the axis marks
    rng=random.Random(7)
    for k in range(apartments):
        _bubble(page,rng.uniform(x0+60,xs[-1]-60),rng.uniform(ys[0]+40,ys[-1]-40),str(rng.randint(1,150)),d=12.98,size=6)
    return doc,page,(xs,ys)


def read(page,crop=None,printed=(),**kwargs):
    return ax.read_axis_grid(page,page.get_drawings(),crop,printed,**kwargs)


class AxisGridTests(unittest.TestCase):
    def assertScale(self,grid,expected=NOMINAL):
        self.assertTrue(grid['accepted'],grid['reason'])
        self.assertAlmostEqual(grid['mm_per_pdf_point']/expected,1,delta=.001)

    def test_both_directions_give_the_scale(self):
        _,page,_=sheet()
        grid=read(page,printed=(100,))
        self.assertScale(grid)
        self.assertEqual(grid['control_intervals'],{'X':len(X_SPANS),'Y':len(Y_SPANS)})
        self.assertEqual([q['label']for q in grid['axes']['X']],[str(i+1)for i in range(len(X_SPANS)+1)])
        self.assertEqual(grid['printed_veto']['matches'],True)
        self.assertTrue(all(c['within_tolerance']for c in grid['controls']))
        for tag,total in(('X',sum(X_SPANS)),('Y',sum(Y_SPANS))):
            check=grid['gabarit_check'][tag]
            self.assertTrue(check['found'] and check['converges'])
            self.assertEqual((check['label_mm'],check['spans_sum_mm']),(total,total))

    def test_other_scale_is_measured_not_assumed(self):
        _,page,_=sheet(scale=2*NOMINAL)
        self.assertScale(read(page),2*NOMINAL)

    def test_apartment_numbers_do_not_win_by_their_number(self):
        _,page,_=sheet(apartments=60)
        marks=len(ax.find_bubbles(page,page.get_drawings()))
        self.assertGreater(marks,len(X_SPANS)+len(Y_SPANS)+2+40)
        grid=read(page)
        self.assertScale(grid)
        self.assertAlmostEqual(grid['diameter_pt'],D,delta=.2)
        self.assertGreater(len(grid['groups_tried']),1)

    def test_text_printed_twice_is_one_label(self):
        labels=[str(i+1)for i in range(len(X_SPANS)+1)]
        _,page,_=sheet(x_marks=labels,twice=('5','9'))
        grid=read(page);self.assertScale(grid)
        self.assertIn('9',[q['label']for q in grid['axes']['X']])

    def test_doubled_span_is_its_half(self):
        marks=[str(i+1)for i in range(8)]+['10']
        _,page,_=sheet(x_marks=marks,doubled=('10',))
        self.assertIn('1010',page.get_text())
        grid=read(page);self.assertScale(grid)
        self.assertIn('10',[q['label']for q in grid['axes']['X']])
        self.assertEqual(ax.normalize_mark('1010'),'10');self.assertIsNone(ax.normalize_mark('1011'))

    def test_a_missing_mark_never_doubles_the_scale(self):
        _,page,_=sheet(skip_x=(3,))
        grid=read(page)
        if grid['accepted']:self.assertAlmostEqual(grid['mm_per_pdf_point']/NOMINAL,1,delta=.001)
        else:self.assertTrue(grid['reason'])
        self.assertIsNone(grid['mm_per_pdf_point']if not grid['accepted']else None)

    def test_a_missing_mark_with_few_axes_is_refused(self):
        _,page,_=sheet(x_spans=X_SPANS[:4],skip_x=(2,))
        grid=read(page)
        self.assertFalse(grid['accepted']);self.assertIsNone(grid['mm_per_pdf_point'])

    def test_one_direction_only_is_refused(self):
        _,page,_=sheet(skip_y=tuple(range(len(Y_SPANS)+1)),y_labels=False)
        grid=read(page)
        self.assertFalse(grid['accepted']);self.assertIn('Y',grid['reason'])

    def test_too_few_controls_in_a_direction_are_refused(self):
        _,page,_=sheet(y_spans=Y_SPANS[:2])
        grid=read(page)
        self.assertFalse(grid['accepted'])

    def test_second_view_without_axes_does_not_get_a_foreign_scale(self):
        _,page,_=sheet()
        # a second view of the sheet at another scale, to the right of the grid, with its own dimension labels only
        for k,v in enumerate((2400,3000,2700)):
            _write(page,str(v),(1500+k*70,700))
        grid=read(page,[1450,500,1780,900])
        self.assertFalse(grid['accepted']);self.assertIsNone(grid['mm_per_pdf_point'])
        self.assertIn('another plan',grid['reason'])
        self.assertTrue(read(page,[200,150,1000,950])['accepted'])

    def test_view_narrower_than_the_grid_is_accepted(self):
        _,page,(xs,ys)=sheet()
        self.assertTrue(read(page,[xs[2],ys[1],xs[-2],ys[-2]])['accepted'])

    def test_panel_reads_only_marks_near_the_panel(self):
        _,page,_=sheet()
        self.assertFalse(read(page,[1450,500,1780,900],panel=True)['accepted'])
        self.assertTrue(read(page,[200,150,1400,1050],panel=True)['accepted'])

    def test_printed_scale_is_only_a_veto(self):
        _,page,_=sheet()
        veto=read(page,printed=(200,))
        self.assertFalse(veto['accepted']);self.assertEqual(veto['reason'],'printed_scale_mismatch')
        self.assertIsNone(veto['mm_per_pdf_point']);self.assertTrue(veto['printed_veto']['vetoed'])
        self.assertTrue(read(page,printed=())['accepted'])
        self.assertTrue(read(page,printed=(25,100))['accepted'])
        # the label alone never makes a source: a sheet without a grid and with a label gives nothing
        _,empty,_=sheet(x_spans=[],y_spans=[])
        self.assertFalse(read(empty,printed=(100,))['accepted'])

    def test_dimension_numbers_off_the_axes_spacing_do_not_break_the_chain(self):
        _,page,(xs,ys)=sheet()
        # opening dimensions on a level of their own between the marks and the plan: not centred over any interval
        for k,v in enumerate((900,1200,1500)):_write(page,str(v),(xs[0]+5+k*14,ys[-1]+25))
        self.assertScale(read(page))

    def test_wrong_label_makes_the_grid_refused(self):
        _,page,(xs,ys)=sheet(gabarit=False)
        # a second label over the same interval with a different value: the controls disagree with one scale
        w=fitz.get_text_length('4300',fontname='helv',fontsize=8)
        _write(page,'4300',((xs[0]+xs[1])/2-w/2,ys[-1]+60+0.))
        grid=read(page)
        self.assertFalse(grid['accepted'])
        self.assertIn('tolerance',grid['reason'])

    def test_gabarit_label_that_fits_nothing_is_ignored(self):
        _,page,(xs,ys)=sheet(gabarit=False)
        total=sum(X_SPANS)-1000;w=fitz.get_text_length(str(total),fontname='helv',fontsize=8)
        _write(page,str(total),((xs[0]+xs[-1])/2-w/2,ys[-1]+90))
        grid=read(page)
        self.assertScale(grid);self.assertFalse(grid['gabarit_check']['X']['found'])

    def test_gabarit_is_one_more_control_between_the_extreme_axes(self):
        _,page,_=sheet()
        grid=read(page)
        gabarits=[c for c in grid['controls']if c.get('kind')=='gabarit']
        self.assertEqual(sorted((c['direction'],c['value_mm'])for c in gabarits),[('X',sum(X_SPANS)),('Y',sum(Y_SPANS))])
        self.assertTrue(all(c['within_tolerance']for c in gabarits))
        self.assertEqual(grid['control_intervals'],{'X':len(X_SPANS),'Y':len(Y_SPANS)})

    def test_gabarit_off_the_scale_refuses(self):
        _,page,(xs,ys)=sheet(gabarit=False)
        # a whole-grid label 0.3 % off the extent of the extreme axes (inside the 0.5 % search band, outside the control tolerance)
        total=round(sum(X_SPANS)*1.003);w=fitz.get_text_length(str(total),fontname='helv',fontsize=8)
        _write(page,str(total),((xs[0]+xs[-1])/2-w/2,ys[-1]+90))
        grid=read(page)
        self.assertFalse(grid['accepted']);self.assertIn('whole-grid label',grid['reason'])

    def test_marks_without_axis_lines_are_not_axes(self):
        _,page,_=sheet(lines=False)
        grid=read(page)
        self.assertFalse(grid['accepted']);self.assertIn('not enough',grid['reason'])
        self.assertTrue(any('no long axis line'in q for q in grid['groups_tried'][0]['problems']))
        _,with_lines,_=sheet(lines=True);self.assertTrue(read(with_lines)['accepted'])

    def test_reversed_letters_and_numbers_are_a_sequence(self):
        _,page,_=sheet(x_marks=[str(len(X_SPANS)+1-i)for i in range(len(X_SPANS)+1)],y_marks=list('GFEDCBA')[:len(Y_SPANS)+1])
        self.assertScale(read(page))

    def test_end_mark_shifted_off_the_column_joins_it(self):
        # the last mark of the column stands 4.7 pt off the column line (341, mark "A"): it is an axis and the gabarit uses it
        _,page,_=sheet(end_offset=4.7)
        grid=read(page);self.assertScale(grid)
        self.assertEqual(len(grid['axes']['Y']),len(Y_SPANS)+1)
        self.assertTrue(grid['gabarit_check']['Y']['found'])
        self.assertEqual(grid['gabarit_check']['Y']['axes'],['A','F'])

    def test_cyrillic_letters_follow_the_alphabet(self):
        self.assertLess(ax.label_rank('А'),ax.label_rank('Б'));self.assertLess(ax.label_rank('Е'),ax.label_rank('Ж'))
        self.assertLess(ax.label_rank('9'),ax.label_rank('10'))
        self.assertTrue(ax._monotone([ax.label_rank(q)for q in 'ЖЕДГВБА']))
        self.assertFalse(ax._monotone([ax.label_rank(q)for q in('1','Б','3')]))
        self.assertIsNone(ax.label_rank('А.3'));self.assertIsNone(ax.label_rank('5.408'));self.assertIsNone(ax.label_rank('5.4.1'))

    def test_marks_with_the_building_number_in_front(self):
        xs=[f'5.{i+1}'for i in range(len(X_SPANS)+1)];ys=[f'5.{q}'for q in 'FEDCBA'][:len(Y_SPANS)+1]
        _,page,_=sheet(x_marks=xs,y_marks=ys,doubled=('5.3',))
        grid=read(page);self.assertScale(grid)
        self.assertEqual([q['label']for q in grid['axes']['X']],xs);self.assertEqual([q['label']for q in grid['axes']['Y']],ys)
        # the same marks with a contradicting dimension, and a row with the marks of two buildings, are refused
        _,page,(px,py)=sheet(x_marks=xs,y_marks=ys,gabarit=False)
        w=fitz.get_text_length('4300',fontname='helv',fontsize=8);_write(page,'4300',((px[0]+px[1])/2-w/2,py[-1]+60))
        grid=read(page);self.assertFalse(grid['accepted']);self.assertIn('tolerance',grid['reason'])
        _,page,_=sheet(x_marks=[*xs[:4],*(f'6.{i+5}'for i in range(len(xs)-4))],y_marks=ys)
        self.assertFalse(read(page)['accepted'])

    def test_a_row_has_one_alphabet(self):
        self.assertTrue(ax._sequence(['5.Т','5.C','5.Р','5.П']))  # Latin C typed for С
        self.assertTrue(ax._sequence(['А','B','Г']));self.assertFalse(ax._sequence(['А','C','Б']))
        # a wholly Latin row is read as printed: as Cyrillic letters "P, C" would be a sequence
        self.assertTrue(ax._sequence(['A','B','C','D']));self.assertFalse(ax._sequence(['H','P','C']))

    def test_mixed_labels_are_not_a_sequence(self):
        _,page,_=sheet(x_marks=['1','2','B','4','5','6','7','8','9'])
        grid=read(page)
        self.assertFalse(grid['accepted'])

    def test_zero_length_segments_and_zero_intervals_are_refused_not_raised(self):
        # two axes of one direction at one place: the group is refused with a reason (no division by a zero interval)
        def bubble(label,x,y):return ax.Bubble(label,x,y,D,True,True)
        group=[bubble(str(i+1),300+i*100.,1000.)for i in range(4)]+[bubble('A',100.,250.),bubble('B',100.,350.),bubble('C',100.,450.),
            bubble('D',100.,550.)]
        group[3]=bubble('4',group[2].cx+.5,1000.)
        result=ax.evaluate_group(group,[])
        self.assertFalse(result['accepted']);self.assertIn('stand at one place',result['reason'])
        # a zero-length segment among the lines does not divide by zero either
        segments=np.array([[0.,0.,0.,0.],[300.,1011.,300.,700.]])
        self.assertEqual(ax._line_lengths(segments,300.,1000.,D),(311.,0.))

    def test_a_segment_far_from_the_mark_is_not_its_axis_line(self):
        # the infinite line of a far collinear segment passes the centre, the segment itself is somewhere else
        near=np.array([[300.,1011.,300.,700.]])
        far=np.array([[300.,100.,300.,40.]])
        self.assertEqual(ax._line_lengths(near,300.,1000.,D),(311.,0.))
        self.assertEqual(ax._line_lengths(far,300.,1000.,D),(0.,0.))
        # dashes of one axis line count while they are within reach of the mark; a dash far along the same line does not
        dashes=np.array([[300.,988.,300.,963.],[300.,948.,300.,923.],[300.,908.,300.,883.],[300.,600.,300.,575.]])
        self.assertEqual(ax._line_lengths(dashes,300.,1000.,D),(75.,0.))

    CROP_A=[100,150,1400,1050];CROP_B=[1500,150,2300,700];CROP_WHOLE=[0,0,2400,1300]

    def two_plans(self,*,same_labels,second_d=D):
        """Plan A (1:100) on the left, plan B (1:200) on the right: own rows and columns of marks, B with the labels of A
        (same_labels) or with labels of its own."""
        doc=fitz.open();page=doc.new_page(width=2400,height=1300)
        sheet(page=page)
        kwargs={}if same_labels else dict(x_marks=['11','12','13','14','15','16'],y_marks=list('КЛМНО'))
        sheet([4200,3600,5400,4800,3000],[4800,3300,5100,4200],scale=2*NOMINAL,page=page,origin=(1700.,250.),row_y=700.,column_x=1560.,
            mark_d=second_d,**kwargs)
        return page

    def assertRefused(self,grid,reason=None):
        self.assertFalse(grid['accepted']);self.assertIsNone(grid['mm_per_pdf_point'])
        if reason:self.assertIn(reason,grid['reason'])

    def test_two_plans_of_one_sheet_in_different_scales(self):
        # the same mark diameter: the marks of both plans form one group. Without the panel the sheet is read as one plan and
        # refused; with the panel (an explicit view of a multi-plan sheet) only the marks near the view are read.
        for same_labels in(True,False):
            page=self.two_plans(same_labels=same_labels)
            for crop in(self.CROP_A,self.CROP_B,self.CROP_WHOLE,None):
                self.assertRefused(read(page,crop),'not enough')
            self.assertScale(read(page,self.CROP_A,panel=True))
            self.assertRefused(read(page,self.CROP_WHOLE,panel=True),'not enough')
            self.assertRefused(read(page,self.CROP_B,panel=True))
        # rows of marks with no label in common are another plan, not rows of one grid
        page=self.two_plans(same_labels=False)
        problems=ax.evaluate_group(ax.find_bubbles(page,page.get_drawings()),[])['problems']
        self.assertIn('rows of marks share no axis label (another plan of the sheet)',problems)
        self.assertFalse(ax._disjoint_rows([{'1','2','3'},{'1','2','3'}]));self.assertTrue(ax._disjoint_rows([{'1','2','3'},{'11','12','13'}]))
        self.assertFalse(ax._disjoint_rows([{'1','2','3'},{'3','4','5'},{'5','6','7'}]));self.assertFalse(ax._disjoint_rows([{'1','2','3'}]))

    def test_two_plans_with_different_mark_diameters_are_never_given_a_foreign_scale(self):
        # both groups pass at their own scales: refused for any view (the sheet has two scales), never one scale for both
        page=self.two_plans(same_labels=True,second_d=16.)
        for crop in(self.CROP_A,self.CROP_B,self.CROP_WHOLE,None):
            self.assertRefused(read(page,crop),'different scales')
        # with the panel only the marks near the view count: A gets its own scale, B and the whole sheet get nothing
        self.assertScale(read(page,self.CROP_A,panel=True))
        self.assertRefused(read(page,self.CROP_B,panel=True),'another plan')
        self.assertRefused(read(page,self.CROP_WHOLE,panel=True),'different scales')

    def test_two_plans_one_passes_the_other_does_not(self):
        # plan B has marks of its own diameter and one wrong dimension label: its group fails, plan A's passes
        doc=fitz.open();page=doc.new_page(width=2400,height=1300)
        sheet(page=page)
        b_x=[4200,3600,5400,4800,3000];b_y=[4800,3300,5100,4200]
        sheet(b_x,b_y,scale=2*NOMINAL,page=page,origin=(1700.,250.),row_y=700.,column_x=1560.,mark_d=16.,gabarit=False)
        w=fitz.get_text_length('4300',fontname='helv',fontsize=8)
        _write(page,'4300',(1700+(4200/(2*NOMINAL))/2-w/2,250+sum(b_y)/(2*NOMINAL)+60.))
        crop_a=[100,150,1400,1050];crop_b=[1500,150,2300,700]
        grid_a=read(page,crop_a);self.assertScale(grid_a)
        self.assertEqual([g['accepted']for g in sorted(grid_a['groups_tried'],key=lambda g:-g['diameter_pt'])],[True,False])
        # the view of plan B must not take the scale of plan A, with or without the panel
        for panel in(False,True):
            grid_b=read(page,crop_b,panel=panel)
            self.assertFalse(grid_b['accepted']);self.assertIsNone(grid_b['mm_per_pdf_point'])


class CascadeTests(unittest.TestCase):
    GRID={'accepted':True,'mm_per_pdf_point':35.28,'control_intervals':{'X':5,'Y':4},'reason':None}

    def test_chains_first_and_grid_agreeing(self):
        scale,basis,status,note=ax.combine(35.279,'dimension_chains','dimension_checks_passed',self.GRID)
        self.assertEqual((scale,basis,status,note['conflict']),(35.279,'dimension_chains','dimension_checks_passed',False))

    def test_sources_disagree_by_more_than_a_percent_needs_review(self):
        grid={**self.GRID,'mm_per_pdf_point':35.28*1.02}
        scale,basis,status,note=ax.combine(35.28,'dimension_chains','dimension_checks_passed',grid)
        self.assertEqual((scale,basis,status),(35.28,'dimension_chains','needs_review'))
        self.assertTrue(note['conflict']);self.assertIn('disagree',note['reason'])
        grid={**self.GRID,'mm_per_pdf_point':35.28*1.009}
        self.assertEqual(ax.combine(35.28,'dimension_chains','dimension_checks_passed',grid)[2],'dimension_checks_passed')

    def test_grid_is_the_source_when_the_chains_failed(self):
        # the chains have no fit of their own (fewer than 3 controls, or none): nothing speaks against the grid
        for chain,report in(((None,'unknown','needs_review'),None),((None,'unknown','needs_review'),{'status':'unknown','fit_controls':0}),
                ((35.2778,'printed_scale_only','needs_review'),{'mm_per_pdf_point_fitted':70.5,'fit_controls':2}),
                ((70.5,'dimension_chains','needs_review'),{'mm_per_pdf_point_fitted':70.5,'fit_controls':2,'anchored_conflicts':[]}),
                ((70.5,'dimension_chains','needs_review'),{'mm_per_pdf_point_fitted':None,'fit_controls':7})):
            scale,basis,status,note=ax.combine(*chain,self.GRID,report)
            self.assertEqual((scale,basis,status,note['conflict']),(35.28,'axis_grid','dimension_checks_passed',False))

    def test_chains_that_failed_but_have_their_own_fit_against_the_grid_need_review(self):
        # the chains' own fit (>= 3 controls) says 70.5, the grid says 35.28: no source is taken
        report={'mm_per_pdf_point_fitted':70.5,'fit_controls':7,'heldout_controls':1}
        scale,basis,status,note=ax.combine(70.5,'dimension_chains','needs_review',self.GRID,report)
        self.assertEqual((scale,basis,status),(70.5,'dimension_chains','needs_review'))
        self.assertTrue(note['conflict']);self.assertIn('disagree',note['reason']);self.assertEqual(note['chain_mm_per_pt'],70.5)
        # the choice of the chains may be empty (too few chains) while the fit exists: still a conflict
        self.assertEqual(ax.combine(None,'unknown','needs_review',self.GRID,report)[2],'needs_review')
        # an own fit that agrees with the grid is no conflict
        agreeing={'mm_per_pdf_point_fitted':35.28*1.005,'fit_controls':4}
        self.assertEqual(ax.combine(None,'unknown','needs_review',self.GRID,agreeing)[:3],(35.28,'axis_grid','dimension_checks_passed'))

    def test_anchored_conflicts_of_the_chains_need_review(self):
        report={'mm_per_pdf_point_fitted':None,'fit_controls':0,'anchored_conflicts':[{'span_index':3}]}
        scale,basis,status,note=ax.combine(None,'unknown','needs_review',self.GRID,report)
        self.assertEqual((scale,basis,status),(None,'unknown','needs_review'))
        self.assertTrue(note['conflict']);self.assertIn('anchored',note['reason'])
        chains={'status':'needs_review','anchored_conflicts':[{'span_index':3}],'mm_per_pdf_point_fitted':None}
        ax.apply_to_report(chains,self.GRID,(None,'unknown','needs_review'))
        self.assertEqual(chains['status'],'needs_review');self.assertIn('scale_source_conflict',chains);self.assertNotIn('scale_source_cascade',chains)
        self.assertIsNone(chains['scale_source_conflict']['chain_mm_per_pt'])

    def test_a_refused_grid_and_a_printed_scale_give_nothing(self):
        grid={'accepted':False,'mm_per_pdf_point':None,'reason':'printed_scale_mismatch'}
        self.assertEqual(ax.combine(None,'unknown','needs_review',grid)[:3],(None,'unknown','needs_review'))
        self.assertEqual(ax.combine(35.2778,'printed_scale_only','needs_review',grid)[:3],(35.2778,'printed_scale_only','needs_review'))

    def test_grid_is_only_recorded_when_the_scale_is_not_the_cascade_s_to_take(self):
        report={'status':'unknown','mm_per_pdf_point_fitted':70.558,'fit_controls':7}
        choice=(None,'unknown','needs_review')
        self.assertEqual(ax.apply_to_report(report,self.GRID,choice,merge=False),choice)
        self.assertEqual((report['status'],report['mm_per_pdf_point_fitted'],report['fit_controls']),('unknown',70.558,7))
        self.assertIs(report['axis_grid'],self.GRID);self.assertNotIn('dimension_chain_result',report)

    def test_report_gets_the_grid_and_keeps_the_chain_result(self):
        # the chains have a fit of 2 controls only (below the minimum): the grid is the source
        report={'status':'unknown','mm_per_pdf_point_fitted':70.558,'fit_controls':2,'heldout_controls':3,'independent_axes':False}
        scale,basis,status=ax.apply_to_report(report,self.GRID,(None,'unknown','needs_review'))
        self.assertEqual((scale,basis,status),(35.28,'axis_grid','dimension_checks_passed'))
        self.assertEqual((report['status'],report['mm_per_pdf_point_fitted'],report['fit_controls']),('dimension_checks_passed',35.28,9))
        self.assertEqual(report['dimension_chain_result']['mm_per_pdf_point_fitted'],70.558)
        self.assertIs(report['axis_grid'],self.GRID)
        # the chain-only flags are not claimed for the grid; the basis of the checks is named
        self.assertIsNone(report['independent_axes']);self.assertIsNone(report['geometry_checks_passed'])
        self.assertEqual(report['checks_basis'],'axis_grid');self.assertIs(report['dimension_chain_result']['independent_axes'],False)

    def test_report_with_a_fit_against_the_grid_stays_on_review(self):
        report={'status':'needs_review','mm_per_pdf_point_fitted':70.558,'fit_controls':7,'heldout_controls':3,'independent_axes':True}
        scale,basis,status=ax.apply_to_report(report,self.GRID,(70.558,'dimension_chains','needs_review'))
        self.assertEqual((scale,basis,status),(70.558,'dimension_chains','needs_review'))
        self.assertEqual((report['status'],report['mm_per_pdf_point_fitted'],report['fit_controls']),('needs_review',70.558,7))
        self.assertEqual(report['scale_source_conflict']['chain_mm_per_pt'],70.558);self.assertNotIn('checks_basis',report)

    def test_conflict_withholds_the_report_status(self):
        report={'status':'dimension_checks_passed','mm_per_pdf_point_fitted':35.28}
        grid={**self.GRID,'mm_per_pdf_point':35.28*1.03}
        scale,basis,status=ax.apply_to_report(report,grid,(35.28,'dimension_chains','dimension_checks_passed'))
        self.assertEqual((basis,status,report['status']),('dimension_chains','needs_review','needs_review'))
        self.assertIn('scale_source_conflict',report);self.assertEqual(report['mm_per_pdf_point_fitted'],35.28)

    def test_agreement_leaves_the_chain_report_as_it_was(self):
        report={'status':'dimension_checks_passed','mm_per_pdf_point_fitted':35.279}
        ax.apply_to_report(report,self.GRID,(35.279,'dimension_chains','dimension_checks_passed'))
        self.assertEqual((report['status'],report['mm_per_pdf_point_fitted']),('dimension_checks_passed',35.279))
        self.assertTrue(report['scale_source_cascade']['axis_grid_agrees'])


if __name__=='__main__':unittest.main()
