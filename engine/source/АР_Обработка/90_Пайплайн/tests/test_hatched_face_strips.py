import sys,math,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shapely.geometry import Point,Polygon,box,shape,mapping
from shapely.affinity import scale as scale_geometry
from hatched_face_strips import detect as detect_on_sheet,is_thick_enough,sheet_uses_grey_hatch,hatch_step,beside_insulation,RULES

BLACK=(0,0,0)
SHEET_MM_PER_PT=70.56  # 1:200


def detect(rows,scale,excluded,*args,**kwargs):
    """detect() for fixtures drawn in units of `scale` mm, printed on a 1:200 sheet (70.56 mm per point).

    The step of a hatch is judged on paper, so a fixture must be a real sheet; geometry comes back in fixture units."""
    f=scale/SHEET_MM_PER_PT
    rows=[{**r,'points':[(x*f,y*f)for x,y in r['points']]}for r in rows]
    if excluded is not None and not excluded.is_empty:excluded=scale_geometry(excluded,f,f,origin=(0,0))
    result,variant=detect_on_sheet(rows,SHEET_MM_PER_PT,excluded,*args,**kwargs)
    back=lambda g:mapping(scale_geometry(shape(g),1/f,1/f,origin=(0,0)))
    for row in result:
        row['geometry']=back(row['geometry'])
        for line in row.get('hatch_lines',[]):line['points']=[(x/f,y/f)for x,y in line['points']]
    return result,variant


def stroke(points,sid,color=BLACK,dashes=None):
    return {'source_path':sid,'part':0,'points':[tuple(q)for q in points],'color':color,'dashes':dashes}


def tilted_wall(angle,width=250,length=3000,step=150,count=None,reach=True):
    """Two long faces at the given angle and 45-degree (to the sheet) strokes between them; ends are open."""
    a=math.radians(angle);u=(math.cos(a),math.sin(a));n=(-u[1],u[0])
    face=lambda offset:stroke([(offset*n[0],offset*n[1]),(length*u[0]+offset*n[0],length*u[1]+offset*n[1])],1+(offset>0))
    d=(math.sqrt(.5),math.sqrt(.5));t=width/(d[0]*n[0]+d[1]*n[1])
    rows=[face(0),face(width)];k=count or int((length-1800)//step)
    for i in range(k):
        start=(u[0]*(900+i*step),u[1]*(900+i*step));end=(start[0]+d[0]*t,start[1]+d[1]*t)
        rows.append(stroke([start,end if reach else (start[0]+d[0]*t*.4,start[1]+d[1]*t*.4)],10+i))
    return rows


def frame(angle,width,length):
    """Unit vectors and the two faces (source ids 1 and 2) of a wall at the given angle, faces from 0 to length."""
    a=math.radians(angle);u=(math.cos(a),math.sin(a));n=(-u[1],u[0])
    at=lambda p,o:(p*u[0]+o*n[0],p*u[1]+o*n[1])
    return u,n,at,[stroke([at(0,0),at(length,0)],1),stroke([at(0,width),at(length,width)],2)]


def strokes_between(angle,width,length,positions,gap=0.0):
    """45-degree strokes starting on face 1 at the given positions; each ends gap short of both faces."""
    u,n,at,rows=frame(angle,width,length)
    d=max([(math.sqrt(.5),math.sqrt(.5)),(-math.sqrt(.5),math.sqrt(.5))],key=lambda q:q[0]*n[0]+q[1]*n[1]);t=width/(d[0]*n[0]+d[1]*n[1]);cut=gap/(d[0]*n[0]+d[1]*n[1])
    for i,p in enumerate(positions):
        s=at(p,0);rows.append(stroke([(s[0]+d[0]*cut,s[1]+d[1]*cut),(s[0]+d[0]*(t-cut),s[1]+d[1]*(t-cut))],10+i))
    return rows


def marks_between(angle,width,length,count,offsets=(.1,.9),size=30,start=100,end=None,triangles=False):
    """Small black marks (dots, or triangles when asked) spread along the wall and across its width."""
    u,n,at,rows=frame(angle,width,length);end=length-100 if end is None else end
    for k in range(count):
        p=start+(end-start)*k/max(count-1,1);o=offsets[k%len(offsets)]*width;c=at(p,o)
        if triangles and k%2:
            pts=[(c[0],c[1]),(c[0]+size*u[0],c[1]+size*u[1]),(c[0]+size*n[0]/2,c[1]+size*n[1]/2),(c[0],c[1])]
        else:pts=[c,(c[0]+size*u[0],c[1]+size*u[1])]
        rows.append(stroke(pts,100+k))
    return rows


def hatch_ending_at(angle,width,ends):
    """45-degree strokes from face 1 (offset 0) to face 2 (offset width), each one centred at the given position along the wall."""
    u,n,at,_=frame(angle,width,1)
    d=max([(math.sqrt(.5),math.sqrt(.5)),(-math.sqrt(.5),math.sqrt(.5))],key=lambda q:q[0]*n[0]+q[1]*n[1]);t=width/(d[0]*n[0]+d[1]*n[1])
    run=t*(d[0]*u[0]+d[1]*u[1]);rows=[]
    for i,e in enumerate(ends):
        s=at(e-run/2,0);rows.append(stroke([s,(s[0]+d[0]*t,s[1]+d[1]*t)],10+i))
    return rows


def crossed_wall(angle,width=250,gap=250,cross_len=1500,break_at=1400,length=3000,ends=(1050,1200,1350)):
    """A wall whose far face is broken by a crossing wall (T junction): two long faces through the ends of the gap."""
    u,n,at,_=frame(angle,width,length)
    rows=[stroke([at(0,0),at(length,0)],1),stroke([at(0,width),at(break_at,width)],2),stroke([at(break_at+gap,width),at(length,width)],3)]
    if cross_len:
        rows+=[stroke([at(break_at,width),at(break_at,width+cross_len)],4),stroke([at(break_at+gap,width),at(break_at+gap,width+cross_len)],5)]
    return rows+hatch_ending_at(angle,width,ends),at


def corner_wall(angle,width=250,near=1500,cross_len=1500,ends=(1050,1200,1350),cross_width=250):
    """A wall whose near face stops at a crossing wall (L corner) while its far face runs on to the crossing wall's far face."""
    u,n,at,_=frame(angle,width,1)
    rows=[stroke([at(0,0),at(near,0)],1),stroke([at(0,width),at(near+width,width)],2)]
    if cross_len:
        rows+=[stroke([at(near,0),at(near,-cross_len)],4),stroke([at(near+cross_width,0),at(near+cross_width,-cross_len)],5)]
    return rows+hatch_ending_at(angle,width,ends),at


class HatchedFaceStripsTests(unittest.TestCase):
    def test_tilted_wall_with_open_ends_is_one_strip(self):
        for angle in(18,63,153):
            rows=tilted_wall(angle);result,variant=detect(rows,1,box(0,0,0,0))
            self.assertEqual(len(result),1,angle)
            row=result[0];self.assertAlmostEqual(row['measured_short_side_mm'],250,delta=.5)
            self.assertAlmostEqual(row['strip_angle_deg'],angle,delta=.1)
            # The faces go on far past the strokes (open ends): the body reaches past the first and last stroke only by
            # tail_open_spacings of a step on each side.
            along=[x*math.cos(math.radians(angle))+y*math.sin(math.radians(angle))for r in rows[2:]for x,y in r['points']]
            span=max(along)-min(along);step=span/(len(rows)-3)
            tail=RULES['tail_open_spacings']*step
            self.assertAlmostEqual(row['strip_length_mm'],min(3000,max(along)+tail)-max(0,min(along)-tail),delta=1)
            self.assertGreater(row['strip_length_mm'],span)
            self.assertAlmostEqual(shape(row['geometry']).area,250*row['strip_length_mm'],delta=5)
            self.assertEqual(len(row['hatch_lines']),len(rows)-2)
            self.assertFalse(row['quantity_release_allowed']);self.assertEqual(variant['candidates'],1)

    def test_parallel_lines_without_hatching_give_nothing(self):
        result,_=detect(tilted_wall(18)[:2],1,box(0,0,0,0));self.assertEqual(result,[])

    def test_strokes_must_run_from_face_to_face(self):
        self.assertEqual(detect(tilted_wall(18,reach=False),1,box(0,0,0,0))[0],[])

    def test_too_few_strokes_or_wrong_width_give_nothing(self):
        self.assertEqual(detect(tilted_wall(18,count=2),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(tilted_wall(18,width=400),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(tilted_wall(18,width=40),1,box(0,0,0,0))[0],[])

    def test_sparse_hatching_is_not_a_wall(self):
        self.assertEqual(detect(tilted_wall(18,step=1500,length=9000),1,box(0,0,0,0))[0],[])

    def test_coloured_dashed_and_skipped_strokes_are_ignored(self):
        grey=[{**r,'color':(.668,.668,.668)}for r in tilted_wall(18)];self.assertEqual(detect(grey,1,box(0,0,0,0))[0],[])
        dashed=[{**r,'dashes':'[3] 0'}for r in tilted_wall(18)];self.assertEqual(detect(dashed,1,box(0,0,0,0))[0],[])
        rows=tilted_wall(18);skip={r['source_path']for r in rows};self.assertEqual(detect(rows,1,box(0,0,0,0),skip)[0],[])

    def test_excluded_material_is_removed_from_the_strip(self):
        rows=tilted_wall(18);full=shape(detect(rows,1,box(0,0,0,0))[0][0]['geometry'])
        self.assertEqual(detect(rows,1,full.buffer(10))[0],[])
        half=box(-1e4,-1e4,1e4,1e4).intersection(full.buffer(1)).intersection(box(-1e4,-1e4,full.centroid.x,1e4))
        result=detect(rows,1,half)[0];self.assertEqual(len(result),1)
        self.assertLess(shape(result[0]['geometry']).area,full.area*.7)

    def test_hatch_angle_is_a_template_parameter(self):
        rows=tilted_wall(18);self.assertEqual(len(detect(rows,1,box(0,0,0,0),rules={**RULES,'hatch_angle_deg':30})[0]),0)
        self.assertEqual(len(detect(rows,1,box(0,0,0,0),rules={**RULES,'hatch_angle_deg':45})[0]),1)

    def test_scale_converts_to_millimetres(self):
        rows=[{**r,'points':[(x/2,y/2)for x,y in r['points']]}for r in tilted_wall(18)]
        result,_=detect(rows,2,box(0,0,0,0));self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['measured_short_side_mm'],250,delta=.5)

    def test_strip_includes_the_tail_of_the_faces_past_the_last_stroke_but_not_an_open_door(self):
        def span_of(rows):
            u=(math.cos(math.radians(18)),math.sin(math.radians(18)))
            along=[x*u[0]+y*u[1]for r in rows[2:]for x,y in r['points']];return min(along),max(along)
        rows=strokes_between(18,250,1000,[300,450,600],gap=0);lo2,hi2=span_of(rows);step=(hi2-lo2)/2
        row=detect(rows,1,box(0,0,0,0))[0][0]
        # The tail up to two steps is part of the strip: it ends exactly where the faces do on the far side.
        self.assertAlmostEqual(row['strip_length_mm'],min(1000,hi2+2*step)-max(0,lo2-2*step),delta=1)
        self.assertGreater(row['strip_length_mm'],hi2-lo2)
        # Faces that run far past the strokes (an open door) are not taken: such an end gets a fraction of one step only.
        rows=strokes_between(18,250,3000,[300,450,600],gap=0);lo2,hi2=span_of(rows);step=(hi2-lo2)/2
        row=detect(rows,1,box(0,0,0,0))[0][0];tail=RULES['tail_open_spacings']*step
        # The near end (faces end within two steps of the first stroke) keeps its whole tail, the open end only the short one.
        self.assertAlmostEqual(row['strip_length_mm'],min(3000,hi2+tail)-(0 if lo2<=2*step else lo2-tail),delta=1)
        self.assertLess(tail,step)
        # The step of the strokes is still judged on the strokes themselves.
        self.assertEqual(detect(tilted_wall(18,step=1500,length=9000),1,box(0,0,0,0))[0],[])

    def test_short_end_with_two_strokes_and_looser_touch_is_a_strip(self):
        rows=strokes_between(18,250,400,[100,200],gap=25);result=detect(rows,1,box(0,0,0,0))[0]
        self.assertEqual(len(result),1);self.assertAlmostEqual(result[0]['strip_length_mm'],400,delta=1)
        self.assertEqual(result[0]['hatch_strokes'],2)
        self.assertEqual(detect(strokes_between(18,250,400,[100,200],gap=45),1,box(0,0,0,0))[0],[])

    def test_two_strokes_on_a_pair_longer_than_the_short_limit_are_not_a_strip(self):
        self.assertEqual(detect(strokes_between(18,250,800,[200,350],gap=0),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(strokes_between(18,250,3000,[900,1050],gap=0),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(strokes_between(18,250,3000,[900,1050],gap=25),1,box(0,0,0,0))[0],[])

    def test_short_end_needs_two_distinct_strokes_and_the_looser_touch_is_short_only(self):
        self.assertEqual(detect(strokes_between(18,250,400,[100,100],gap=0),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(strokes_between(18,250,400,[100],gap=0),1,box(0,0,0,0))[0],[])
        long_pair=strokes_between(18,250,3000,list(range(300,2700,150)),gap=45)
        self.assertEqual(detect(long_pair,1,box(0,0,0,0))[0],[])

    def test_very_short_faces_give_a_strip_only_with_strokes_from_face_to_face(self):
        rows=strokes_between(63,250,260,[40,160],gap=0);result=detect(rows,1,box(0,0,0,0))[0]
        self.assertEqual(len(result),1);self.assertAlmostEqual(result[0]['strip_length_mm'],260,delta=1)
        self.assertEqual(detect(strokes_between(63,250,260,[],gap=0),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(strokes_between(63,250,100,[10,50],gap=0),1,box(0,0,0,0))[0],[])

    def test_quantised_short_faces_may_be_slightly_off_parallel(self):
        rows=strokes_between(63,250,260,[40,160],gap=0);a=rows[1]['points'][0];b=rows[1]['points'][1]
        t=math.radians(1.1);c,s=math.cos(t),math.sin(t);v=(b[0]-a[0],b[1]-a[1])
        rows[1]=stroke([a,(a[0]+v[0]*c-v[1]*s,a[1]+v[0]*s+v[1]*c)],2)
        self.assertEqual(len(detect(rows,1,box(0,0,0,0))[0]),1)
        long_rows=strokes_between(63,250,3000,list(range(300,2700,150)),gap=0);a=long_rows[1]['points'][0];b=long_rows[1]['points'][1]
        v=(b[0]-a[0],b[1]-a[1]);long_rows[1]=stroke([a,(a[0]+v[0]*c-v[1]*s,a[1]+v[0]*s+v[1]*c)],2)
        self.assertEqual(detect(long_rows,1,box(0,0,0,0))[0],[])

    def test_strokes_stopping_short_of_the_faces_by_up_to_forty_mm_still_form_a_strip(self):
        self.assertEqual(RULES['face_touch_tolerance_mm'],40)
        positions=list(range(300,2700,150))
        for gap in(30,38):
            rows=strokes_between(18,250,3000,positions,gap=gap);result=detect(rows,1,box(0,0,0,0))[0]
            self.assertEqual(len(result),1,gap);self.assertEqual(result[0]['hatch_strokes'],len(positions))
            self.assertNotIn('added_area_floor_mm2',result[0])
        self.assertEqual(detect(strokes_between(18,250,3000,positions,gap=45),1,box(0,0,0,0))[0],[])

    def test_a_thin_leftover_beside_claimed_material_is_not_added_but_a_wide_one_is(self):
        # The caller adds strip.difference(claimed) only when some part of it is at least added_min_width_mm wide.
        self.assertEqual(RULES['added_min_width_mm'],60);strip=box(0,0,3000,250)
        self.assertFalse(is_thick_enough(strip.difference(box(0,0,3000,210)),1))
        self.assertTrue(is_thick_enough(strip.difference(box(0,0,3000,150)),1))
        # Wide on one side, a sliver on the other: the leftover is one piece and it is kept.
        self.assertTrue(is_thick_enough(strip.difference(box(1000,0,3000,210)),1))
        # The width is metric: at 2 mm per point a 25 pt wide piece is 50 mm, a 35 pt wide piece is 70 mm.
        self.assertFalse(is_thick_enough(box(0,0,500,25),2));self.assertTrue(is_thick_enough(box(0,0,500,35),2))

    def test_weaker_proofs_carry_an_added_area_floor_and_the_normal_proof_does_not(self):
        floor=RULES['new_evidence_min_added_area_mm2']
        self.assertEqual(detect(strokes_between(18,250,400,[100,200],gap=25),1,box(0,0,0,0))[0][0]['added_area_floor_mm2'],floor)
        self.assertEqual(detect(marks_between(18,250,2000,40),1,box(0,0,0,0))[0][0]['added_area_floor_mm2'],floor)
        self.assertNotIn('added_area_floor_mm2',detect(tilted_wall(18),1,box(0,0,0,0))[0][0])

    def test_dots_and_triangles_between_two_faces_are_block_masonry(self):
        for angle in(18,153):
            for triangles in(False,True):
                rows=marks_between(angle,250,2000,40,triangles=triangles);result,variant=detect(rows,1,box(0,0,0,0))
                self.assertEqual(len(result),1,(angle,triangles));row=result[0]
                self.assertEqual(row['geometry_source'],'source_black_parallel_faces_with_dot_marks_between_faces')
                self.assertEqual(row['material'],'masonry_block_candidate; project material not independently confirmed')
                self.assertEqual(row['template_id'],RULES['id']);self.assertFalse(row['quantity_release_allowed'])
                self.assertEqual(row['hatch_strokes'],0);self.assertEqual(row['dot_marks'],40)
                self.assertAlmostEqual(row['strip_length_mm'],2000,delta=1);self.assertAlmostEqual(shape(row['geometry']).area,250*2000,delta=5)
                self.assertTrue(row['hatch_lines']);self.assertEqual(variant['dot_strips'],1)

    def test_sparse_concrete_lines_are_handed_over_with_the_dots_that_prove_the_strip(self):
        # Solid lines every 500 mm (5 pt across) are too sparse for a proof, the dash-dot lines between them give the dots.
        dots=marks_between(0,250,4000,40);lines=[{**r,'source_path':r['source_path']+1000}for r in strokes_between(0,250,4000,range(300,3500,500))[2:]]
        rows=dots+lines;concrete={(r['source_path'],r['part'])for r in lines};long=lambda row:[q for q in row['hatch_lines']if math.dist(*q['points'])>200]
        plain,variant=detect(rows,1,box(0,0,0,0));self.assertEqual(len(plain),1);self.assertEqual(variant['rejected_sparse_hatch_pairs'],1)
        self.assertFalse(long(plain[0]))
        marked,_=detect(rows,1,box(0,0,0,0),concrete=concrete)
        self.assertEqual(len(long(marked[0])),7);self.assertEqual(len(marked[0]['hatch_lines']),len(plain[0]['hatch_lines'])+7)
        self.assertEqual({**marked[0],'hatch_lines':None},{**plain[0],'hatch_lines':None})
        some={(r['source_path'],r['part'])for r in lines[:3]};self.assertEqual(len(long(detect(rows,1,box(0,0,0,0),concrete=some)[0][0])),3)
        # The lines are handed over, they still prove nothing: without the dots there is no strip.
        self.assertFalse(detect(dots[:2]+lines,1,box(0,0,0,0),concrete=concrete)[0])

    def test_few_or_sparse_dots_are_not_a_wall(self):
        self.assertEqual(detect(marks_between(18,250,2000,5),1,box(0,0,0,0))[0],[])
        # A short run of marks, even a dense one (a wall piece at a door), is not enough evidence.
        self.assertEqual(detect(marks_between(18,250,600,12),1,box(0,0,0,0))[0],[])
        self.assertEqual(detect(marks_between(18,250,9000,20),1,box(0,0,0,0))[0],[])

    def test_dots_not_between_the_faces_or_not_spread_along_and_across_give_nothing(self):
        outside=marks_between(18,250,2000,40,offsets=(-.5,-.6))
        self.assertEqual(detect(outside,1,box(0,0,0,0))[0],[])
        one_end=marks_between(18,250,6000,40,start=100,end=900)
        self.assertEqual(detect(one_end,1,box(0,0,0,0))[0],[])
        hugging=marks_between(18,250,2000,40,offsets=(.2,.3))
        self.assertEqual(detect(hugging,1,box(0,0,0,0))[0],[])

    def test_stipple_that_goes_on_past_the_faces_is_not_a_strip(self):
        rows=marks_between(18,250,2000,40,offsets=(-.5,.1,.9,1.5))
        self.assertEqual(detect(rows,1,box(0,0,0,0))[0],[])

    def test_large_marks_are_not_dots_and_marks_inside_excluded_are_removed(self):
        self.assertEqual(detect(marks_between(18,250,2000,40,size=200),1,box(0,0,0,0))[0],[])
        rows=marks_between(18,250,2000,40);full=shape(detect(rows,1,box(0,0,0,0))[0][0]['geometry'])
        self.assertEqual(detect(rows,1,full.buffer(10))[0],[])

    def covers(self,rows,point,junction=None):
        result=detect(rows,1,box(0,0,0,0))[0]
        return[r for r in result if shape(r['geometry']).buffer(.01).contains(Point(point))and(junction is None or bool(r.get('junction_fill'))==junction)]

    def test_t_junction_gap_in_a_face_is_bridged_when_a_crossing_wall_stands_in_it(self):
        for angle in(18,63,153):
            rows,at=crossed_wall(angle);centre=at(1525,125)
            found=self.covers(rows,centre);self.assertTrue(found,angle)
            for row in found:
                self.assertTrue(row['junction_fill']);self.assertEqual(row['added_area_cap_mm2'],RULES['junction_max_added_area_mm2'])
                self.assertEqual(row['hatch_strokes'],3);self.assertAlmostEqual(row['measured_short_side_mm'],250,delta=.5)
                self.assertFalse(row['quantity_release_allowed'])
            # Without the crossing wall the gap is only a gap: no strip reaches over it.
            self.assertEqual(self.covers(crossed_wall(angle,cross_len=0)[0],centre),[],angle)

    def test_a_gap_that_is_not_a_walls_width_or_a_short_crossing_wall_is_not_bridged(self):
        for angle in(18,63):
            for kwargs in({'gap':100},{'gap':400},{'cross_len':400}):
                rows,at=crossed_wall(angle,**kwargs);gap=kwargs.get('gap',250)
                self.assertEqual(self.covers(rows,at(1400+gap/2,125)),[],(angle,kwargs))

    def test_face_that_stops_at_a_crossing_wall_runs_on_to_its_far_face(self):
        for angle in(18,63,153):
            rows,at=corner_wall(angle);centre=at(1625,125)
            found=self.covers(rows,centre);self.assertTrue(found,angle)
            self.assertTrue(found[0]['junction_fill'])
            # The strip reaches the far face of the crossing wall (1750 along the wall) and not past it.
            self.assertTrue(shape(found[0]['geometry']).buffer(.01).contains(Point(at(1740,125))))
            self.assertFalse(shape(found[0]['geometry']).buffer(.01).contains(Point(at(1800,125))))
            self.assertEqual(self.covers(corner_wall(angle,cross_len=0)[0],centre),[],angle)
            # A crossing wall as thin as a door leaf (50 mm) is no wall: the face stays where it stopped.
            self.assertEqual(self.covers(corner_wall(angle,cross_width=50)[0],centre),[],angle)

    def test_junction_strips_need_a_wall_wide_enough_and_never_dots(self):
        rows,at=crossed_wall(18,width=150,gap=150);self.assertEqual(self.covers(rows,at(1475,75)),[])
        self.assertEqual(self.covers(crossed_wall(18,ends=(700,))[0],at(1525,125)),[])
        self.assertEqual(self.covers(crossed_wall(18,ends=(700,700))[0],at(1525,125)),[])
        # Two strokes ending 60 mm short of the faces are still inside the junction touch (60 mm), but not 80 mm.
        self.assertEqual(RULES['face_touch_tolerance_junction_mm'],60)
        # Two strokes are enough at a junction only while they are neighbours of a masonry hatch, not 400 mm apart.
        self.assertTrue(self.covers(crossed_wall(153,ends=(700,1100))[0],crossed_wall(153)[1](1525,125)))
        self.assertEqual(self.covers(crossed_wall(18,ends=(700,1100))[0],crossed_wall(18)[1](1525,125)),[])

    def test_hatch_step_is_measured_across_the_strokes_not_along_the_wall(self):
        self.assertEqual(RULES['max_hatch_step_pt'],2.3)
        # (Fixtures in building mm on a 1:200 sheet: 2.3 pt are 162 mm.) A wall almost parallel to its hatch (153 against 135 degrees): the strokes are 485 mm apart along the wall and
        # only 150 mm apart across the strokes. This is the dense hatch of masonry.
        tilted=strokes_between(153,250,6000,[600+485*i for i in range(9)])
        result=detect(tilted,1,box(0,0,0,0))[0];self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['hatch_step_mm'],485*math.sin(math.radians(18)),delta=1)
        self.assertGreater(result[0]['hatch_spacing_mm'],400)
        # The same 485 mm along a wall that the hatch crosses at 45 degrees is a sparse hatch (343 mm across the strokes).
        self.assertEqual(detect(strokes_between(0,250,6000,[600+485*i for i in range(9)]),1,box(0,0,0,0))[0],[])

    def test_sparse_diagonal_hatch_between_two_faces_is_not_masonry(self):
        # Kerbs and beams below the cut plane: a white band between two faces with strokes 242 or 484 mm apart.
        for step in(242,484):
            along=step/math.sin(math.radians(45))
            rows=strokes_between(0,200,9000,[500+along*i for i in range(int(8000/along))])
            result,variant=detect(rows,1,box(0,0,0,0));self.assertEqual(result,[],step)
            self.assertGreaterEqual(variant['rejected_sparse_hatch_pairs'],1)
        # The hatch of masonry (95 to 150 mm across the strokes at 1:200, 1.35-2.1 pt) between the same faces is a strip.
        for step in(95,150):
            along=step/math.sin(math.radians(45))
            rows=strokes_between(0,200,9000,[500+along*i for i in range(int(8000/along))])
            result=detect(rows,1,box(0,0,0,0))[0];self.assertEqual(len(result),1,step)
            self.assertAlmostEqual(result[0]['hatch_step_mm'],step,delta=1)

    def test_missing_strokes_do_not_make_a_dense_hatch_sparse(self):
        along=150/math.sin(math.radians(45));positions=[500+along*i for i in range(30)]
        thinned=[q for i,q in enumerate(positions)if i%5 not in(1,2)]
        result=detect(strokes_between(0,200,9000,thinned),1,box(0,0,0,0))[0];self.assertEqual(len(result),1)
        self.assertAlmostEqual(result[0]['hatch_step_mm'],150,delta=1)
        # hatch_step itself: the lower quartile of the gaps, None for a single stroke.
        lines=[shape({'type':'LineString','coordinates':r['points']})for r in strokes_between(0,200,9000,[500,712,924,1560])[2:]]
        along_wall=lambda q:q[0]
        self.assertAlmostEqual(hatch_step(lines,along_wall,(1,0),20),212*math.sin(math.radians(45)),delta=.5)
        self.assertIsNone(hatch_step(lines[:1],along_wall,(1,0),20))

    def test_strokes_of_both_directions_from_face_to_face_are_not_masonry(self):
        self.assertEqual(RULES['max_minor_direction_share'],.25)
        def wall(first,second,width=100,length=3000):
            # 45-degree strokes from face to face: `first` positions run one way, `second` the other way.
            rows=frame(0,width,length)[3]
            rows+=[stroke([(q,0),(q+width,width)],10+i)for i,q in enumerate(first)]
            rows+=[stroke([(q+width,0),(q,width)],500+i)for i,q in enumerate(second)]
            return rows
        positions=list(range(300,2600,100))
        # A zigzag (strokes meet at the faces) and a cross hatch (strokes cross inside): a shaft lining, insulation.
        zigzag=wall(positions[::2],positions[::2]);cross=wall(positions,positions)
        for rows in(zigzag,cross):
            result,variant=detect(rows,1,box(0,0,0,0));self.assertEqual(result,[])
            self.assertGreaterEqual(variant['rejected_two_direction_pairs'],1)
        # One stray stroke of the other direction is tolerated and not counted as a hatch stroke.
        result=detect(wall(positions,[1500]),1,box(0,0,0,0))[0];self.assertEqual(len(result),1)
        self.assertEqual(result[0]['hatch_strokes'],len(positions))
        # Three hatch strokes and two strokes of the other direction are no longer one-direction hatch.
        self.assertEqual(len(detect(wall([300,450,600],[]),1,box(0,0,0,0))[0]),1)
        self.assertEqual(detect(wall([300,450,600],[375,525]),1,box(0,0,0,0))[0],[])

    def test_dot_strip_shorter_than_a_metre_is_marked_for_review_not_taken_as_masonry(self):
        self.assertEqual(RULES['dot_strip_min_length_mm'],1000)
        # A window block in the facade line (600 x 250 mm with a hundred small marks of the frame) and a pier of blocks
        # 950 mm long look the same: the strip is found and carries the reason for review; a metre and more is masonry.
        for length in(600,950):
            rows=detect(marks_between(0,250,length,100),1,box(0,0,0,0))[0]
            self.assertEqual(len(rows),1,length);self.assertEqual(rows[0]['review_reason'],'dot_strip_shorter_than_min_length')
        rows=detect(marks_between(0,250,1100,100),1,box(0,0,0,0))[0];self.assertEqual(len(rows),1);self.assertNotIn('review_reason',rows[0])

    def test_hatch_step_is_judged_on_paper_at_any_scale(self):
        # The same drawing at 1:100, 1:200, 1:300 and 1:400: a step of 0.75 mm on paper (2.13 pt) across the strokes is
        # the masonry hatch everywhere (75-300 mm of the building), a step of 1.2 mm on paper (3.4 pt) is sparse everywhere.
        for paper_mm,found in((.75,1),(1.2,0)):
            for denominator in(100,200,300,400):
                k=denominator*25.4/72;step=paper_mm*72/25.4
                rows=[{**r,'points':[(x/k,y/k)for x,y in r['points']]}for r in strokes_between(0,250,6000,[600+step*k/math.sin(math.radians(45))*i for i in range(int(4800/(step*k)))])]
                result,variant=detect_on_sheet(rows,k,box(0,0,0,0))
                self.assertEqual(len(result),found,(paper_mm,denominator))
                if found:self.assertAlmostEqual(result[0]['hatch_step_pt'],step,delta=.02)
                else:self.assertGreaterEqual(variant['rejected_sparse_hatch_pairs'],1)

    def test_dot_strip_beside_insulation_is_a_facade_element_not_a_wall(self):
        self.assertEqual(RULES['dot_strip_insulation_clearance_mm'],100)
        dots=detect(marks_between(0,250,1400,300),1,box(0,0,0,0))[0][0];strokes=detect(tilted_wall(0),1,box(0,0,0,0))[0][0]
        self.assertIn('dot_marks',dots)
        touching=box(0,250,1400,400);near=box(0,330,1400,480);far=box(0,9000,1400,9150)
        self.assertTrue(beside_insulation(dots,touching,1));self.assertTrue(beside_insulation(dots,near,1))
        # A block wall inside the plan, metres away from any insulation, and a sheet without insulation.
        self.assertFalse(beside_insulation(dots,far,1));self.assertFalse(beside_insulation(dots,Polygon(),1));self.assertFalse(beside_insulation(dots,None,1))
        # The rule is for the dot proof only, and it is metric (at 2 mm per point 60 pt are 120 mm).
        self.assertFalse(beside_insulation(strokes,box(0,250,3000,400),1))
        self.assertFalse(beside_insulation(dots,box(0,310,1400,400),2));self.assertTrue(beside_insulation(dots,box(0,290,1400,400),2))

    def test_sheet_with_grey_masonry_hatch_does_not_use_the_branch(self):
        self.assertEqual(RULES['grey_hatch_sheet_min_length_mm'],20000)
        self.assertFalse(sheet_uses_grey_hatch(0));self.assertFalse(sheet_uses_grey_hatch(19999))
        self.assertTrue(sheet_uses_grey_hatch(20000));self.assertTrue(sheet_uses_grey_hatch(444e3))
        self.assertTrue(sheet_uses_grey_hatch(500,{**RULES,'grey_hatch_sheet_min_length_mm':100}))


if __name__=='__main__':unittest.main()
