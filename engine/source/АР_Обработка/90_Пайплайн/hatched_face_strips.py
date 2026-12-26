"""Wall strips between two parallel black source faces with diagonal black hatching, at any angle.

For plans where masonry is printed as black faces and black diagonal strokes without a white
underlay of the wall shape and without ink at the ends (tilted parts of a plan). A strip is the
band between two parallel faces over their whole overlap; every counted stroke runs from one face to
the other. Short pairs (door ends) accept fewer strokes and a looser face touch. A second proof is
dense small black marks (dots, triangles: concrete-like stipple without grey fill) between the faces,
which is block masonry here. Quantities are never released here.

What is not this masonry: a sparse diagonal hatch (the step between neighbouring parallel strokes, measured
across the strokes on paper, is above max_hatch_step_pt), strokes of both diagonal directions running from face to face
(zigzag or cross hatching of insulation or a shaft lining; the hatch of masonry has one direction), and any strip
on a sheet whose masonry is printed with the grey hatch of the material profile (sheet_uses_grey_hatch): there
black strokes between two faces are another symbol.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from shapely.geometry import LineString,Point,Polygon,mapping,shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts

RULES=json.loads((Path(__file__).resolve().parent/'templates/black-hatched-face-strips-v1.json').read_text(encoding='utf-8'))
SOLID=(None,'[] 0','[ ] 0')


def is_black(row):
    return row.get('color')is None or max(abs(v)for v in row['color'])<.018


def mark_of(row,limit):
    """Centre of a small black part (a dot, a triangle side), or None when the part is larger."""
    xs=[q[0]for q in row['points']];ys=[q[1]for q in row['points']]
    if math.hypot(max(xs)-min(xs),max(ys)-min(ys))>=limit:return None
    return Point((max(xs)+min(xs))/2,(max(ys)+min(ys))/2)


def is_thick_enough(geometry,scale,rules=None):
    """True when some part of the geometry is at least added_min_width_mm wide (not just a sliver beside claimed material)."""
    R=rules or RULES
    return not geometry.buffer(-R['added_min_width_mm']/2/scale).is_empty


def sheet_uses_grey_hatch(grey_hatch_length_mm,rules=None):
    """True when the sheet prints its masonry with the grey hatch of the material profile.

    The black face strips are the convention of sheets without that hatch (underground plans). On a sheet with
    the grey hatch a white band with black diagonal strokes or small black marks between two faces is something
    else (a kerb or a beam below the cut plane, a window frame, a strip of insulation), so the branch is not run."""
    R=rules or RULES
    return grey_hatch_length_mm>=R['grey_hatch_sheet_min_length_mm']


def beside_insulation(row,insulation,scale,rules=None):
    """True for a dot strip that touches insulation or lies within dot_strip_insulation_clearance_mm of it.

    Such a strip is more likely a facade element (a window block with the small marks of its frame, a band around the
    insulation of a column) than a block wall; it can also be an outer wall of blocks with insulation along the facade,
    so the caller sends it to review, not to masonry and not to nothing."""
    R=rules or RULES
    if'dot_marks'not in row or insulation is None or insulation.is_empty:return False
    return shape(row['geometry']).distance(insulation)*scale<=R['dot_strip_insulation_clearance_mm']


def hatch_step(lines,along,wall,distinct):
    """Typical distance between neighbouring parallel strokes, measured across the strokes (source units), or None.

    The strokes (all of one direction) are ordered along the wall; a gap along the wall times the sine of the angle
    between the stroke and the wall is the distance between the two hatch lines. A missing stroke (cut by a text, not
    reaching a face) only makes a gap longer, so the step is the lower quartile of the gaps and not their mean."""
    rows=sorted((along(line.interpolate(.5,normalized=True).coords[0]),k)for k,line in enumerate(lines));gaps=[]
    for(p0,k0),(p1,_)in zip(rows,rows[1:]):
        if p1-p0<distinct:continue
        (x0,y0),(x1,y1)=lines[k0].coords[0],lines[k0].coords[-1];length=math.hypot(x1-x0,y1-y0)
        gaps.append((p1-p0)*abs(wall[0]*(y1-y0)-wall[1]*(x1-x0))/length)
    if not gaps:return None
    gaps.sort();return gaps[(len(gaps)-1)//4]


def join_faces(faces,scale,R):
    """Extra faces for a wall whose face is broken or cut short by a crossing wall (T and L junctions).

    A face part, a gap of face_join_gap_min_mm..face_join_gap_mm and another part on the same line is one face; a face that stops at the
    near face of a crossing wall runs on to its far face. The gap is only taken when a crossing wall stands in it: two
    parallel faces, each at least junction_wall_min_mm long, one through each end of the gap. A door frame or a leaf
    is never such a wall. The originals stay; the extra faces only add pairs."""
    gap=R['face_join_gap_mm']/scale;gap_min=R['face_join_gap_min_mm']/scale;line_tol=R['face_join_line_tol_mm']/scale;sin_tol=R['parallel_sin_tolerance_short']
    touch=R['face_touch_tolerance_mm']/scale;wall_min=R['junction_wall_min_mm']/scale
    flines=[LineString([a,b])for _,a,b in faces];ftree=STRtree(flines)
    def unit(a,b):
        length=math.hypot(b[0]-a[0],b[1]-a[1]);return(b[0]-a[0])/length,(b[1]-a[1])/length
    def parts_of(row):return row.get('joined_parts')or[(row['source_path'],row['part'])]
    def crossing(point,ux,uy):
        """Faces that cross the direction (ux,uy), are long enough and pass through the point."""
        out=[]
        for k in sorted(int(q)for q in ftree.query(Point(point).buffer(touch))):
            c,d=faces[k][1],faces[k][2];vx,vy=unit(c,d)
            if abs(ux*vy-uy*vx)>=.7 and math.hypot(d[0]-c[0],d[1]-c[1])>=wall_min and flines[k].distance(Point(point))<=touch:out.append((vx,vy))
        return out
    def wall_between(p0,p1,ux,uy):
        """A crossing wall: parallel faces through both points."""
        return any(abs(v[0]*w[1]-v[1]*w[0])<=sin_tol for v in crossing(p0,ux,uy)for w in crossing(p1,ux,uy))
    extra=[];known={tuple(round(v,1)for v in(*a,*b))for _,a,b in faces}
    def add(row,a,b,parts):
        key=tuple(round(v,1)for v in(*a,*b))
        if key not in known:known.add(key);extra.append(({**row,'joined_parts':parts},a,b))
    for i,(row,a,b)in enumerate(faces):
        ux,uy=unit(a,b);end=Point(b)
        # Collinear parts across a crossing wall.
        for j in sorted(int(k)for k in ftree.query(end.buffer(gap+line_tol))):
            if j==i:continue
            c,d=faces[j][1],faces[j][2];vx,vy=unit(c,d)
            if abs(ux*vy-uy*vx)>sin_tol or ux*vx+uy*vy<0:continue
            if abs((c[0]-a[0])*uy-(c[1]-a[1])*ux)>line_tol or abs((d[0]-a[0])*uy-(d[1]-a[1])*ux)>line_tol:continue
            if gap_min<=(c[0]-b[0])*ux+(c[1]-b[1])*uy<=gap and wall_between(b,c,ux,uy):add(row,a,d,parts_of(row)+parts_of(faces[j][0]))
        # A face that stops at the near face of a crossing wall runs on to its far face.
        for sign,origin in((-1,a),(1,b)):
            dx,dy=sign*ux,sign*uy;reach=LineString([origin,(origin[0]+dx*gap,origin[1]+dy*gap)]);best=None
            for k in sorted(int(q)for q in ftree.query(reach.buffer(line_tol))):
                c,d=faces[k][1],faces[k][2];length=math.hypot(d[0]-c[0],d[1]-c[1])
                if length<wall_min:continue
                vx,vy=(d[0]-c[0])/length,(d[1]-c[1])/length;across=dx*vy-dy*vx
                if abs(across)<.7:continue
                t=((c[0]-origin[0])*vy-(c[1]-origin[1])*vx)/across
                along=(origin[0]+dx*t-c[0])*vx+(origin[1]+dy*t-c[1])*vy
                if gap_min<=t<=gap and-line_tol<=along<=length+line_tol and(best is None or t<best):best=t
            if best is not None:
                moved=(origin[0]+dx*best,origin[1]+dy*best)
                if wall_between(origin,moved,dx,dy):add(row,moved if sign<0 else a,b if sign<0 else moved,parts_of(row))
    return extra


def detect(strokes,scale,excluded,skip_ids=(),rules=None,concrete=frozenset()):
    """strokes: rows with points (pdf pt, y as stored) and color; returns (rows, variant).

    concrete: (source_path, part) of the strokes drawn as the concrete hatch of the legend. Its solid lines may be too sparse
    to prove a strip, and the dots of its dash-dot lines prove it instead: the lines are then handed over with the dots,
    or the wall would look like a speckled one."""
    R=rules or RULES;skip=set(skip_ids)
    ratio=1/math.tan(math.radians(R['hatch_angle_deg']))
    texture=[];faces=[];marks=[];dot_limit=R['dot_mark_max_size_mm']/scale
    for row in strokes:
        if not is_black(row)or row.get('dashes')not in SOLID or row['source_path']in skip:continue
        centre=mark_of(row,dot_limit)
        if centre is not None:marks.append((row,centre))
        for a,b in zip(row['points'],row['points'][1:]):
            dx,dy=abs(b[0]-a[0]),abs(b[1]-a[1]);length=math.hypot(dx,dy)*scale
            if min(dx,dy)>0 and abs(dx/dy-ratio)<R['hatch_ratio_tolerance']and R['hatch_min_length_mm']<length<R['hatch_max_length_mm']:
                texture.append((row,LineString([a,b]),1 if(b[0]-a[0])*(b[1]-a[1])>0 else-1))
            elif length>=R['face_min_length_short_mm']:faces.append((row,a,b))
    if not faces or not(texture or marks):return [],{'status':'no_source_face_strips','candidates':0}
    joined=join_faces(faces,scale,R);faces+=joined
    tlines=[t[1]for t in texture];tfamily=[t[2]for t in texture];ttree=STRtree(tlines)
    mtree=STRtree([m[1]for m in marks])if marks else None
    flines=[LineString([a,b])for _,a,b in faces];ftree=STRtree(flines)
    tol_normal=R['face_touch_tolerance_mm']/scale;dot_tolerance=R['dot_face_tolerance_mm']/scale;tol_short=R['face_touch_tolerance_short_mm']/scale;tol_junction=R['face_touch_tolerance_junction_mm']/scale
    distinct=R['hatch_distinct_spacing_short_mm']/scale;smin=R['width_min_mm']/scale;smin_junction=R['junction_width_min_mm']/scale;smax=R['width_max_mm']/scale
    excluded_empty=excluded is None or excluded.is_empty
    result=[];seen=set();drawn=len(faces)-len(joined);rejected={'two_directions':0,'sparse_hatch':0}
    # Phase 0 pairs the faces as drawn. Phase 1 pairs the extra faces of join_faces: weaker proof, kept as junction fill.
    for phase in(0,1):
        for i,(_,a,b)in enumerate(faces):
            length=math.hypot(b[0]-a[0],b[1]-a[1]);ux,uy=(b[0]-a[0])/length,(b[1]-a[1])/length;nx,ny=-uy,ux
            for j in sorted(int(k)for k in ftree.query(flines[i].buffer(smax))):
                if j<=i or(i>=drawn or j>=drawn)!=bool(phase):continue
                c,d=faces[j][1],faces[j][2];vx,vy=d[0]-c[0],d[1]-c[1];other=math.hypot(vx,vy)
                # Coordinates are quantised, so a short face (door end) is parallel only within a looser angle.
                little=min(length,other)*scale<R['face_min_length_mm']
                if abs(ux*vy-uy*vx)/other>R['parallel_sin_tolerance_short' if little else'parallel_sin_tolerance']:continue
                s=(c[0]-a[0])*nx+(c[1]-a[1])*ny
                if not(smin_junction if phase else smin)<=abs(s)<=smax:continue
                def proj(q):return(q[0]-a[0])*ux+(q[1]-a[1])*uy
                lo=max(0,min(proj(c),proj(d)));hi=min(length,max(proj(c),proj(d)))
                # A short face or a short overlap is only the door-end case: it needs the stroke proof and never the dot proof.
                stub=little or(hi-lo)*scale<R['overlap_min_mm']
                if(hi-lo)*scale<R['overlap_min_short_mm']:continue
                def band(start,end):
                    return Polygon([(a[0]+ux*start,a[1]+uy*start),(a[0]+ux*end,a[1]+uy*end),
                                    (a[0]+ux*end+nx*s,a[1]+uy*end+ny*s),(a[0]+ux*start+nx*s,a[1]+uy*start+ny*s)])
                quad=band(lo,hi);fa=flines[i];fc=flines[j]
                # Short pairs (door ends) take fewer strokes and a looser face touch; the stroke step is checked on lo2..hi2.
                short=stub or(hi-lo)*scale<R['short_strip_max_overlap_mm']
                tol=tol_short if short else tol_junction if phase else tol_normal;need=R['min_hatch_strokes_short'] if short or phase else R['min_hatch_strokes']
                zone=quad.buffer(tol);hits=[]
                for k in sorted(int(q)for q in ttree.query(quad)):
                    t=tlines[k]
                    if t.intersection(zone).length<.9*t.length:continue
                    e0,e1=Point(t.coords[0]),Point(t.coords[-1])
                    if(e0.distance(fa)<tol and e1.distance(fc)<tol)or(e0.distance(fc)<tol and e1.distance(fa)<tol):hits.append(k)
                # The hatch of masonry has one direction. Strokes of both directions from face to face are a zigzag or a cross
                # hatch (insulation, a shaft lining): the pair is dropped whole, the dot proof included. A stray stroke of
                # the other direction is tolerated up to max_minor_direction_share and is not counted.
                major=1 if 2*sum(tfamily[k]>0 for k in hits)>=len(hits)else-1
                if sum(tfamily[k]!=major for k in hits)>R['max_minor_direction_share']*len(hits):
                    rejected['two_directions']+=1;continue
                hits=[k for k in hits if tfamily[k]==major]
                counted=len(hits)
                if short or phase:
                    counted=0;last=None
                    for at in sorted(proj(tlines[k].interpolate(.5,normalized=True).coords[0])for k in hits):
                        if last is None or at-last>=distinct:counted+=1;last=at
                diagonal=None;sparse=[]
                if counted>=need:
                    along=[proj(q)for k in hits for q in tlines[k].coords]
                    lo2,hi2=max(lo,min(along)),min(hi,max(along))
                    spacing=(hi2-lo2)*scale/max(counted-1,1)
                    if(short or(hi2-lo2)*scale>=R['overlap_min_mm'])and spacing<=R['max_hatch_spacing_mm']:
                        # The step between neighbouring parallel strokes, across the strokes: a hatch sparser than the
                        # template allows is another symbol (a kerb, a beam below the cut plane), not masonry. The step
                        # of a hatch is constant on paper, so it is compared in points of the sheet, not in mm of the building.
                        across=hatch_step([tlines[k]for k in hits],proj,(ux,uy),distinct)
                        if across is not None and across<=R['max_hatch_step_pt']:diagonal=spacing
                        else:
                            rejected['sparse_hatch']+=1;sparse=[k for k in hits if(texture[k][0]['source_path'],texture[k][0].get('part'))in concrete]
                inside=[]
                if diagonal is None and mtree is not None and not stub and not phase:
                    # Dots and triangles of a block fill: small black marks whose centres lie between the faces, not on them.
                    # The dot proof keeps its own clearance: raising the stroke touch must not shrink the area the marks are counted in.
                    dtol=tol_short if short else dot_tolerance
                    core=quad.buffer(-dtol)
                    inside=[m for m in sorted(int(q)for q in mtree.query(core))if core.contains(marks[m][1])
                            and not(Point(marks[m][0]['points'][0]).distance(fa)<dtol and Point(marks[m][0]['points'][-1]).distance(fc)<dtol)
                            and not(Point(marks[m][0]['points'][0]).distance(fc)<dtol and Point(marks[m][0]['points'][-1]).distance(fa)<dtol)]
                    per_metre=len(inside)/max((hi-lo)*scale/1000,1e-9)
                    if len(inside)<R['dot_marks_min']or per_metre<R['dot_marks_min_per_m']:inside=[]
                    else:
                        # The marks must run along the whole overlap: no gap (also at the ends) wider than the template allows.
                        at=[lo]+sorted(proj(marks[m][1].coords[0])for m in inside)+[hi]
                        if max(y-x for x,y in zip(at,at[1:]))*scale>R['dot_marks_max_gap_mm']:inside=[]
                        # The marks must also fill the width: a cluster hugging one face means the pair is wrong.
                        across=[(marks[m][1].x-a[0])*nx+(marks[m][1].y-a[1])*ny for m in inside]
                        if inside and(max(across)-min(across))<R['dot_marks_min_spread']*abs(s):inside=[]
                        # A stipple field that goes on past the faces is a different object, not a strip between them.
                        sign=1 if s>0 else-1
                        for o0,o1 in((-sign*dtol,-s),(s+sign*dtol,2*s)):
                            outer=Polygon([(a[0]+ux*x+nx*o,a[1]+uy*x+ny*o)for x,o in((lo,o0),(hi,o0),(hi,o1),(lo,o1))])
                            around=sum(1 for m in mtree.query(outer)if outer.contains(marks[int(m)][1]))
                            if inside and around>R['dot_marks_outer_ratio_max']*len(inside):inside=[]
                if diagonal is None and not inside:continue
                blo,bhi=lo,hi
                if diagonal is not None:
                    # The faces may run on past the last stroke and the body takes that tail when they end within a few
                    # strokes' steps (the wall ends there). Faces that go on farther are more likely a door frame or an open
                    # doorway than a wall: such an end takes one step only.
                    cap=R['tail_max_spacings']*diagonal/scale;step=R['tail_open_spacings']*diagonal/scale
                    blo=lo if lo2-lo<=cap else lo2-step
                    bhi=hi if hi-hi2<=cap else hi2+step
                body=band(blo,bhi)
                key=tuple(round(v,1)for v in body.bounds)
                if key in seen:continue
                seen.add(key)
                region=body if excluded_empty else body.difference(excluded)
                if region.is_empty or region.area*scale*scale<R['min_strip_area_mm2']:continue
                drawn_lines=[{**texture[k][0],'points':list(cut.coords)}for k in(sparse if diagonal is None else hits)
                             for cut in get_parts(tlines[k].intersection(region))if cut.geom_type=='LineString'and cut.length*scale>.5]
                if diagonal is not None:lines=drawn_lines
                else:
                    dots=[{**marks[m][0],'points':[list(q)for q in marks[m][0]['points']]}for m in inside
                          if region.buffer(1e-9).contains(marks[m][1])and LineString(marks[m][0]['points']).length*scale>.5]
                    lines=dots and drawn_lines+dots
                if not lines:continue
                sources={q for f in(faces[i][0],faces[j][0])for q in(f.get('joined_parts')or[(f['source_path'],f['part'])])}
                row={'source_path':min(sources)[0],'source_boundary_parts':[list(q)for q in sorted(sources)],
                    'geometry':mapping(region),'fill':None,'hatch_lines':lines,'boundary_support_fraction':1,
                    'nominal_width_mm':None,'measured_short_side_mm':abs(s)*scale,
                    'strip_length_mm':(bhi-blo)*scale,'strip_angle_deg':math.degrees(math.atan2(uy,ux))%180,
                    'template_id':R['id'],'quantity_release_allowed':False}
                # Short-mode and dot strips lean on weaker proof: the caller keeps them only when they add a real area,
                # not a sliver beside material that is already claimed.
                if short or diagonal is None:row['added_area_floor_mm2']=R['new_evidence_min_added_area_mm2']
                # A strip proven only through a joined face may add just a pocket that touches material already claimed.
                if phase:row.update(junction_fill=True,added_area_cap_mm2=R['junction_max_added_area_mm2'])
                if diagonal is not None:
                    row.update(geometry_source='source_black_parallel_faces_with_diagonal_strokes_between_faces',
                        hatch_strokes=len(hits),hatch_spacing_mm=diagonal,hatch_step_mm=across*scale,hatch_step_pt=across,
                        material='masonry_or_partition_candidate; project material not independently confirmed')
                else:
                    row.update(geometry_source='source_black_parallel_faces_with_dot_marks_between_faces',
                        hatch_strokes=0,hatch_spacing_mm=None,dot_marks=len(inside),dot_marks_per_m=per_metre,
                        material='masonry_block_candidate; project material not independently confirmed')
                    # A short dot strip is as likely a window block or a frame as a pier of blocks: it is kept for review.
                    if(bhi-blo)*scale<R['dot_strip_min_length_mm']:row['review_reason']='dot_strip_shorter_than_min_length'
                result.append(row)
    return result,{'status':'source_black_face_pair_strips','candidates':len(result),'texture_parts':len(texture),
                   'face_parts':drawn,'joined_face_parts':len(joined),'junction_strips':sum(bool(r.get('junction_fill'))for r in result),'dot_mark_parts':len(marks),'dot_strips':sum('dot_marks'in r for r in result),
                   'rejected_two_direction_pairs':rejected['two_directions'],'rejected_sparse_hatch_pairs':rejected['sparse_hatch'],'hatch_angle_deg':R['hatch_angle_deg'],'white_underlay_required':False,
                   'material_assignment_verified':False}
