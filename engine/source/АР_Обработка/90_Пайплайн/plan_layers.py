"""Source-bound semantic candidates for one full vector plan, without new finishes."""
from __future__ import annotations
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import hatch_pattern
import pipeline as p
from report_layout import artifact_path
from shapely.geometry import Polygon,LineString,Point,box,mapping,shape
from shapely.ops import unary_union,polygonize
from shapely.strtree import STRtree
from shapely import get_parts
from shapely.errors import GEOSException
from shapely.prepared import prep
from facade_cladding import match_panels,TEMPLATE
from area_geometry import area_part

OUT=p.ROOT/'08_PDF_проход_v2'


def polygon_parts(geometry):
    if geometry.is_empty:return []
    if geometry.geom_type=='Polygon':return [geometry]
    return [part for part in getattr(geometry,'geoms',[])if part.geom_type=='Polygon'and part.area>1e-10]


def pdf_fill_region(paths,even_odd=False):
    """Honor compound fill winding; a nested hole must not become wall material."""
    rings=[];invalid=False
    for points in paths:
        if len(points)<4:continue
        if any(not math.isfinite(v)for pt in points for v in pt):raise ValueError('Non-finite source fill coordinates')
        poly=Polygon(points)
        if not poly.is_valid:invalid=True;continue
        if poly.area<1e-10:continue
        signed=sum(a[0]*b[1]-b[0]*a[1]for a,b in zip(points,points[1:]+points[:1]))
        rings.append((poly,1 if signed>0 else -1))
    if invalid:return winding_fill_faces(paths,even_odd)
    if not rings:return Polygon()
    # Most source underlays have disjoint paths. Preserve them exactly.
    if len(rings)==1:return rings[0][0]
    result=[]
    for face in polygonize(unary_union([poly.boundary for poly,sign in rings])):
        point=face.representative_point();owners=[sign for poly,sign in rings if poly.covers(point)]
        if (len(owners)%2 if even_odd else sum(owners)!=0):result.append(face)
    return unary_union(result)


def winding_fill_faces(paths,even_odd=False):
    """Node source segments and retain only faces selected by source winding.

    No coordinate is offset, snapped or buffered. Crossing/self-touching paths
    are evaluated as drawn, rather than repaired into an arbitrary polygon.
    """
    closed=[]
    for points in paths:
        if len(points)<4:continue
        ring=list(points)
        if ring[0]!=ring[-1]:ring.append(ring[0])
        closed.append(ring)
    segments=[LineString([a,b])for ring in closed for a,b in zip(ring,ring[1:])if a!=b]
    result=[]
    for face in polygonize(unary_union(segments)):
        pnt=face.representative_point();x,y=pnt.x,pnt.y;winding=0
        for ring in closed:
            for (ax,ay),(bx,by)in zip(ring,ring[1:]):
                cross=(bx-ax)*(y-ay)-(x-ax)*(by-ay)
                if ay<=y<by and cross>0:winding+=1
                elif by<=y<ay and cross<0:winding-=1
        if (winding%2!=0)if even_odd else(winding!=0):result.append(face)
    return unary_union(result)


class StrokeIndex:
    def __init__(self,items):
        self.items=items
        self.shapes=[LineString(item['points'])for item in items]
        self.tree=STRtree(self.shapes)

    def clips(self,region,minimum_length=1e-8):
        output=[]
        for index in self.tree.query(region):
            index=int(index);item=self.items[index];cut=self.shapes[index].intersection(region)
            pieces=[cut]if cut.geom_type=='LineString'else[g for g in getattr(cut,'geoms',[])if g.geom_type=='LineString']
            for piece in pieces:
                if piece.length>=minimum_length:output.append({**item,'points':list(piece.coords)})
        return output

    def support(self,boundary,tolerance):
        if boundary is None:raise ValueError('Boundary is missing: pass the boundary of an area (area_geometry.area_part)')
        pieces=self.clips(boundary.buffer(tolerance))
        return unary_union([LineString(item['points'])for item in pieces]).length if pieces else 0


class WallCore:
    """Wall region shrunk by .0001 once, with an index over its polygons: length of a line inside it without scanning the whole region."""
    def __init__(self,wall_region):
        self.parts=[part for part in get_parts(wall_region.buffer(-.0001))if part.geom_type=='Polygon']
        self.tree=STRtree(self.parts)

    def inside_length(self,line):
        return sum(line.intersection(self.parts[int(i)]).length for i in self.tree.query(line))


def thin_contour_candidates(wall_region,contour_tree,scale):
    """Source contours 4..40 mm outside a long axis-parallel face of the wall region: uncertain candidates, never plaster."""
    thin_candidates=[];seen=set();material_edges=[];core=None
    from verify_dwg import canonical_line
    for region in polygon_parts(wall_region):
        for ring in [region.exterior,*region.interiors]:
            pts=list(ring.coords)
            for a,b in zip(pts,pts[1:]):
                if math.dist(a,b)*scale<400:continue
                if abs(a[0]-b[0])*scale<.2 or abs(a[1]-b[1])*scale<.2:material_edges.append((a,b))
    for a,b in material_edges:
        axis=0 if abs(a[0]-b[0])>=abs(a[1]-b[1])else 1;normal=1-axis
        lo,hi=sorted((a[axis],b[axis]));face=(a[normal]+b[normal])/2
        band=LineString([a,b]).buffer(41/scale)
        for index in contour_tree.tree.query(band):
            item=contour_tree.items[int(index)]
            for first,second in zip(item['points'],item['points'][1:]):
                if abs(first[normal]-second[normal])*scale>.2:continue
                value=(first[normal]+second[normal])/2;gap=abs(value-face)*scale
                start,end=max(lo,min(first[axis],second[axis])),min(hi,max(first[axis],second[axis]))
                if not 4<=gap<=40 or(end-start)*scale<400:continue
                points=([(start,value),(end,value)]if axis==0 else[(value,start),(value,end)])
                line=LineString(points)
                if core is None:core=WallCore(wall_region)
                if core.inside_length(line)>line.length*.1:continue
                # Keep the uncertainty; a parallel contour does not identify plaster.
                key=canonical_line([(x*scale,y*scale)for x,y in points])
                if key in seen:continue
                seen.add(key);thin_candidates.append({'points':points,'gap_mm':gap,'source_path':item['source_path'],
                    'part':item['part'],'material':'unidentified','assign_as_plaster':False})
    return thin_candidates


def cross_hatch(lines,scale):
    positive=negative=0
    for item in lines:
        pts=item['points']if isinstance(item,dict)else item
        for a,b in zip(pts,pts[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1]
            if min(abs(dx),abs(dy))*scale>10:
                if dx*dy>0:positive+=1
                else:negative+=1
    return positive>=2 and negative>=2


def balanced_cross_hatch(lines,scale):
    lengths=[0.0,0.0];counts=[0,0];segments=[[],[]]
    for item in lines:
        points=item['points']
        for a,b in zip(points,points[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)*scale
            if length>=30 and min(abs(dx),abs(dy))>0 and .8<abs(dx/dy)<1.25:
                k=int(dx*dy>0);lengths[k]+=length;counts[k]+=1;segments[k].append(LineString([a,b]))
    fraction=min(lengths)/max(sum(lengths),1)
    if not(min(counts)>=2 and min(lengths)>=80 and fraction>=.2):return False
    # Masonry texture triangles meet at endpoints. Insulation diagonals cross
    # in their interiors; color and two directions alone are insufficient.
    tree=STRtree(segments[0])
    crossings=sum(len(tree.query(line,predicate='crosses'))for line in segments[1])
    return crossings>=3


def diagonal_direction_share(lines,scale):
    """Share of the weaker 45-degree direction in the length of diagonal hatch segments (0 .. 0.5), None without diagonals.

    Insulation is cross hatched: both directions carry the same length. Block masonry (a shaft wall beside the dark
    wedge of the shaft) has one hatch direction plus small triangle marks, so its weaker direction is close to zero."""
    lengths=[0.0,0.0]
    for item in lines:
        points=item['points']if isinstance(item,dict)else item
        for a,b in zip(points,points[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)*scale
            if length>=30 and min(abs(dx),abs(dy))>0 and .8<abs(dx/dy)<1.25:lengths[int(dx*dy>0)]+=length
    return min(lengths)/sum(lengths)if sum(lengths)else None


def diagonal_length_fraction(lines,scale):
    """Share of the hatch length (segments, any length) that lies in 45-degree diagonals of at least 30 mm, or None
    without hatch. A masonry hatch is mostly diagonals (dots and triangles add a little); a stone or tile pattern is not."""
    total=diagonal=0.0
    for item in lines:
        points=item['points']if isinstance(item,dict)else item
        for a,b in zip(points,points[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)*scale;total+=length
            if length>=30 and min(abs(dx),abs(dy))>0 and .8<abs(dx/dy)<1.25:diagonal+=length
    return diagonal/total if total else None


def buffered_strokes(strokes,radius):
    """Union of the buffers of the strokes. A set that GEOS cannot buffer at once is halved, down to single strokes;
    a single stroke that cannot be buffered covers nothing."""
    try:return unary_union(strokes).buffer(radius)
    except GEOSException:
        if len(strokes)<=1:return Polygon()
        half=len(strokes)//2
        return unary_union([buffered_strokes(strokes[:half],radius),buffered_strokes(strokes[half:],radius)])


def sampled_uncovered_area(region,strokes,radius):
    """(sample points, a lower bound of the uncovered area) for the region farther than `radius` from every stroke.

    Grid of step `radius`; a point counts when the disc of radius radius/2 around it lies in the region and the point is
    farther than 1.5 radius from every stroke: then the whole disc is uncovered. The discs of a grid of this step do not
    overlap, so the count times the disc area is never above the exact uncovered area. Vectorised, cheap on a whole floor."""
    import numpy as np
    import shapely
    half=radius/2
    if region.is_empty or not strokes:return 0,0.0
    inner=region.buffer(-half)
    if inner.is_empty:return 0,0.0
    x0,y0,x1,y1=inner.bounds
    xs,ys=np.meshgrid(np.arange(x0+half,x1,radius),np.arange(y0+half,y1,radius))
    xs,ys=xs.ravel(),ys.ravel();keep=shapely.contains_xy(inner,xs,ys);xs,ys=xs[keep],ys[keep]
    if not len(xs):return 0,0.0
    points=shapely.points(xs,ys)
    near=set(int(i)for i in STRtree(strokes).query(points,predicate='dwithin',distance=radius+half)[0])
    missing=len(points)-len(near)
    return missing,missing*math.pi*half*half


def uncovered_area(region,strokes,radius,limit,chunk=1500):
    """Area of the region farther than `radius` from every stroke; stops early once it is not above `limit`.

    The same value as region.difference(unary_union(strokes).buffer(radius)).area, taken in spatial chunks: one buffer
    of tens of thousands of strokes (a large underlay with every black stroke inside it) ends in std::bad_alloc.
    With more than 1500 strokes, a lower bound from a grid sample comes first (sampled_uncovered_area): when it is
    already above `limit` (a whole floor under one white mask), it is returned at once - the exact area is larger still
    and would only cost time (tens of minutes on an underground sheet)."""
    if len(strokes)>1500:
        _,bound=sampled_uncovered_area(region,strokes,radius)
        if bound>limit:return bound
    rest=region
    ordered=sorted(strokes,key=lambda line:(round(line.bounds[0]/(4*radius)),line.bounds[1]))
    for start in range(0,len(ordered),chunk):
        rest=rest.difference(buffered_strokes(ordered[start:start+chunk],radius))
        if rest.area<=limit:break
    return rest.area


def restore_split_columns(concrete,masonry,wall_index,scale,rule,concrete_index=None):
    """Columns whose monolith fill is cut by a wall drawn over them: the column gets its whole outline back.

    The grey fill of such a column is one source object of two rectangles (or a U shape) inside the thick closed outline
    of the whole column, or only a part of the column (the other part under the masonry underlay of the wall), and the
    rest of the outline is a masonry underlay. The outline of the column is the rotated rectangle of the fill together
    with the concrete hatch strokes that cross the fill (`concrete_index`): the hatch of a column runs over the whole
    column, under the wall too. The monolith row takes that rectangle and the masonry loses it. Conditions
    (`split_columns` extras): a small fill that leaves part of its rectangle empty, the rest of the rectangle lies in
    masonry, the rectangle is outlined by wall strokes. Returns the evidence rows; the lists `concrete` and `masonry` are
    changed in place (a restored column is a new dict, the source fill row is not changed). That the column is whole and the wall only abuts it is a reading of the drawing, so every restored column
    is recorded for review."""
    if not rule or not concrete or not masonry:return []
    shapes=[shape(row['geometry'])for row in masonry];tree=STRtree(shapes);restored=[];cut={}
    for position,row in enumerate(concrete):
        fill=shape(row['geometry'])
        if fill.area*scale*scale>rule['max_side_mm']**2:continue
        hatch=[]
        if concrete_index is not None:
            hatch=[concrete_index.shapes[int(i)]for i in concrete_index.tree.query(fill)if concrete_index.shapes[int(i)].intersects(fill)]
        rectangle=unary_union([fill,*hatch]).minimum_rotated_rectangle if hatch else fill.minimum_rotated_rectangle
        if rectangle.geom_type!='Polygon'or rectangle.area<=0:continue
        corners=list(rectangle.exterior.coords);sides=sorted(math.dist(a,b)*scale for a,b in zip(corners,corners[1:3]))
        if sides[0]<rule['min_side_mm']or sides[1]>rule['max_side_mm']or fill.area/rectangle.area>rule['max_fill_ratio']:continue
        rest=rectangle.difference(fill);near=[int(i)for i in tree.query(rectangle)if shapes[int(i)].intersects(rectangle)]
        if rest.is_empty or not near:continue
        share=rest.intersection(unary_union([shapes[i]for i in near])).area/rest.area
        support=min(1,wall_index.support(rectangle.boundary,.004)/rectangle.length)
        if share<rule['min_masonry_share_of_rest']or support<rule['min_outline_support']:continue
        restored.append({'source_path':row['source_path'],'sides_mm':[round(v,1)for v in sides],'fill_ratio':fill.area/rectangle.area,
            'masonry_share_of_rest':share,'outline_support':support,'outline_from_concrete_hatch':not rectangle.equals(fill.minimum_rotated_rectangle),
            'geometry':mapping(rectangle)})
        # A new row: the dict of the source fill stays as drawn for the other consumers of `fills`.
        concrete[position]={**row,'source_fill_geometry':row['geometry'],'geometry':mapping(rectangle),'column_outline_restored':True}
        for i in near:cut.setdefault(i,[]).append(rectangle)
    for i in sorted(cut,reverse=True):
        left,_=area_part(shapes[i].difference(unary_union(cut[i])))
        if left.is_empty or left.area*scale*scale<rule['min_masonry_left_mm2']:del masonry[i]
        else:masonry[i]={**masonry[i],'geometry':mapping(left),'cut_by_restored_column':True}
    return restored


def monolith_from_concrete_hatch(concrete,claimed,concrete_index,contours,scale,rule,view=None):
    """Monolith printed with its concrete hatch between thick contours, but without its grey fill (a curved wall whose
    fill path is self-intersecting and prints as slices or not at all, a short wall whose fill is missing).

    Only where concrete hatch strokes lie outside every monolith fill: around them the thick solid black contours
    (`contours`, LineStrings) and the outlines of the monolith fills are noded into faces. A face is monolith when its
    concrete hatch is as dense as inside the monolith fills of the sheet (at least min_density_ratio of their median)
    and it has the size and width of a wall (not a stair flight, not a room). Only the part of the face not claimed
    yet (`claimed`: monolith, masonry, insulation) is added, and only inside `view` (the frame of the view: the fills
    are cut by it, the hatch strokes and contours are not, so a face beyond the frame must not be read as a fill that
    the frame cut off). Returns the new monolith rows (`concrete_hatch_monolith` extras; no rule, no concrete hatch or too
    few hatched fills to know the hatch of the sheet: none)."""
    if not rule or concrete_index is None or not concrete or not contours:return []
    densities=sorted(row['concrete_hatch_density']for row in concrete if row.get('concrete_hatch_density'))
    if len(densities)<rule['min_reference_fills']:return []
    reference=densities[len(densities)//2];union=unary_union([shape(row['geometry'])for row in concrete])
    inside=prep(union)
    free=[k for k,line in enumerate(concrete_index.shapes)if not inside.covers(line)and line.difference(union).length>.5*line.length]
    if not free:return []
    tree=STRtree(contours);rows=[]
    for group in polygon_parts(unary_union([concrete_index.shapes[k].buffer(rule['cluster_radius_mm']/scale)for k in free])):
        # Strokes beyond the frame only help to close a face; a group wholly beyond it is not looked at.
        if view is not None and not group.intersects(view):continue
        window=box(*group.bounds).buffer(rule['cluster_radius_mm']/scale)
        local=[contours[int(i)]for i in tree.query(window)]
        if not local:continue
        for face in polygonize(unary_union(local+[union.boundary.intersection(window)])):
            if not face.intersects(group):continue
            area_mm2=face.area*scale*scale;width=2*face.area/max(face.length,1e-9)*scale
            if not rule['min_area_mm2']<=area_mm2<=rule['max_area_mm2']or width>rule['max_effective_width_mm']:continue
            strokes=[int(i)for i in concrete_index.tree.query(face)]
            density=sum(concrete_index.shapes[i].intersection(face).length for i in strokes)*scale/area_mm2
            if density<rule['min_density_ratio']*reference:continue
            added,_=area_part(face.difference(claimed)if view is None else face.intersection(view).difference(claimed))
            if added.is_empty or added.area*scale*scale<rule['min_area_mm2']:continue
            sources=sorted({concrete_index.items[i]['source_path']for i in strokes if concrete_index.shapes[i].intersects(added)})
            if not sources:continue
            rows.append({'source_path':sources[0],'fill':None,'geometry':mapping(added),'concrete_hatch_density':density,
                'geometry_source':'concrete_hatch_between_thick_contours_without_grey_fill','source_hatch_paths':sources,
                'reference_concrete_hatch_density':reference,'effective_width_mm':width,'restored_from_concrete_hatch':True,
                'material_confirmed':False,'quantity_release_allowed':False})
            claimed=claimed.union(added)
    return rows


def reference_hatch_density(densities,rule):
    """The masonry hatch density of this sheet (mm of hatch per mm2): the median over the underlays that pass the
    profile acceptance, or None when there are fewer than rule['min_underlays'] of them (or no rule).

    The hatch is printed at a constant step on paper, so its density in building millimetres depends on the sheet
    scale (1:200 — median 0.0122, 1:300 — 0.0069 on the same project). Density rules compare with this value, not
    with an absolute number."""
    if not rule or len(densities)<rule['min_underlays']:return None
    ordered=sorted(densities);middle=len(ordered)//2
    return ordered[middle]if len(ordered)%2 else(ordered[middle-1]+ordered[middle])/2


def sparse_hatch_applies(rows,reference,rule):
    """(rule or None, record): the sparse-hatch rule is kept for a sheet only while the sparse underlays are an exception.

    `rows` are (area_mm2, density, accepted by the profile acceptance) of the white underlays of the sheet. Many large
    underlays well below the reference (by count or by area, above max_share of the accepted large ones) are a second
    masonry hatch of the sheet (aerated blocks beside brick), not openings with a few strokes left: the rule is off."""
    if not rule or reference is None:return None,None
    large=[(a,d)for a,d,ok in rows if ok and a>=rule['min_area_mm2']]
    sparse=[(a,d)for a,d,ok in rows if sparse_underlay(a,d,reference,rule)]
    if not large or not sparse:return rule,None
    count=len(sparse)/len(large);area=sum(a for a,_ in sparse)/sum(a for a,_ in large)
    record={'sparse_underlays':len(sparse),'accepted_large_underlays':len(large),'count_share':count,'area_share':area}
    if max(count,area)>rule['max_share']:return None,{**record,'applied':False,'reason':'sparse_hatch_is_a_second_masonry_hatch_of_the_sheet'}
    return rule,{**record,'applied':True}


def sparse_underlay(area_mm2,density,reference,rule):
    """True for a large underlay whose hatch is much sparser than the masonry hatch of the sheet: not a wall.

    `rule` is the `sparse_hatch` block of the profile's acceptance extras, or None (the rule is off); `reference` is
    reference_hatch_density of the sheet, or None (the rule is off)."""
    return bool(rule)and reference is not None and area_mm2>=rule['min_area_mm2']and density<rule['max_density_ratio']*reference


def halftone_face_stroke(color,width,dashes):
    """True for a solid grey (not black, not white) stroke as wide as a wall face: the pen of a half-tone underlay.

    Walls printed with such faces are the reference image of another level; the thin-pen acceptance never takes them."""
    return(color is not None and max(color)-min(color)<.02 and .05<color[0]<.95 and .27<=width<=1
           and dashes in(None,'[] 0','[ ] 0'))


def thin_face_candidate(area_mm2,effective_width,density,reference,lines,scale,acceptance,rule,pattern=None):
    """True when thin solid black strokes may count as the boundary of this hatched underlay (`thin_faces` extras).

    A wall whose faces are drawn with a thin pen: the hatch must be the full masonry hatch of the sheet (`reference`,
    see reference_hatch_density; None turns the rule off) of one direction (a cross hatch is insulation) and the width
    must be a wall's width (not a 50 mm layer, not a wide hatched field). `pattern` is the verdict of hatch_pattern.judge
    on the samples of the profile: the sample rule takes only the pattern of a masonry sample."""
    if not rule or area_mm2<acceptance['min_area_mm2']or len(lines)<acceptance['min_hatch_lines']:return False
    if rule.get('from_sample'):
        return(pattern==hatch_pattern.SAMPLE and rule['min_effective_width_mm']<=effective_width<=rule['max_effective_width_mm']
               and density>=acceptance['min_hatch_density'])
    if reference is None:return False
    if not rule['min_effective_width_mm']<=effective_width<=rule['max_effective_width_mm']or density<rule['min_density_ratio']*reference:return False
    share=diagonal_direction_share(lines,scale);fraction=diagonal_length_fraction(lines,scale)
    return(share is not None and share<=rule['max_minor_direction_share']
           and fraction is not None and fraction>=rule['min_diagonal_fraction'])


def select_insulation(white_fills,opaque_candidates,hatch_index,scale):
    panels=[]
    for item in opaque_candidates:
        poly=shape(item['geometry'])
        if poly.geom_type!='Polygon':continue
        r=poly.minimum_rotated_rectangle
        pts=list(r.exterior.coords);length=max(math.dist(a,b)for a,b in zip(pts,pts[1:]))
        width=min(math.dist(a,b)for a,b in zip(pts,pts[1:]))
        if 30<=width*scale<=120 and length*scale>=150 and length/width>=3:panels.append(poly)
    panel_tree=STRtree(panels);result=[]
    for item in white_fills:
        poly=shape(item['geometry'])
        near=False
        for index in panel_tree.query(poly.buffer(35/scale)):
            panel=panels[int(index)]
            if poly.distance(panel)*scale>35:continue
            bounds=panel.bounds;axis=0 if bounds[2]-bounds[0]>=bounds[3]-bounds[1]else 1
            a,b=bounds[axis],bounds[axis+2];c,d=poly.bounds[axis],poly.bounds[axis+2]
            if min(b,d)-max(a,c)>=(b-a)*.5 and d-c<=(b-a)*1.2:near=True;break
        lines=hatch_index.clips(poly,3/scale)
        effective_width=2*poly.area/max(poly.length,1e-9)*scale
        balanced=35<=effective_width<=300 and balanced_cross_hatch(lines,scale)
        # Beside a panel the weak cross_hatch test is enough only while the diagonals are not of one direction:
        # a one-direction hatch with triangle marks is block masonry (shaft walls), not insulation.
        share=diagonal_direction_share(lines,scale)if near else None
        beside_panel=near and cross_hatch(lines,scale)and(share is None or share>=TEMPLATE['insulation_beside_panel_min_direction_share'])
        if len(lines)>=4 and(beside_panel or balanced):
            result.append({**item,'hatch_lines':lines,
                           'classification_evidence':'facade_cladding_adjacency_and_cross_hatch'if near else'balanced_cross_hatch_in_internal_wall_underlay'})
    return result


# --- Монолит по подписи штриховки (профиль: concrete_hatch_signatures) ---
# Монолит нарисован белой заливкой со штриховкой определённого цвета, пера, угла и шага. Регион-кандидат
# стены уходит в бетон, если по подписи совпала штриховка и она составляет основную часть штрихов региона.
HATCH_SIGNATURE_MAX_SEGMENT_PT=60       # штрих — прямой отрезок не длиннее 60 pt (из двух точек)
HATCH_SIGNATURE_COLOR_TOLERANCE=.018    # допуск цвета по каналу (как у pipeline.isgray)
HATCH_SIGNATURE_PEN_TOLERANCE=.03       # допуск пера, pt
HATCH_SIGNATURE_ANGLE_TOLERANCE_DEG=3   # допуск угла по модулю 180
HATCH_SIGNATURE_PITCH_TOLERANCE=.2      # допуск медианного шага: ±20 % от pitch_pt
HATCH_SIGNATURE_SAME_LINE_PT=.05        # линии с перпендикулярным смещением ближе этого — одна линия (разрезанные дырами куски)
HATCH_SIGNATURE_MIN_SHARE=.5            # линии подписи — не менее половины всех штрихов региона (иначе регион смешанный)
HATCH_SIGNATURE_BOUNDARY_PT=.1          # чёрный отрезок вдоль границы региона — граница, а не штрих
CONCRETE_SIGNATURE_GEOMETRY_SOURCE='source_white_fill_with_concrete_hatch_signature'
HINT_MASONRY_GEOMETRY_SOURCE='source_white_fill_with_hint_masonry_hatch_signature'
CLASS_INSULATION_TEMPLATE_ID='operator-hint-insulation-v1'


class HatchSignatureIndex:
    """Прямые штрихи страницы (любого цвета) и их совпадения с подписями бетонной штриховки профиля."""
    def __init__(self,signatures,derotate=None):
        self.signatures=signatures;self.derotate=derotate
        self.shapes=[];self.black=[];self.hits=[];self.tree=None

    def matches(self,color,width,angle):
        found=[]
        for number,signature in enumerate(self.signatures):
            if any(abs(c-s)>HATCH_SIGNATURE_COLOR_TOLERANCE for c,s in zip(color,signature['color'])):continue
            if abs(width-signature['pen'])>HATCH_SIGNATURE_PEN_TOLERANCE:continue
            difference=abs(angle-signature['angle_deg'])%180
            if min(difference,180-difference)>HATCH_SIGNATURE_ANGLE_TOLERANCE_DEG:continue
            found.append(number)
        return found

    def add(self,points,color,width):
        """points — отображаемые координаты PDF (y вниз); угол считается в пространстве страницы без поворота."""
        if color is None or len(points)!=2:return
        a,b=points;length=math.dist(a,b)
        if not 0<length<=HATCH_SIGNATURE_MAX_SEGMENT_PT:return
        if self.derotate:a,b=self.derotate(a),self.derotate(b)
        angle=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))%180
        self.shapes.append(LineString(points));self.black.append(max(color)<HATCH_SIGNATURE_COLOR_TOLERANCE)
        self.hits.append(self.matches(color,width,angle));self.tree=None

    def candidates(self,region,scale,min_lines):
        """Подписи, чьи штрихи составляют основную часть региона: dict по подписи в порядке индекса (без проверки шага)."""
        if not any(self.hits):return
        if self.tree is None:self.tree=STRtree(self.shapes)
        near=[int(i)for i in self.tree.query(region,predicate='intersects')]
        # Дешёвый отсев: ни одной подписи с нужным числом отрезков рядом с регионом.
        counts=collections.Counter(n for i in near for n in self.hits[i])
        if not counts or max(counts.values())<min_lines:return
        import shapely
        shapely.prepare(region)
        boundary=region.boundary.buffer(HATCH_SIGNATURE_BOUNDARY_PT)
        pieces=[]
        for i in near:
            cut=self.shapes[i].intersection(region)
            for part in get_parts(cut):
                if part.geom_type!='LineString'or part.length<1/scale:continue
                if self.black[i]and boundary.covers(part):continue
                (x0,y0),(x1,y1)=part.coords[0],part.coords[-1]
                pieces.append((i,part.length,((x0+x1)/2,(y0+y1)/2),(x1-x0,y1-y0)))
        if not pieces:return
        for number,signature in enumerate(self.signatures):
            mine=[q for q in pieces if number in self.hits[q[0]]];counted=len(pieces)
            if signature.get('pattern_marks'):
                # Штрих короче шага подписи не доходит от линии до линии: это метка рисунка бетона (треугольник, точка), а не вторая
                # штриховка. Чёрные штрихи считаются всегда: чёрным штрихуют и стены. Меток не может быть больше, чем самой штриховки
                # (по длине), иначе это короткие штрихи тонкой стены под общей заливкой с колонной и регион остаётся смешанным.
                marks=[q for q in pieces if number not in self.hits[q[0]]and not self.black[q[0]]and self.shapes[q[0]].length<signature['pitch_pt']]
                if sum(q[1]for q in marks)<sum(q[1]for q in mine):counted-=len(marks)
            if len(mine)<min_lines or len(mine)/counted<HATCH_SIGNATURE_MIN_SHARE:continue
            # Общая нормаль к штриховке: средний направляющий вектор, развёрнутый в одну полуплоскость.
            ux=uy=0.0
            for _,length,_,(dx,dy)in mine:
                norm=math.hypot(dx,dy)
                if norm==0:continue
                sign=1 if(dx>0 or(dx==0 and dy>0))else-1
                ux+=sign*dx/norm*length;uy+=sign*dy/norm*length
            norm=math.hypot(ux,uy)
            if norm==0:continue
            nx,ny=-uy/norm,ux/norm
            offsets=sorted(m[0]*nx+m[1]*ny for _,_,m,_ in mine)
            lines=[[offsets[0]]]
            for value in offsets[1:]:
                if value-lines[-1][-1]<HATCH_SIGNATURE_SAME_LINE_PT:lines[-1].append(value)
                else:lines.append([value])
            if len(lines)<max(2,min_lines):continue
            centers=[sum(group)/len(group)for group in lines]
            gaps=sorted(b-a for a,b in zip(centers,centers[1:]))
            median=gaps[len(gaps)//2]if len(gaps)%2 else(gaps[len(gaps)//2-1]+gaps[len(gaps)//2])/2
            yield {'signature_index':number,'signature':signature,'distinct_lines':len(lines),
                   'median_pitch_pt':median,'signature_share':len(mine)/counted,'region_strokes':len(pieces)}

    def detect(self,region,scale,min_lines):
        """Свидетельство подписи для региона или None. Первая сработавшая подпись по порядку индекса."""
        for found in self.candidates(region,scale,min_lines):
            if abs(found['median_pitch_pt']/found['signature']['pitch_pt']-1)>HATCH_SIGNATURE_PITCH_TOLERANCE:continue
            return found
        return None


# --- Статистика оформления страницы (hatch_signatures.json) ---
# Различные подписи штриховок белых заливок и цвета заливок страницы: по ним проверяющий (Claude) выбирает классы подписей
# (`hatch_classes` подсказок). Только чтение: на геометрию и классификацию не влияет.
HATCH_STATS_SCHEMA='quantor.cad_hatch_signatures.v1'
HATCH_STATS_NOISE_MM2=50_000            # подпись, занимающая суммарно меньше 0,05 м2, — шум
HATCH_STATS_EXAMPLES=3


def _circular_mean_180(values):
    """Среднее углов по модулю 180 (углы 179 и 1 дают 0)."""
    x=sum(w*math.cos(math.radians(2*a))for a,w in values);y=sum(w*math.sin(math.radians(2*a))for a,w in values)
    return(math.degrees(math.atan2(y,x))/2)%180


class HatchStatsIndex(HatchSignatureIndex):
    """Те же прямые штрихи страницы, но без заданных подписей: цвет, перо и угол группируются по допускам подписи."""
    def __init__(self,derotate=None):
        super().__init__([],derotate);self.raw=[]

    def matches(self,color,width,angle):
        self.raw.append((tuple(color),width,angle));return[]

    def group(self):
        """Жадная группировка (цвет, перо, угол) в порядке убывания числа штрихов; представитель группы — взвешенное среднее."""
        keys=collections.Counter((tuple(round(c,3)for c in color),round(width,3),round(angle,1)%180)for color,width,angle in self.raw)
        groups=[]
        for key,count in sorted(keys.items(),key=lambda row:(-row[1],row[0])):
            color,width,angle=key;target=None
            for number,group in enumerate(groups):
                difference=abs(angle-group['angle'])%180
                if(all(abs(a-b)<=HATCH_SIGNATURE_COLOR_TOLERANCE for a,b in zip(color,group['color']))
                   and abs(width-group['pen'])<=HATCH_SIGNATURE_PEN_TOLERANCE
                   and min(difference,180-difference)<=HATCH_SIGNATURE_ANGLE_TOLERANCE_DEG):target=number;break
            if target is None:groups.append({'color':color,'pen':width,'angle':angle,'members':[(key,count)]})
            else:groups[target]['members'].append((key,count))
        self.signatures=[];lookup={}
        for number,group in enumerate(groups):
            total=sum(count for _,count in group['members'])
            color=[sum(key[0][c]*count for key,count in group['members'])/total for c in range(3)]
            pen=sum(key[1]*count for key,count in group['members'])/total
            angle=_circular_mean_180([(key[2],count)for key,count in group['members']])
            self.signatures.append({'color':color,'pen':pen,'angle_deg':angle,'pitch_pt':None})
            for key,_ in group['members']:lookup[key]=number
        self.hits=[[lookup[(tuple(round(c,3)for c in color),round(width,3),round(angle,1)%180)]]for color,width,angle in self.raw]
        self.tree=None


def _stable_id(kind,color,*numbers):
    text='|'.join([kind,*(f'{c:.2f}'for c in color),*(f'{n:.2f}'for n in numbers)])
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]


def collect_hatch_statistics(stats_index,regions,fills,scale,min_lines):
    """Различные подписи штриховок и заливок страницы плана.

    regions — [(геометрия белой заливки без монолита, source_path)]; fills — все заливки страницы (dict с `fill`, `geometry`).
    Подпись штриховки региона определяется тем же кодом, что и подпись профиля (`HatchSignatureIndex.candidates`):
    доля штрихов не меньше 50 %, не меньше min_lines линий, медианный шаг. Регионы с близкими подписями (шаг ±20 %) сливаются.
    """
    to_mm2=scale*scale;found=[]
    if stats_index.raw:
        stats_index.group()
        for region,_ in sorted(regions,key=lambda row:(-row[0].area,row[1])):
            for candidate in stats_index.candidates(region,scale,min_lines):
                found.append((candidate['signature_index'],candidate['median_pitch_pt'],region))
    clusters=[]
    for group,pitch,region in found:
        for cluster in clusters:
            if cluster['group']==group and abs(pitch/cluster['pitch']-1)<=HATCH_SIGNATURE_PITCH_TOLERANCE:break
        else:
            cluster={'group':group,'pitch':pitch,'regions':[]};clusters.append(cluster)
        cluster['regions'].append((region,pitch))
        cluster['pitch']=sum(q for _,q in cluster['regions'])/len(cluster['regions'])
    result=[]
    for cluster in clusters:
        area=sum(region.area for region,_ in cluster['regions'])*to_mm2
        if area<HATCH_STATS_NOISE_MM2:continue
        signature=stats_index.signatures[cluster['group']]
        color=[round(c,3)for c in signature['color']];pen=round(signature['pen'],3)
        angle=round(signature['angle_deg'],1)%180;pitch=round(cluster['pitch'],2)
        examples=[[round(v,1)for v in region.bounds]for region,_ in cluster['regions'][:HATCH_STATS_EXAMPLES]]
        result.append({'id':_stable_id('hatch',color,pen,round(angle),pitch),'kind':'hatch','color':color,'pen_pt':pen,
                       'angle_deg':angle,'pitch_pt':pitch,'regions':len(cluster['regions']),'area_mm2':round(area,1),
                       'examples_bbox_pt':examples})
    colors=[]
    for item in sorted(fills,key=lambda row:-shape(row['geometry']).area):
        color=tuple(item['fill'])
        for entry in colors:
            if all(abs(a-b)<=HATCH_SIGNATURE_COLOR_TOLERANCE for a,b in zip(color,entry['color'])):break
        else:
            entry={'color':color,'items':[]};colors.append(entry)
        entry['items'].append(shape(item['geometry']))
    for entry in colors:
        area=sum(g.area for g in entry['items'])*to_mm2
        if area<HATCH_STATS_NOISE_MM2:continue
        color=[round(c,3)for c in entry['color']]
        result.append({'id':_stable_id('fill',color),'kind':'fill','color':color,'regions':len(entry['items']),'area_mm2':round(area,1),
                       'examples_bbox_pt':[[round(v,1)for v in g.bounds]for g in entry['items'][:HATCH_STATS_EXAMPLES]]})
    return sorted(result,key=lambda row:(-row['area_mm2'],row['id']))


def analyze(include_finishes=True, *, view_context=None, window_bays=None, persist=True):
    """Analyze a source view; transfer calls must supply its own facade evidence.

    The legacy no-argument entry keeps its historical pilot inputs. New views
    never inherit pilot coordinates, facade geometry, reviews or CAD files.
    """
    if view_context is not None and window_bays is None:
        raise ValueError('A new view requires independently detected window_bays')
    source=p.source();source_sha=p.digest(source);pdf=p.fitz.open(source)
    context=view_context or {}
    page_number=context.get('pdf_page',57);page=pdf[page_number-1]
    crop_values=context.get('crop_pdf_display_pt',tuple(page.rect))
    drawings=page.get_drawings();crop=p.fitz.Rect(crop_values);crop_shape=box(*crop_values)
    if view_context is None:
        record=json.loads(p.REGISTER.read_text(encoding='utf-8'))[56];view=record['views'][0]
    else:
        view=context
    scale=view['calibration']['mm_per_pdf_point']
    if not math.isfinite(scale) or scale<=0:raise ValueError('A positive source-bound scale is required')
    from material_profiles import select_profile,shaft_labels,acceptance_extras,thin_faces_rule,WALL_FACE_PEN_PT
    words=page.get_text('words');profile,profile_evidence=select_profile(drawings,words,page,crop,scale)
    extras=acceptance_extras(profile);thin_faces=thin_faces_rule(profile,extras);sparse_hatch=extras.get('sparse_hatch')
    def gray_in(color,values):return any(p.isgray(color,value)for value in values)
    hatch_grays=profile['masonry_hatch_gray'];concrete_hatch_grays=profile['concrete_hatch_gray'];alternate_grays=profile['alternate_boundary_gray']
    from pdf_graphics_state import fill_region as clipped_fill,clip_strokes
    fills=[];errors=[];hatches=[];concrete_hatches=[];wall_strokes=[];thin_wall_strokes=[];halftone_strokes=[];black_strokes=[];ink_strokes=[];alternate_boundary_strokes=[];winding_resolved=[];fill_clip_corrections=[];degenerate_geometry=[]
    geometry={}
    # Подписи бетонной штриховки профиля; без них ничего не собираем и результат прежний.
    signatures=profile.get('concrete_hatch_signatures')or[]
    if profile.get('concrete_hatch_pattern_marks'):signatures=[{**row,'pattern_marks':True}for row in signatures]
    # Подписи подсказок проверяющего (hatch_classes) стоят в индексе перед подписями профиля: решает первая сработавшая.
    hint_classes=((context.get('convert_hints')or{}).get('hatch_classes')or[])if context.get('convert_hints_state')is not None else[]
    all_signatures=[{'color':row['color'],'pen':row['pen_pt'],'angle_deg':row['angle_deg'],'pitch_pt':row['pitch_pt']}for row in hint_classes]+list(signatures)
    signature_classes=[row['class']for row in hint_classes]+['monolith']*len(signatures)
    derotate=None if not page.rotation else lambda point:tuple(p.fitz.Point(*point)*page.derotation_matrix)
    signature_index=HatchSignatureIndex(all_signatures,derotate)if all_signatures else None
    # Статистика оформления страницы собирается всегда и только читает: в data и summary не попадает.
    stats_index=HatchStatsIndex(derotate)
    # Точечный крап кладки из легенды: отдельный индекс, в штриховку (hatches) крап не попадает. Без поля профиля не собирается.
    import masonry_speckle
    speckle_index=masonry_speckle.SpeckleIndex(profile[masonry_speckle.FIELD])if profile.get(masonry_speckle.FIELD)else None
    # Рисунок штриховки образцов кладки: серый называет краску, а не материал. Без поля профиля рисунок не меряется.
    hatch_samples=profile.get(hatch_pattern.FIELD)or[]
    def paths(sid):
        if sid not in geometry:
            geometry[sid]=[{'points':[(v.x,-v.y)for v in path.flattening(distance=.2/scale,segments=3)],
                            'part':n,'closed':path.is_closed}for n,path in enumerate(p.path_parts(page,drawings[sid],1,(0,0)))]
        return geometry[sid]
    print('full plan: indexing source fills and strokes',flush=True)
    from recognition_progress import report as report_progress
    for sid,d in enumerate(drawings):
        if sid%1000==0:report_progress('Чтение контуров PDF',sid,len(drawings))
        rect=p.displayed_rect(page,d['rect'])
        if not p.overlaps(crop,rect):continue
        if d['type']in('f','fs'):
            try:
                raw_paths=[part['points']for part in paths(sid)]
                winding=any(len(points)>=4 and not Polygon(points).is_valid for points in raw_paths)
                region=pdf_fill_region(raw_paths,d.get('even_odd',False))
                region,clip_evidence=clipped_fill(page,sid,region)
                region=region.intersection(crop_shape)
                if clip_evidence:fill_clip_corrections.append({'source_path':sid,**clip_evidence})
                if winding:winding_resolved.append(sid)
                region,dropped=area_part(region)
                if dropped:degenerate_geometry.append({'stage':'source_fill','source_path':sid,'dropped_parts':dropped,
                    'kept_area_pdf_pt2':region.area,'action':'zero_area_parts_dropped'if not region.is_empty else'fill_skipped_no_area'})
                if not region.is_empty:
                    fills.append({'source_path':sid,'fill':list(d['fill']),'geometry':mapping(region),
                                  **({'source_fill_evaluation':'source_segment_noding_and_winding_rule'}if winding else{}),
                                  **({'source_clip_evidence':clip_evidence}if clip_evidence else{}),
                                  'source_crosses_crop':not crop.contains(rect)})
            except ValueError as error:errors.append({'source_path':sid,'error':str(error)})
        if d['type']not in('s','fs'):continue
        color=d.get('color');width=d.get('width')or 0
        parts=None;gray=gray_in(color,(0,*hatch_grays,*concrete_hatch_grays,*alternate_grays))
        if signature_index is not None or(color is not None and all(item[0]=='l'for item in d['items'])):
            cached=sid in geometry
            parts=clip_strokes(page,sid,paths(sid),mm_scale=scale)
            for part in parts:
                if signature_index is not None:signature_index.add(part['points'],color,width)
                stats_index.add(part['points'],color,width)
                if speckle_index is not None:speckle_index.add(part['points'],color,width,{'source_path':sid,'part':part['part']})
            # Штрихи только для статистики не держим в кэше контуров: он нужен лишь строкам стенового класса.
            if not cached and not gray and signature_index is None:geometry.pop(sid,None)
        # Straight strokes of every colour: unfilled_partition_strips checks that the interior of a wall pair is empty against them.
        if parts is not None:ink_strokes+=[{'points':part['points'],'color':color}for part in parts if len(part['points'])>=2]
        if not gray:
            # Half-tone wall faces are kept only to veto the thin-pen acceptance of a wall of another level.
            if thin_faces and halftone_face_stroke(color,width,d.get('dashes')):
                halftone_strokes+=[{'source_path':sid,'part':part['part'],'points':part['points']}
                    for part in clip_strokes(page,sid,paths(sid),mm_scale=scale)if len(part['points'])>=2]
            continue
        for part in parts if parts is not None else clip_strokes(page,sid,paths(sid),mm_scale=scale):
            if len(part['points'])<2:continue
            item={'source_path':sid,'part':part['part'],'points':part['points'],'closed':part['closed'],'width_pdf_pt':width,
                **{k:part[k]for k in('source_clip_evidence','native_part')if k in part}}
            # The half-tone outline of another level may have the very gray of the hatch: under the sample rule it vetoes too.
            if thin_faces and thin_faces.get('from_sample')and halftone_face_stroke(color,width,d.get('dashes')):halftone_strokes.append(item)
            if gray_in(color,hatch_grays):hatches.append(item)
            elif gray_in(color,concrete_hatch_grays):concrete_hatches.append(item)
            elif gray_in(color,alternate_grays):alternate_boundary_strokes.append(item)
            elif p.isgray(color,0):
                black_strokes.append(item)
                if .27<=width<=1 and d.get('dashes')in(None,'[] 0','[ ] 0'):wall_strokes.append(item)
                elif thin_faces and thin_faces['min_face_width_pt']<=width<.27 and d.get('dashes')in(None,'[] 0','[ ] 0'):thin_wall_strokes.append(item)
    hatch_index=StrokeIndex(hatches);wall_index=StrokeIndex(wall_strokes)
    # Faces drawn with a thin pen support a wall boundary only under the extra conditions of thin_faces (see the masonry loop).
    thin_wall_index=StrokeIndex(wall_strokes+thin_wall_strokes)if thin_wall_strokes else None
    halftone_index=StrokeIndex(halftone_strokes)if halftone_strokes else None
    white=[item for item in fills if p.isgray(item['fill'],1)]
    concrete=[item for item in fills if gray_in(item['fill'],profile['monolith_fill_gray'])]
    shaft_items=[item for item in fills if gray_in(item['fill'],profile['shaft_fill_gray'])and not gray_in(item['fill'],profile['monolith_fill_gray'])]
    # Monolith and shaft fills are structure/service marks, never facade cladding or insulation candidates.
    structural_ids={id(item)for item in concrete}|{id(item)for item in shaft_items}
    opaque=[item for item in fills if .05<max(item['fill'])<.65 and id(item)not in structural_ids]
    shafts=[{**item,'labels':shaft_labels(shape(item['geometry']).bounds,words,page,profile)}for item in shaft_items]
    # Concrete hatch inside every monolith-coloured fill (mm of hatch per mm2): a fill of that colour without the hatch is
    # not concrete of this level (an equipment base, a half-tone mark). Recorded only; the export decides what to do with it.
    concrete_index=StrokeIndex(concrete_hatches)if concrete_hatches else None
    concrete_hatch_length_mm=sum(line.length for line in concrete_index.shapes)*scale if concrete_index else 0.0
    if concrete_index is not None:
        for item in concrete:
            region=shape(item['geometry']);area_mm2=region.area*scale*scale
            item['concrete_hatch_density']=(sum(LineString(q['points']).length for q in concrete_index.clips(region))*scale/area_mm2)if area_mm2 else 0.0
    concrete_union,_=area_part(unary_union([shape(item['geometry'])for item in concrete]))
    print(f'full plan: {len(white)} white underlays; {len(concrete)} monolith fills; facade classification',flush=True)
    insulation=select_insulation(white,opaque,hatch_index,scale)
    if not hatches:
        # The same crossed insulation convention is printed in black on
        # underground plans. Triangular masonry strokes only meet at their
        # endpoints and must not pass balanced_cross_hatch's interior test.
        black_insulation=select_insulation(white,[],StrokeIndex(black_strokes),scale)
        known={q['source_path']for q in insulation}
        for q in black_insulation:
            if q['source_path']in known:continue
            # One underlay that GEOS cannot evaluate is skipped and recorded; it must not fail the whole sheet.
            try:g,dropped=area_part(shape(q['geometry']).difference(concrete_union))
            except GEOSException as error:
                degenerate_geometry.append({'stage':'black_insulation_region','source_path':q['source_path'],'dropped_parts':0,
                    'kept_area_pdf_pt2':0.0,'action':'region_skipped_no_area','error':str(error),'strokes':len(q['hatch_lines'])});continue
            if dropped:degenerate_geometry.append({'stage':'black_insulation_region','source_path':q['source_path'],'dropped_parts':dropped,
                'kept_area_pdf_pt2':g.area,'action':'zero_area_parts_dropped'if not g.is_empty else'region_skipped_no_area'})
            strokes=[LineString(r['points'])for r in q['hatch_lines']]
            # The ink length is the length of the union (overlapping strokes count once), as before.
            try:
                if g.is_empty or unary_union(strokes).length*scale/max(g.area*scale**2,1e-12)<.002:continue
                if uncovered_area(g,strokes,300/scale,max(1/scale**2,g.area*.005))>max(1/scale**2,g.area*.005):continue
            except GEOSException as error:
                degenerate_geometry.append({'stage':'black_insulation_region','source_path':q['source_path'],'dropped_parts':0,
                    'kept_area_pdf_pt2':g.area,'action':'region_skipped_no_area','error':str(error),'strokes':len(strokes)});continue
            insulation.append({**q,'geometry':mapping(g),'classification_evidence':'independent_black_diagonals_cross_in_interiors; native_white_insulation_candidate',
                'template_id':'native-black-crossed-insulation-v1','material_confirmed':False,'quantity_release_allowed':False})
    insulation_union,_=area_part(unary_union([shape(item['geometry'])for item in insulation]))
    # Monolith and insulation already claimed; detectors below exclude them. Empty area is Polygon(), never a collection without boundary.
    excluded_material,_=area_part(unary_union([concrete_union,insulation_union]))
    window=({'bays':window_bays}if window_bays is not None else
            json.loads((p.ROOT/'Пилот_Лист_9/Окна_проверка.json').read_text(encoding='utf-8')))
    profiles={};screens={};shared={}
    from verify_dwg import canonical_line
    for bay in window['bays']:
        if bay['status']not in('profile_template_matched','lamella_screen_candidate'):continue
        for part in bay['parts']:
            points=part['points_pdf_pt'];key=canonical_line([(x*scale,y*scale)for x,y in points])
            target=(shared if part['physical_role']=='shared_window_screen_junction'else
                    screens if bay['status']=='lamella_screen_candidate'else profiles)
            entry=target.setdefault(key,{'points':points,'owners':[],'source_parts':[],'role':part['physical_role']})
            entry['owners'].append(bay['id']);entry['source_parts']+=part['source_parts']
    ins_lines=[item['points']for region in insulation for item in region['hatch_lines']]
    candidates=[]
    for item in opaque:
        region=shape(item['geometry'])
        if region.geom_type=='Polygon':candidates.append({'source_path':item['source_path'],'fill':item['fill'],'points':list(region.exterior.coords)})
    cladding=match_panels(candidates,ins_lines,[item['points']for item in profiles.values()],scale,TEMPLATE)
    cladding_union=unary_union([Polygon(item['points'])for item in cladding])
    seed_color=(context['cladding_reference_color']if view_context is not None else
        json.loads((p.ROOT/'06_Справочник_элементов/Ревью_стен/У1_облицовка_геометрия.json').read_text(encoding='utf-8'))['components'][0]['fill'])
    references=[item for item in opaque if max(abs(a-b)for a,b in zip(item['fill'],seed_color))<.02]
    cladding_missing=sorted({item['source_path']for item in references}-{item['source_path']for item in cladding})
    print(f'full plan: cladding {len(cladding)}/{len(references)}; insulation {len(insulation)}; masonry classification',flush=True)
    from pdf_finish_engine import PDFContext,detect_stacks,recognize
    spans=p.native_spans(page,crop)
    pdf_context=PDFContext(black_strokes,spans,scale)
    assemblies,stack_keys=detect_stacks(white,hatch_index,pdf_context,scale)
    stack_fill_ids={assembly['source_fill']for assembly in assemblies}
    # A C112 core is hatched like insulation; once its six board interfaces are found it is the core, not insulation.
    # The core still cuts the underlays around it, as it did while it was insulation (masonry_cut).
    masonry_cut=insulation_union
    if any(item['source_path']in stack_fill_ids for item in insulation):
        insulation=[item for item in insulation if item['source_path']not in stack_fill_ids]
        insulation_union,_=area_part(unary_union([shape(item['geometry'])for item in insulation]))
    ins_ids={item['source_path']for item in insulation};masonry=[];white_rejected=[];acceptance=profile['masonry_acceptance'];measured=[]
    # Статистика оформления: регион — белая заливка без монолита (как у решения по подписи ниже), решение по подписям не влияет.
    stats_regions=[]
    for item in white:
        if item['source_path']in ins_ids or item['source_path']in stack_fill_ids:continue
        region,_=area_part(shape(item['geometry']).difference(concrete_union))
        if not region.is_empty:stats_regions.append((region,item['source_path']))
    try:
        context['hatch_signatures']={'schema':HATCH_STATS_SCHEMA,'pdf_page':page_number,'mm_per_pdf_point':scale,
            'noise_area_mm2':HATCH_STATS_NOISE_MM2,'min_hatch_lines':acceptance['min_hatch_lines'],
            'signatures':collect_hatch_statistics(stats_index,stats_regions,fills,scale,acceptance['min_hatch_lines'])}
    except GEOSException as error:
        context['hatch_signatures']={'schema':HATCH_STATS_SCHEMA,'pdf_page':page_number,'error':str(error),'signatures':[]}
    stats_index=None
    signature_regions=[];profile_monolith_regions=0;forced_masonry={};ignored_ids=set();ignored_regions=[];class_insulation=[];class_glazing=[]
    class_rows=(context.get('convert_hints_state')or{}).get('classes',[])
    if signature_index is not None:
        # Белая заливка со штриховкой подписи: класс подписи решает до кладки. monolith — регион из кладки уходит (concrete_union);
        # masonry — кладка независимо от обычных порогов; ignore — регион не берётся ни в монолит, ни в кладку.
        for item in white:
            if item['source_path']in ins_ids or item['source_path']in stack_fill_ids:continue
            region,_=area_part(shape(item['geometry']).difference(concrete_union))
            if region.is_empty:continue
            evidence=signature_index.detect(region,scale,acceptance['min_hatch_lines'])
            if evidence is None:continue
            number=evidence['signature_index'];klass=signature_classes[number]
            if number<len(hint_classes):
                row=class_rows[number];row['added']+=1;row['area_mm2']=round(row['area_mm2']+region.area*scale*scale,1)
            if klass=='monolith':
                if number>=len(hint_classes):profile_monolith_regions+=1
                signature_regions.append({**item,'geometry':mapping(region),'geometry_source':CONCRETE_SIGNATURE_GEOMETRY_SOURCE,
                                          'concrete_hatch_signature':evidence})
            elif klass=='masonry':forced_masonry[item['source_path']]=evidence
            elif klass=='insulation':
                # Insulation by the operator's class: a layer of its own (05_УТЕПЛИТЕЛЬ), never masonry; the later detectors do not take it.
                class_insulation.append({**item,'geometry':mapping(region),'hatch_lines':hatch_index.clips(region,1/scale),
                    'classification_evidence':'operator_hint_hatch_signature','template_id':CLASS_INSULATION_TEMPLATE_ID,
                    'hint_hatch_signature':evidence,'material_confirmed':False,'quantity_release_allowed':False})
                ignored_ids.add(item['source_path']);ignored_regions.append(region)
            elif klass=='glazing':
                # Glazing by the operator's class: its own layer (04_ОСТЕКЛЕНИЕ_ПО_КЛАССУ_ИИ), never masonry; the later detectors and
                # the hint-wall search do not take it. The consumer uses it as a source of the slab contour (cad_walls).
                class_glazing.append({**item,'geometry':mapping(region),'classification_evidence':'operator_hint_hatch_signature',
                    'template_id':'operator-hint-glazing-v1','hint_hatch_signature':evidence,'quantity_release_allowed':False})
                ignored_ids.add(item['source_path']);ignored_regions.append(region)
            else:ignored_ids.add(item['source_path']);ignored_regions.append(region)
        if class_insulation:
            insulation=insulation+class_insulation;ins_ids|={row['source_path']for row in class_insulation}
            insulation_union,_=area_part(unary_union([shape(item['geometry'])for item in insulation]))
        concrete=concrete+signature_regions
        concrete_union,_=area_part(unary_union([shape(item['geometry'])for item in concrete]))
        # Регион ignore — как занятый: поздние детекторы кладки по штриховке его не заберут.
        excluded_material,_=area_part(unary_union([concrete_union,masonry_cut,*ignored_regions]))
    for white_index,item in enumerate(white,1):
        if white_index%100==0:report_progress('Перегородки и штриховки',white_index,len(white))
        if item['source_path']in ins_ids or item['source_path']in stack_fill_ids or item['source_path']in ignored_ids:continue
        original=shape(item['geometry']);region,dropped=area_part(original.difference(concrete_union).difference(masonry_cut))
        if dropped:degenerate_geometry.append({'stage':'masonry_region','source_path':item['source_path'],'dropped_parts':dropped,
            'kept_area_pdf_pt2':region.area,'action':'zero_area_parts_dropped'if not region.is_empty else'region_skipped_no_area'})
        if region.is_empty:continue
        area_mm2=region.area*scale*scale;perimeter_mm=region.length*scale
        effective_width=2*area_mm2/perimeter_mm if perimeter_mm else 0
        lines=hatch_index.clips(region,1/scale)
        length_mm=sum(LineString(line['points']).length for line in lines)*scale
        support=wall_index.support(region.boundary,.004)
        boundary_fraction=min(1,support/max(region.length,1e-9))
        density=length_mm/max(area_mm2,1e-9)
        verdict=None
        if hatch_samples and lines:
            strokes=[(line['points'],sum(drawings[line['source_path']]['color'][:3])/3)for line in lines]
            verdict=hatch_pattern.judge(hatch_pattern.measure(region,strokes,derotate),hatch_samples)
        # The pattern of a negative sample (insulation of the same gray), or one that cannot be told from it, goes to review.
        foreign=verdict in(hatch_pattern.NEGATIVE,hatch_pattern.AMBIGUOUS)
        accepted=(not foreign and area_mm2>=acceptance['min_area_mm2'] and effective_width>=acceptance['min_effective_width_mm']
                  and(acceptance['max_effective_width_mm']is None or effective_width<=acceptance['max_effective_width_mm'])and len(lines)>=acceptance['min_hatch_lines']
                  and density>=acceptance['min_hatch_density'] and boundary_fraction>=acceptance['min_boundary_fraction'])
        measured.append((item,original,region,area_mm2,effective_width,lines,density,boundary_fraction,accepted,verdict))
    # The density rules of the extras compare with the masonry hatch of this very sheet (its step on paper is constant).
    reference_density=reference_hatch_density([row[6]for row in measured if row[8]],extras.get('hatch_density_reference'))
    sparse_hatch,sparse_record=sparse_hatch_applies([(row[3],row[6],row[8])for row in measured],reference_density,sparse_hatch)
    for item,original,region,area_mm2,effective_width,lines,density,boundary_fraction,accepted,verdict in measured:
        fragment=None;thin_support=None
        # A large underlay with a hatch much sparser than the masonry hatch of the sheet is not a wall (an opening in a
        # monolith wall with a few hatch strokes left under it): it goes to review, never to masonry.
        sparse=sparse_underlay(area_mm2,density,reference_density,sparse_hatch)
        foreign=verdict in(hatch_pattern.NEGATIVE,hatch_pattern.AMBIGUOUS)
        forced=forced_masonry.get(item['source_path']);class_only=False
        # Region taken only because of the class: the ordinary thresholds (and the sparse-hatch rule) would have refused it.
        # Its part outside the other masonry goes to its own DXF layer (architecture_transfer), so a consumer can judge it apart.
        if forced is not None:class_only=not accepted or sparse;sparse=foreign=False;accepted=True
        elif sparse or foreign:accepted=False
        elif not accepted and thin_wall_index is not None and thin_face_candidate(area_mm2,effective_width,density,reference_density,lines,scale,acceptance,thin_faces,verdict):
            # A wall outlined with a grey half-tone pen belongs to the reference image of another level: a thin black
            # line that happens to run along one of its faces (a grid axis, the edge of a monolith) proves nothing.
            halftone=0.0 if halftone_index is None else halftone_index.support(region.boundary,.004)/max(region.length,1e-9)
            if halftone<thin_faces['max_halftone_boundary_fraction']:
                thin_support=min(1,thin_wall_index.support(region.boundary,.004)/max(region.length,1e-9))
                accepted=thin_support>=acceptance['min_boundary_fraction']
        if not accepted and not sparse and not foreign:
            from wall_fragments import supported_remainder
            external=region.boundary.difference(concrete_union.buffer(.2/scale))
            external_fraction=min(1,wall_index.support(external,.004)/external.length)if external.length else 0
            fragment=supported_remainder(original,region,concrete_union,scale,area_mm2,effective_width,lines,density,boundary_fraction,external_fraction)
            accepted=fragment is not None
        if not accepted:
            if lines:white_rejected.append({'source_path':item['source_path'],'area_mm2':area_mm2,'effective_width_mm':effective_width,
                'hatch_parts':len(lines),'density':density,'boundary_fraction':boundary_fraction,'geometry':mapping(region),
                **({'reason':'hatch_sparser_than_masonry_on_a_large_underlay'}if sparse else
                   {'reason':'hatch_of_a_negative_sample'if verdict==hatch_pattern.NEGATIVE else'hatch_of_masonry_and_of_a_negative_sample'}if foreign else{})})
            continue
        short=None;nominal=None
        if region.geom_type=='Polygon':
            rect=region.minimum_rotated_rectangle;pts=list(rect.exterior.coords)
            if rect.area and region.area/rect.area>.98:
                short=min(math.dist(a,b)for a,b in zip(pts,pts[1:]))*scale
                nearest=min((80,100,200),key=lambda n:abs(n-short))
                if abs(nearest-short)<=10:nominal=nearest
        masonry.append({**item,'geometry':mapping(region),'hatch_lines':lines,
                        'geometry_source':'source_white_fill_supported_by_wall_hatch_and_boundary',
                        'nominal_width_mm':nominal,'measured_short_side_mm':short,'boundary_support_fraction':boundary_fraction,
                        'material':'masonry_or_partition_candidate; project material not independently confirmed'})
        if forced is not None:masonry[-1].update(geometry_source=HINT_MASONRY_GEOMETRY_SOURCE,hint_hatch_signature=forced,hint_class_only=class_only)
        if fragment:masonry[-1].update(fragment)
        elif thin_support is not None and boundary_fraction<acceptance['min_boundary_fraction']:
            masonry[-1].update(geometry_source='source_white_fill_supported_by_wall_hatch_and_thin_pen_boundary',
                boundary_support_fraction_with_thin_faces=thin_support,template_id='thin-pen-wall-faces-v1')
    contour_variant={'status':'not_required'};source_cells_variant={'status':'not_required'};unhatched_variant={'status':'not_required'}
    if not masonry and not hatches:
        from black_hatched_underlays import detect as detect_black_underlays
        additional,underlay_variant=detect_black_underlays(white,black_strokes+alternate_boundary_strokes,scale,
            excluded_material,stack_fill_ids)
        masonry.extend(additional)
        if additional:contour_variant=underlay_variant
        if additional:
            from source_hatched_cells_global import detect as source_hatched_cells
            colored=[{**row,'color':drawings[row['source_path']].get('color')}for row in black_strokes+alternate_boundary_strokes]
            recovered,source_cells_variant=source_hatched_cells(white,colored,scale,excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),'retained_existing_source_wall_geometry':True})
            from source_hatched_strips import detect as source_hatched_strips
            recovered,strip_variant=source_hatched_strips(white,colored,scale,
                excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),
                    'retained_existing_source_wall_geometry':True})
            source_cells_variant['source_face_strips']=strip_variant
            from native_hatched_regions import detect as native_hatched_regions
            recovered,native_variant=native_hatched_regions(white,colored,scale,
                excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),
                    'retained_existing_source_wall_geometry':True})
            source_cells_variant['native_clipped_regions']=native_variant
            from connected_hatched_regions import detect as connected_hatched_regions
            recovered,connected_variant=connected_hatched_regions(white,colored,scale,
                excluded_material,stack_fill_ids)
            claimed=unary_union([shape(row['geometry'])for row in masonry])
            for row in recovered:
                missing=shape(row['geometry']).difference(claimed)
                if missing.area*scale*scale>=3000:masonry.append({**row,'geometry':mapping(missing),
                    'retained_existing_source_wall_geometry':True})
            source_cells_variant['connected_native_regions']=connected_variant
    wall_cells=[];wall_cells_variant=None;cell_hatch=[]
    if signatures or speckle_index is not None:
        # Walls without a white fill of their own (one mask under the whole plan): the cells between their black faces.
        # Walls are hatched in black whatever the ink of the legend swatch is: pen and direction come from the signature.
        import open_wall_cells
        from black_hatched_underlays import detect as detect_black_underlays
        black_ink=HatchSignatureIndex([{**row,'color':(0.0,0.0,0.0)}for row in signatures],derotate);steps={}
        for row in black_strokes:
            count=len(black_ink.hits);black_ink.add(row['points'],(0.0,0.0,0.0),row['width_pdf_pt'])
            if len(black_ink.hits)==count or not black_ink.hits[-1]:continue
            # The longest stroke gives the direction on the displayed page: a dot of a dash-dot line is all rounding.
            cell_hatch.append(row);(x0,y0),(x1,y1)=row['points']
            steps[black_ink.hits[-1][0]]=max(steps.get(black_ink.hits[-1][0],(0,)),(math.dist(*row['points']),math.degrees(math.atan2(y1-y0,x1-x0))))
        hatch_rows={id(row)for row in cell_hatch}
        wall_cells,wall_cells_variant=open_wall_cells.detect(white,[row for row in wall_strokes if id(row)not in hatch_rows],cell_hatch,
            [(angle,signatures[number]['pitch_pt'])for number,(_,angle)in steps.items()],speckle_index,scale,acceptance)
        found,_=detect_black_underlays(wall_cells,black_strokes+alternate_boundary_strokes,scale,
            unary_union([excluded_material,*(shape(row['geometry'])for row in masonry)]),part_width_mm=acceptance['min_effective_width_mm'])
        masonry.extend(found);wall_cells_variant['accepted']={'hatch':len(found)}
    in_cells=[shape(row['geometry'])for row in masonry if row.get('cell_source')]
    if len(masonry)==len(in_cells)and not hatches:
        from contour_walls import detect as detect_contour_walls
        # The cells need thick faces: a contour of thin lines among them is found here, as on a sheet without cells.
        additional,contour_variant=detect_contour_walls(black_strokes,scale,unary_union([excluded_material,*in_cells])if in_cells else excluded_material)
        masonry.extend(additional)
    # Tilted masonry printed as black parallel faces with black diagonal hatching has no white underlay of its
    # shape, so the branches above never see it. Adds only what is not already claimed. Not run on a sheet whose
    # masonry is printed with the grey hatch of the profile: black strokes between two faces are another symbol there.
    from hatched_face_strips import detect as detect_hatched_face_strips,is_thick_enough,sheet_uses_grey_hatch,beside_insulation
    grey_hatch_length_mm=sum(line.length for line in hatch_index.shapes)*scale
    if sheet_uses_grey_hatch(grey_hatch_length_mm):
        face_strips,face_strip_variant=[],{'status':'not_run_sheet_masonry_is_grey_hatched','candidates':0}
    else:
        face_strips,face_strip_variant=detect_hatched_face_strips(
            [{**row,'color':drawings[row['source_path']].get('color'),'dashes':drawings[row['source_path']].get('dashes')}for row in black_strokes],
            scale,excluded_material,stack_fill_ids,concrete={(row['source_path'],row['part'])for row in cell_hatch})
    face_strip_variant['grey_hatch_length_mm']=grey_hatch_length_mm
    # Dot strips beside insulation and short dot strips are not taken as masonry, and not dropped either: a window
    # block and a pier or an outer wall of blocks look the same, so they go to review (the QA layer) with the reason.
    review_strips=[]
    for row in face_strips:
        reason=row.get('review_reason')or('dot_strip_beside_insulation'if beside_insulation(row,insulation_union,scale)else None)
        if reason:review_strips.append((row,reason))
    if review_strips:
        face_strips=[row for row in face_strips if not any(row is q for q,_ in review_strips)]
        for row,reason in review_strips:
            region=shape(row['geometry'])
            white_rejected.append({'source_path':row['source_path'],'area_mm2':region.area*scale*scale,'effective_width_mm':row['measured_short_side_mm'],
                'hatch_parts':len(row['hatch_lines']),'density':None,'boundary_fraction':row['boundary_support_fraction'],'geometry':row['geometry'],
                'reason':reason,'template_id':row['template_id'],'dot_marks':row.get('dot_marks'),'strip_length_mm':row['strip_length_mm']})
        face_strip_variant['dot_strips_to_review']={reason:sum(r==reason for _,r in review_strips)for reason in{r for _,r in review_strips}}
    claimed=unary_union([shape(row['geometry'])for row in masonry]);strips_added=0
    for row in face_strips:
        missing=shape(row['geometry']).difference(claimed)
        if row.get('junction_fill'):
            # Proven through a face joined across a crossing wall: only pockets that touch claimed material and stay small.
            missing=unary_union([part for part in get_parts(missing)if part.geom_type=='Polygon'
                and part.area*scale*scale<=row['added_area_cap_mm2']and part.distance(claimed)*scale<=40])
        if not missing.is_empty and missing.area*scale*scale>=row.get('added_area_floor_mm2',3000)and is_thick_enough(missing,scale):
            masonry.append({**row,'geometry':mapping(missing),'retained_existing_source_wall_geometry':True})
            claimed=claimed.union(missing);strips_added+=1
    if wall_cells_variant is not None:source_cells_variant['open_wall_cells']=wall_cells_variant
    source_cells_variant['hatched_face_strips']={**face_strip_variant,'added_after_claimed_difference':strips_added}
    black_samples=[row for row in hatch_samples if row['gray']<hatch_pattern.GRAY_TOLERANCE]
    if black_samples and hatches:
        # Ветки чёрной штриховки на листе с серой не работают: здесь ищется только рисунок чёрного образца профиля.
        black_walls=hatch_pattern.detect_black(white,StrokeIndex(black_strokes),thin_wall_index or wall_index,
            unary_union([claimed,excluded_material]),scale,acceptance,black_samples,ins_ids|stack_fill_ids|ignored_ids,derotate)
        masonry.extend(black_walls);claimed=unary_union([claimed,*(shape(row['geometry'])for row in black_walls)])
        source_cells_variant['masonry_black_sample']={'status':'black_masonry_sample_of_the_profile','candidates':len(black_walls)}
    if speckle_index is not None:
        # После веток чёрной штриховки: они работают, только пока кладка листа пуста.
        # A wall cell carries the path of a face, not of a fill: the skipped fills are taken out beforehand.
        speckled,source_cells_variant['masonry_speckle']=masonry_speckle.detect(
            [row for row in white if row['source_path']not in ins_ids|stack_fill_ids|ignored_ids]+wall_cells,speckle_index,
            thin_wall_index or wall_index,unary_union([claimed,excluded_material]),scale,acceptance)
        masonry.extend(speckled);wall_cells_variant['accepted']['speckle']=sum('cell_source'in row for row in speckled)
    # Partitions printed as two bare black lines (no fill, no hatch) are invisible to every branch above. Adds only what the claimed
    # material does not hold, and only strips that touch a structure and have an empty interior. Doors and windows are not found yet
    # at this point: window profile faces are skipped by their source parts, a door leaf is thinner than the thinnest wall pair.
    from unfilled_partition_strips import detect as detect_unfilled_partitions
    unfilled,unfilled_variant=detect_unfilled_partitions(
        [{**row,'color':drawings[row['source_path']].get('color'),'dashes':drawings[row['source_path']].get('dashes')}for row in black_strokes],
        ink_strokes,[shape(item['geometry'])for item in fills if not p.isgray(item['fill'],1)],scale,
        unary_union([shape(row['geometry'])for row in masonry]+[excluded_material]),
        {tuple(q)for bay in window['bays']for part in bay.get('parts',[])for q in part.get('source_parts',[])})
    masonry.extend(unfilled)
    source_cells_variant['unfilled_partition_strips']=unfilled_variant
    hint_state=context.get('convert_hints_state')
    if hint_state is not None:
        # Подсказки проверяющего (convert_hints.py): без них эта ветка не выполняется.
        import convert_hints
        masonry.extend(convert_hints.apply_walls(hint_state,context['convert_hints'],wall_strokes+thin_wall_strokes,scale,
            unary_union([shape(row['geometry'])for row in(*masonry,*concrete,*insulation,*class_glazing)])))
    restored_columns=restore_split_columns(concrete,masonry,wall_index,scale,extras.get('split_columns'),concrete_index)
    if restored_columns:concrete_union,_=area_part(unary_union([shape(item['geometry'])for item in concrete]))
    # Monolith drawn by its concrete hatch between thick contours where the grey fill is missing (curved walls).
    hatch_rule=extras.get('concrete_hatch_monolith')
    contours=[LineString(row['points'])for row in black_strokes if hatch_rule and(row['width_pdf_pt']or 0)>=hatch_rule['min_contour_width_pt']
              and drawings[row['source_path']].get('dashes')in(None,'[] 0','[ ] 0')]if hatch_rule else[]
    hatch_monolith=monolith_from_concrete_hatch(concrete,unary_union([concrete_union,masonry_cut,*[shape(item['geometry'])for item in masonry]]),
                                                concrete_index,contours,scale,hatch_rule,crop_shape)
    if hatch_monolith:
        concrete.extend(hatch_monolith);concrete_union,_=area_part(unary_union([shape(item['geometry'])for item in concrete]))
    if speckle_index is not None:masonry_speckle.keep_apart(masonry,scale)
    masonry_union=unary_union([shape(item['geometry'])for item in masonry])
    material_union=unary_union([masonry_union,insulation_union,concrete_union])
    wall_region,dropped=area_part(unary_union([masonry_union,concrete_union]))
    if dropped:degenerate_geometry.append({'stage':'wall_region','source_path':None,'dropped_parts':dropped,
        'kept_area_pdf_pt2':wall_region.area,'action':'zero_area_parts_dropped'})
    # Actual black source strokes adjacent to the material boundary, not the whole bounding box.
    wall_contours=wall_index.clips(wall_region.boundary.buffer(.005),.5/scale)
    all_hatch_union=unary_union([LineString(item['points']).intersection(crop_shape)for item in hatches])
    residual_hatch=all_hatch_union.difference(unary_union([masonry_union,masonry_cut]).buffer(.00002))
    unresolved_hatches=[list(line.coords)for line in get_parts(residual_hatch)if line.geom_type=='LineString'and line.length*scale>1]
    print(f'full plan: masonry fills {len(masonry)}, unresolved hatch pieces {len(unresolved_hatches)}; doors',flush=True)
    # Reapply the door template on this full calibrated plan.
    import door_detector as dd
    elements=dd.extract_elements(page,drawings,p.fitz.Rect(view['crop_pdf_display_pt']),scale,profile)
    from shapely.affinity import scale as scale_geometry
    linear_hosts=scale_geometry(wall_region,xfact=scale,yfact=-scale,origin=(0,0))
    proposals=dd.detect(elements,linear_leaf_hosts=linear_hosts)
    unmatched_door_arcs=[door for door in proposals if not door.get('leaf_source')]
    doors=[door for door in proposals if door.get('leaf_source')]
    for index,door in enumerate(doors,1):door['id']=f'DOOR_LEAF_{index:03}'
    reserved={tuple(component['source'])for door in doors for component in door['components']}
    wide_template=json.loads((Path(__file__).resolve().parent/'templates'/'door-wide-opening-v1.json').read_text(encoding='utf-8'))
    extra=dd.detect([e for e in elements if e.key not in reserved],circle_template=wide_template,id_start=len(doors)+1,linear_leaf_hosts=linear_hosts)
    extra=[door for door in extra if door['status']=='arc_and_leaf_geometrically_matched']
    for index,door in enumerate(extra,len(doors)+1):door['id']=f'DOOR_LEAF_{index:03}'
    doors+=extra
    from quantized_door_arcs import detect as source_quantized_doors
    reserved={tuple(component['source'])for door in doors for component in door['components']}
    quantized,quantized_candidates=source_quantized_doors(elements,scale,linear_hosts,reserved)
    for door in quantized:
        if door['leaf_source']:
            door['id']=f'DOOR_LEAF_{len(doors)+1:03}';doors.append(door)
        else:unmatched_door_arcs.append(door)
    assigned_arcs={tuple(door['arc_source'])for door in doors}
    unmatched_door_arcs=[door for door in unmatched_door_arcs if tuple(door['arc_source'])not in assigned_arcs]
    if hint_state is not None:
        reserved={tuple(component['source'])for door in doors for component in door['components']}
        hinted=convert_hints.apply_doors(hint_state,context['convert_hints'],[e for e in elements if e.key not in reserved],scale,linear_hosts,doors,len(doors)+1)
        doors+=hinted
        assigned_arcs={tuple(door['arc_source'])for door in doors}
        unmatched_door_arcs=[door for door in unmatched_door_arcs if tuple(door['arc_source'])not in assigned_arcs]
    # A closed door leaf drawn as a pair of faces looks like a partition; doors are known only now, so such strips leave here.
    if unfilled:
        from unfilled_partition_strips import drop_closed_door_leaves
        unfilled_kept,leaves_dropped=drop_closed_door_leaves(unfilled,doors,scale,unfilled_variant)
        if leaves_dropped:
            gone={id(row)for row in unfilled}-{id(row)for row in unfilled_kept}
            masonry=[row for row in masonry if id(row)not in gone]
            masonry_union=unary_union([shape(row['geometry'])for row in masonry])
            material_union=unary_union([masonry_union,insulation_union,concrete_union])
            wall_region,dropped=area_part(unary_union([masonry_union,concrete_union]))
            if dropped:degenerate_geometry.append({'stage':'wall_region_without_door_leaf_strips','source_path':None,'dropped_parts':dropped,
                'kept_area_pdf_pt2':wall_region.area,'action':'zero_area_parts_dropped'})
            wall_contours=wall_index.clips(wall_region.boundary.buffer(.005),.5/scale)
    if 'автостоян'in context.get('plan_title','').lower():
        from door_supported_partitions import detect as source_unhatched_partitions
        recovered,unhatched_variant=source_unhatched_partitions(black_strokes,scale,wall_region,doors,spans)
        masonry.extend(recovered)
        if recovered:
            masonry_union=unary_union([shape(row['geometry'])for row in masonry])
            wall_region,dropped=area_part(unary_union([masonry_union,concrete_union]));material_union=unary_union([wall_region,insulation_union])
            if dropped:degenerate_geometry.append({'stage':'wall_region_with_unhatched_partitions','source_path':None,'dropped_parts':dropped,
                'kept_area_pdf_pt2':wall_region.area,'action':'zero_area_parts_dropped'})
            wall_contours=wall_index.clips(wall_region.boundary.buffer(.005),.5/scale)
            linear_hosts=scale_geometry(wall_region,xfact=scale,yfact=-scale,origin=(0,0))
            reserved={tuple(c['source'])for door in doors for c in door['components']}
            recovered_doors=dd.detect([el for el in elements if el.key not in reserved],linear_leaf_hosts=linear_hosts,id_start=len(doors)+1)
            doors +=[q for q in recovered_doors if q['leaf_source']]
            for index,door in enumerate(doors,1):door['id']=f'DOOR_LEAF_{index:03}'
            assigned_arcs={tuple(door['arc_source'])for door in doors}
            unmatched_door_arcs=[door for door in unmatched_door_arcs if tuple(door['arc_source'])not in assigned_arcs]
    panel_systems={};source_swing_candidates=[];source_door_reconciliation=[]
    if 'автостоян'in context.get('plan_title','').lower():
        from source_panel_systems import detect as detect_source_panels
        from source_swing_doors import detect as detect_source_swing
        from source_system_integration import reconcile_doors
        panel_systems=detect_source_panels(black_strokes,mm_per_unit=scale,spans=spans)
        panel_parts=[(q['source_path'],q['part'])for q in panel_systems['suppress_standalone_door_parts']]
        direct_parts=[(q['source_path'],q['part'])for q in panel_systems['source_parts']
            if any(r.startswith(('parent_panel','embedded_wicket'))for roles in q['evidence_references'].values()for r in roles)]
        source_doors,source_swing_candidates=detect_source_swing(elements,scale,context=pdf_context,reserved=direct_parts)
        doors,source_door_reconciliation=reconcile_doors(doors,source_doors,panel_parts)
        assigned={tuple(k)for d in doors for k in d.get('arc_sources',[d['arc_source']])}|set(panel_parts)
        unmatched_door_arcs=[d for d in unmatched_door_arcs if tuple(d['arc_source'])not in assigned]
    openings=dd.group_openings(doors);lookup={element.key:element for element in elements}
    gate_leaves=[];gate_openings=[];gate_lines=[]
    if 'автостоян'in context.get('plan_title','').lower():
        from gate_detector import detect as detect_gates
        gate_leaves,gate_openings=detect_gates(elements,linear_hosts)
        for gate in gate_leaves:
            for component in gate['components']:
                key=tuple(component['source']);el=lookup[key]
                gate_lines.append({'points':[(x/scale,-y/scale)for x,y in el.points],
                    'door_id':gate['id'],'opening_id':gate['opening_id'],'source_path':key[0],'part':key[1],'role':component['role'],
                    **({'source_clip_evidence':el.source_clip_evidence}if el.source_clip_evidence else{})})
    door_lines=[];door_keys=set()
    for door in doors:
        for component in door['components']:
            key=tuple(component['source']);element=lookup[key]
            # A swing arc joined from exported fragments is drawn, and kept out of wall contours, fragment by fragment.
            for part_key,part_points in element.fragments or((key,element.points),):
                door_keys.add(part_key)
                door_lines.append({'points':[(x/scale,-y/scale)for x,y in part_points],
                                   'door_id':door['id'],'opening_id':door['opening_id'],'source_path':part_key[0],'part':part_key[1],'role':component['role'],
                                   **({'source_clip_evidence':element.source_clip_evidence}if element.source_clip_evidence else{})})
    wall_contours=[item for item in wall_contours if(item['source_path'],item['part'])not in door_keys]
    # Source contour candidates 4..40 mm outside a recognized wall face.
    print('full plan: ambiguous thin contours and coverage',flush=True)
    contour_tree=StrokeIndex([item for item in black_strokes if(item['source_path'],item['part'])not in door_keys and
                             drawings[item['source_path']].get('dashes')in(None,'[] 0','[ ] 0')])
    thin_candidates=thin_contour_candidates(wall_region,contour_tree,scale)
    if include_finishes:
        print('full plan: PDF layer stacks and existing finishes',flush=True)
        finishes=recognize(white,hatch_index,black_strokes,wall_region,thin_candidates,spans,scale,
                          prepared=(pdf_context,assemblies,stack_keys),
                          door_hinges=[{'point_mm':[door['center_mm'][0],-door['center_mm'][1]],'door_id':door['id'],
                                        'arc_source':door['arc_source']}for door in doors if door['leaf_source']])
    else:
        # C112 is a structural partition; plaster and finish detectors are paused.
        finishes={'plaster':[],'remaining':thin_candidates,'counts':{},'status':'paused'}
    boards=[band for assembly in assemblies for band in assembly['bands']if band['role']=='board']
    cores=[{**band,'hatch_lines':assembly['hatch_lines'],'infill_material':None}for assembly in assemblies for band in assembly['bands']if band['role']=='frame_zone']
    core_union=unary_union([shape(band['geometry'])for band in cores])
    residual_hatch=residual_hatch.difference(core_union.buffer(.00002))
    unresolved_hatches=[list(line.coords)for line in get_parts(residual_hatch)if line.geom_type=='LineString'and line.length*scale>1]
    plaster_union=unary_union([shape(row['geometry'])for row in finishes['plaster']])
    board_union=unary_union([shape(row['geometry'])for row in boards])
    summary={'pdf_page':page_number,'printed_sheet':context.get('printed_sheet','9'),'source_sha256':source_sha,'crop_pdf_display_pt':list(crop_values),
             'mm_per_pdf_point':scale,'source_fill_errors':errors,
             'cladding_symbol_references':len(references),'cladding_matches':len(cladding),'cladding_unmatched_source_paths':cladding_missing,
             'insulation_underlays':len(insulation),'class_glazing_regions':len(class_glazing),'monolith_source_fills':len(concrete),'shaft_fills':len(shafts),'masonry_source_fills':len(masonry),
             # Перо тонких граней в профиле есть, а образца, с которым сверять рисунок стены, нет: правило не работает.
             **({'thin_face_pen_without_samples':profile['masonry_face_min_pen_pt']}if thin_faces is None
                and(profile.get('masonry_face_min_pen_pt')or 1)<WALL_FACE_PEN_PT else{}),
             'material_profile':{'id':profile['id'],'evidence':profile_evidence},'concrete_hatch_length_mm':concrete_hatch_length_mm,
             'masonry_hatch_reference_density':reference_density,'sparse_hatch_rule':sparse_record,
             'restored_split_columns':restored_columns,
             'monolith_from_concrete_hatch':[{'source_hatch_paths':q['source_hatch_paths'],'area_mm2':shape(q['geometry']).area*scale*scale,
                 'effective_width_mm':q['effective_width_mm'],'density_ratio':q['concrete_hatch_density']/q['reference_concrete_hatch_density'],
                 'bounds_pdf_display_pt':list(shape(q['geometry']).bounds)}for q in hatch_monolith],
             'masonry_width_counts':dict(collections.Counter(str(item['nominal_width_mm'])for item in masonry)),
             'white_hatched_underlays_requiring_review':len(white_rejected),
             'wall_hatch_total_length_mm':all_hatch_union.length*scale,
             'unassigned_wall_hatch_length_mm':sum(LineString(line).length for line in unresolved_hatches)*scale,
             'strict_door_leaves':len(doors),'unmatched_door_arcs':len(unmatched_door_arcs),'door_opening_groups':len(openings),'double_door_groups':sum(o['kind']=='double_leaf'for o in openings),
             'wide_opening_door_leaves':len(extra),
             'door_scope':'leaves and swing arcs; frames and hardware require review',
             'door_source_parts_in_wall_contours':sum((i['source_path'],i['part'])in door_keys for i in wall_contours),
             'unique_profile_parts':len(profiles),'shared_window_screen_parts':len(shared),'lamella_screen_parts':len(screens),
             'thin_parallel_contours_candidates':len(thin_candidates),'thin_contour_classes':finishes['counts'],
             'thin_parallel_contours_requiring_review':len(finishes['remaining']),
             'existing_plaster_20_contours':len(finishes['plaster']),'compound_stacks':len(assemblies),
             'compound_board_bands':len(boards),'frame_zones_with_unspecified_infill':len(cores),
             'native_cad_required_for_recognition':False,'analysis_version':'pdf-finish-engine-v2',
             'finish_rules_sha256':{name:p.digest(Path(__file__).resolve().parent/name)for name in(
                 'pdf_finish_engine.py','templates/c112-layer-stack-v1.json','templates/existing-plaster-20-v1.json','templates/thin-contour-context-v1.json')},
             'plaster_inside_host_mm2':plaster_union.intersection(wall_region).area*scale*scale,
             'boards_inside_host_mm2':board_union.intersection(wall_region).area*scale*scale,
             'core_inside_insulation_mm2':core_union.intersection(insulation_union).area*scale*scale,
             'cladding_inside_insulation_mm2':cladding_union.intersection(insulation_union).area*scale*scale,
             'cladding_inside_monolith_mm2':cladding_union.intersection(concrete_union).area*scale*scale,
             'masonry_inside_monolith_mm2':masonry_union.intersection(concrete_union).area*scale*scale,
             'masonry_inside_insulation_mm2':masonry_union.intersection(insulation_union).area*scale*scale,
             'new_finish_added':False,'independent_completeness_confirmed':False,'quantity_release_allowed':False,
             'calibration_status':view['calibration']['status'],'batch_enabled':False}
    summary['processing_mode']='finishes' if include_finishes else 'architecture'
    if signatures:
        summary['concrete_hatch_signatures']={'configured':len(signatures),'monolith_regions':profile_monolith_regions,
            'min_share':HATCH_SIGNATURE_MIN_SHARE,'straight_strokes_indexed':len(signature_index.shapes)}
    summary['contour_wall_variant']=contour_variant
    summary['source_wall_cell_variant']=source_cells_variant
    summary['unhatched_source_wall_variant']=unhatched_variant
    summary['source_winding_reconstructed_fill_paths']=winding_resolved
    summary['native_pdf_clipping_applied']=True
    summary['source_fill_clip_corrections']=fill_clip_corrections
    summary['degenerate_source_geometry']=degenerate_geometry
    summary['single_line_door_leaves']=sum(q.get('leaf_geometry',{}).get('method')=='single_source_radial_line_and_two_host_contacts'for q in doors)
    summary['finish_processing_enabled']=include_finishes
    from stepped_source_glazing import detect as detect_stepped_glazing
    from source_system_integration import source_keys_from_rows
    glazing_excluded=door_keys|{(q['source_path'],q['part'])for q in gate_lines}
    glazing_excluded|=source_keys_from_rows([*screens.values(),*shared.values(),*cladding])
    stepped_glazing=detect_stepped_glazing(black_strokes,fills,hatches,scale,glazing_excluded)
    data={'summary':summary,'cladding':cladding,'cladding_reference':references,'insulation':insulation,'glazing_class':class_glazing,'monolith':concrete,'shafts':shafts,
          'masonry':masonry,'masonry_underlays_requiring_review':white_rejected,'wall_contours':wall_contours,
          'profiles':list(profiles.values()),'screens':list(screens.values()),'shared':list(shared.values()),
          'doors':doors,'unmatched_door_arcs':unmatched_door_arcs,'door_lines':door_lines,'openings':openings,
          'source_quantized_arc_candidates':quantized_candidates,
          'source_panel_systems':panel_systems,'source_swing_candidates':source_swing_candidates,
          'source_door_reconciliation':source_door_reconciliation,
          'source_stepped_glazing':stepped_glazing,
          'gate_leaves':gate_leaves,'gate_openings':gate_openings,'gate_lines':gate_lines,
          'unresolved_hatches':unresolved_hatches,'thin_contours':finishes['remaining'],
          'thin_candidates':thin_candidates,'finish_detection':finishes,'plaster':finishes['plaster'],
          'compound_stacks':assemblies,'compound_boards':boards,'compound_core':cores}
    pdf.close()
    if persist:
        cache=artifact_path(OUT,'Геометрия_и_происхождение.json.gz');cache.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(cache,'wt',encoding='utf-8')as stream:json.dump(data,stream,ensure_ascii=False,separators=(',',':'))
        p.write_json(artifact_path(OUT,'Проверка_классификации.json'),summary)
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return data


if __name__=='__main__':analyze()
