"""Wall bodies of a sheet whose walls have no white fill of their own (one white mask lies under the whole plan).

The detectors of black hatched and of speckled walls take white fills as candidates. When the export left a single mask
under the floor, the body of a wall is only the cell between its drawn black faces. Such a cell becomes a candidate fill
when it is as narrow as a wall, no narrow white fill holds it, and it is filled with the concrete hatch or the masonry
speckle of the legend. It is a candidate only: the detectors apply their own checks to it, as to a fill of the source.
Fewer than MIN_CELLS cells are a convention of the sheet only when they are large: connected walls make one cell.

A face may be broken where another view covers it, often with a strip of the wall behind it and with scraps of the face left
in the middle. The break between two collinear loose ends is closed only when the hatch of the wall ends beside it along
its whole length: an opening has no hatch, and its faces turn into the wall.
Runs only with the hatch or speckle signatures of a style profile; quantities are never released here.
"""
import math
import statistics
import shapely
from shapely.geometry import LineString,Point,Polygon,mapping,shape
from shapely.ops import polygonize,unary_union
from shapely.strtree import STRtree
from masonry_speckle import MARK_MAX_PT     # a shorter stroke is a mark of a pattern, not a face

TEMPLATE_ID='open-wall-cells-v1'
GEOMETRY_SOURCE='cell_between_source_black_faces_without_white_fill'
MAX_WIDTH_MM=600            # 2*area/perimeter; wider cells are rooms and hatched zones
MIN_HATCH_DENSITY=.002      # mm of hatch per mm2, as in the black hatch detectors
MIN_HATCH_LINES=3           # different lines: the pieces of one dash-dot line are one
MAX_PITCH_RATIO=1.5         # median step of the lines to the step of the legend hatch
ANGLE_TOLERANCE_DEG=3       # as for a hatch signature (plan_layers.HATCH_SIGNATURE_*)
SAME_LINE_PT=.05
MIN_CELLS=3
MIN_CELLS_AREA_MM2=2_000_000
OWN_FILL_SHARE=.5           # a cell mostly held by a narrow white fill is left to that fill
MAX_BREAK_MM=1000
BREAK_OFFSET_PT=.1          # how far from one line the two loose ends may be
BREAK_ANGLE_DEG=1
HATCH_END_PT=3              # a stroke ends this far from the line at most: 1 mm of paper, half of a 200 mm wall at 1:100
HATCH_END_GAP=1.5           # steps of the hatch without an end on the break
FACE_JOINT_PT=.02           # a skew face stops short of the face it abuts by the rounding of the PDF


def _segments(rows):
    return[(a,b)for row in rows for a,b in zip(row['points'],row['points'][1:])if a!=b]


def _narrow(region,scale):
    return region.length>0 and 2*region.area/region.length*scale<=MAX_WIDTH_MM


def loose_ends(network,shortest=0):
    """[(point, unit vector from the line outwards)] for the ends of the noded network that touch nothing, of the lines
    longer than `shortest`."""
    ends={}
    for line in shapely.get_parts(network):
        points=list(line.coords)
        for end,inner in((points[0],points[1]),(points[-1],points[-2])):ends.setdefault(end,[]).append(inner)
    result=[]
    for end,inner in ends.items():
        if len(inner)!=1:continue
        dx,dy=end[0]-inner[0][0],end[1]-inner[0][1];length=math.hypot(dx,dy)
        if length>shortest:result.append((end,(dx/length,dy/length)))
    return result


def _different(offsets):
    """Middles of the groups of offsets that lie closer than SAME_LINE_PT to each other, ascending."""
    groups=[]
    for value in sorted(offsets):
        if groups and value-groups[-1][-1]<=SAME_LINE_PT:groups[-1].append(value)
        else:groups.append([value])
    return[(group[0]+group[-1])/2 for group in groups]


def _is_hatch(strokes,steps):
    """True when the strokes hold MIN_HATCH_LINES different lines of a legend hatch, about as close as in the legend."""
    for direction,pitch in steps:
        nx,ny=-math.sin(math.radians(direction)),math.cos(math.radians(direction));offsets=[]
        for line in strokes:
            (x0,y0),(x1,y1)=line.coords;turn=abs(math.degrees(math.atan2(y1-y0,x1-x0))-direction)%180
            if min(turn,180-turn)<=ANGLE_TOLERANCE_DEG:offsets.append(nx*(x0+x1)/2+ny*(y0+y1)/2)
        lines=_different(offsets)
        if len(lines)>=MIN_HATCH_LINES and statistics.median(b-a for a,b in zip(lines,lines[1:]))<=MAX_PITCH_RATIO*pitch:return True
    return False


def _hatch_reaches(gap,hatch_ends,steps):
    """True when at least MIN_HATCH_LINES strokes end beside the gap, with no stretch without an end longer than HATCH_END_GAP
    steps. The strokes that end on the jambs of an opening come to the very ends of the gap and do not count."""
    a,b=gap.coords[0],gap.coords[-1]
    marks=[q for q in _different(gap.project(p)for p in hatch_ends if gap.distance(p)<=HATCH_END_PT)if SAME_LINE_PT<q<gap.length-SAME_LINE_PT]
    if len(marks)<MIN_HATCH_LINES:return False
    angle=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))
    for direction,pitch in steps:
        sine=abs(math.sin(math.radians(angle-direction)))
        if sine<.2:continue
        stops=[0,*marks,gap.length]
        if max(q-p for p,q in zip(stops,stops[1:]))<=HATCH_END_GAP*pitch/sine:return True
    return False


def broken_faces(network,hatch,steps,scale):
    """Lines that close the breaks of the faces: between collinear loose ends that look at each other, scraps of the face
    between them included."""
    ends=loose_ends(network,MARK_MAX_PT)
    if len(ends)<2 or not hatch:return[]
    tree=STRtree([Point(p)for p,_ in ends]);tips=[Point(p)for line in hatch for p in(line.coords[0],line.coords[-1])];tip_tree=STRtree(tips)
    found=[];cosine=math.cos(math.radians(BREAK_ANGLE_DEG))
    for i,(p,u)in enumerate(ends):
        for j in tree.query(Point(p),predicate='dwithin',distance=MAX_BREAK_MM/scale):
            q,v=ends[int(j)];dx,dy=q[0]-p[0],q[1]-p[1]
            if j<=i or u[0]*v[0]+u[1]*v[1]>-cosine:continue
            if dx*u[0]+dy*u[1]<=0 or abs(dx*u[1]-dy*u[0])>BREAK_OFFSET_PT:continue
            gap=LineString([p,q])
            if _hatch_reaches(gap,[tips[int(k)]for k in tip_tree.query(gap,predicate='dwithin',distance=HATCH_END_PT)],steps):found.append(gap)
    # A long break holds the shorter ones between its scraps.
    found.sort(key=lambda gap:-gap.length);kept=[]
    for gap in found:
        if not any(longer.buffer(2*BREAK_OFFSET_PT).covers(gap)for longer in kept):kept.append(gap)
    return kept


def detect(white,faces,hatch_rows,steps,speckle_index,scale,acceptance):
    """(candidate fills, record). `faces` — solid black strokes that are not hatch; `hatch_rows` — black strokes of the concrete
    hatch of the legend; `steps` — its (direction in degrees, pitch in pt) in the coordinates of the strokes."""
    hatch=[LineString(s)for s in _segments(hatch_rows)]
    if not faces or not(hatch or speckle_index):return[],{'status':'no_faces_or_signatures','candidates':0}
    network=unary_union([LineString(s)for s in _segments(faces)])
    bridges=broken_faces(network,hatch,steps,scale)
    # The faces are not moved to a grid: the detectors look for the ink of the boundary closer than such a grid would put it.
    joints=[LineString([(x,y),(x+u*FACE_JOINT_PT,y+v*FACE_JOINT_PT)])for(x,y),(u,v)in loose_ends(network)]
    if bridges or joints:network=unary_union([network,*bridges,*joints])
    fills=[g for g in(shape(row['geometry'])for row in white)if _narrow(g,scale)];fill_tree=STRtree(fills)
    hatch_tree=STRtree(hatch);sources=[LineString(row['points'])for row in faces];source_tree=STRtree(sources)
    rows=[];seen={'hatch':0,'speckle':0,'own_fill':0};small=acceptance['min_area_mm2']/scale**2;area=0
    for cell in polygonize(network):
        # The triangles and dots of the pattern are holes of the cell; the body of the wall has none of that size.
        cell=Polygon(cell.exterior,[ring for ring in cell.interiors if Polygon(ring).area>=small])
        if cell.area<small or not _narrow(cell,scale)or 2*cell.area/cell.length*scale<acceptance['min_effective_width_mm']:continue
        cuts=[(hatch[int(i)],hatch[int(i)].intersection(cell).length)for i in hatch_tree.query(cell)]
        if(sum(q for _,q in cuts)/(cell.area*scale)>=MIN_HATCH_DENSITY
           and _is_hatch([line for line,q in cuts if q>1/scale],steps)):kind='hatch'
        elif speckle_index is not None and speckle_index.detect(cell)is not None:kind='speckle'
        else:continue
        if sum(fills[int(i)].intersection(cell).area for i in fill_tree.query(cell))>=OWN_FILL_SHARE*cell.area:seen['own_fill']+=1;continue
        source=faces[int(source_tree.nearest(cell.exterior))]
        seen[kind]+=1;area+=cell.area*scale**2
        rows.append({'source_path':source['source_path'],'fill':[1.0,1.0,1.0],'geometry':mapping(cell),'cell_source':GEOMETRY_SOURCE,
                     'cell_evidence':kind,'source_crosses_crop':False})
    record={'candidates':len(rows),'cells':seen,'closed_face_breaks_mm':[round(q.length*scale)for q in bridges],'template_id':TEMPLATE_ID}
    if len(rows)<MIN_CELLS and area<MIN_CELLS_AREA_MM2:return[],{**record,'status':'insufficient_source_convention_instances'}
    return rows,{**record,'status':'wall_cells_without_white_fill'}
