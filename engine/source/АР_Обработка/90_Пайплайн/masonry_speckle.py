"""Masonry printed as a speckle: dots of one ink between the faces of a wall, without hatch lines.

A speckle is an ordinary symbol of concrete, insulation and floors as well, so the ink alone names nothing. The
signature is measured on the legend swatch of a masonry row (style_samples, legend_samples) and comes with the operator
profile as the optional field `masonry_speckle_signatures`: up to 8 objects {color:[r,g,b], pen, dots_per_pt2}. Without
the field nothing here runs.

A wall is a white fill of the plan that
  - holds dots of the signature about as densely as the swatch, everywhere, with no larger bare place;
  - holds no hatch: concrete is printed with the same dots between its diagonal strokes;
  - has both faces drawn and is not wider than a wall (a speckled floor or a legend swatch in a gray frame is not one).
Sizes of the ink are sizes on paper (PDF points): a pattern keeps its step on paper whatever the scale of the plan.
"""
from __future__ import annotations
import collections
import math
import shapely
from shapely.geometry import LineString,mapping,shape
from shapely.ops import unary_union
from shapely.strtree import STRtree
from area_geometry import area_part
from hatched_face_strips import RULES as FACE_STRIP_RULES
from masonry_thickness import OPEN_RADII_MM,opening

FIELD='masonry_speckle_signatures'
SIGNATURE_KEYS={'color','pen','dots_per_pt2'}
SIGNATURES_MAX=8
COLOR_TOLERANCE=.018            # как у подписи штриховки (plan_layers.HATCH_SIGNATURE_*)
PEN_TOLERANCE=.03
ANGLE_TOLERANCE_DEG=3
SAME_LINE_PT=.05
DOT_MAX_PENS=1.25               # отрезок не длиннее 1,25 пера печатается точкой
MARK_MAX_PT=1.5                 # до 0,5 мм бумаги — значок крапа (сторона треугольника), длиннее — штрих
HATCH_MIN_LINES=3               # штриховка — не меньше трёх параллельных линий одного пера и цвета
HATCH_MAX_PITCH_PT=15           # с шагом не реже 5 мм бумаги; реже — оси и выноски поперёк стены
SAMPLE_MIN_DOTS=8               # образец легенды: точек не меньше
SAMPLE_MIN_DOT_SHARE=.5         # и не меньше половины отрезков этой краски (соты утеплителя — не точки)
MIN_DOTS=3                      # короткий простенок: крап ложится неравномерно, точек бывает 4-5
DENSITY_RATIO=(.25,3)           # плотность точек к плотности образца: грубый отсев
REACH_STEPS=3                   # точка держит место вокруг себя на три средних шага крапа
MAX_BARE_SHARE=.1               # доля места без точек (заливка шире стены: проём, соседнее поле)
FACE_MIN_SHARE=.6               # одна грань длинной стены — меньше половины контура; больше 0,6 — начерчены обе
FACE_TOLERANCE_PT=.004          # как у границы кладки в plan_layers
BOUNDARY_PT=.1                  # линии вдоль контура — грани, а не штрихи
MAX_WIDTH_MM=FACE_STRIP_RULES['width_max_mm']
SEAM_MM=.5                      # шов между крапом и другим материалом: слитые встык, они стали бы одной конструкцией cad_walls
GEOMETRY_SOURCE='source_white_fill_with_masonry_speckle_signature'


def _number(value):
    return not isinstance(value,bool)and isinstance(value,(int,float))and math.isfinite(value)


def check_signatures(values,name):
    """ValueError (Russian) names the profile and the field."""
    if not isinstance(values,list):raise ValueError(f'{name}: {FIELD} — должен быть список')
    if len(values)>SIGNATURES_MAX:raise ValueError(f'{name}: {FIELD} — не больше {SIGNATURES_MAX} подписей')
    for number,item in enumerate(values):
        where=f'{name}: {FIELD}[{number}]'
        if not isinstance(item,dict)or set(item)!=SIGNATURE_KEYS:raise ValueError(f'{where} — ровно поля color, pen, dots_per_pt2')
        color=item['color']
        if not isinstance(color,list)or len(color)!=3 or any(not _number(c)or not 0<=c<=1 for c in color):
            raise ValueError(f'{where}: color — три числа [r, g, b] от 0 до 1')
        for key in('pen','dots_per_pt2'):
            if not _number(item[key])or item[key]<=0:raise ValueError(f'{where}: {key} — положительное число')


def same_ink(color,pen,signature):
    return abs(pen-signature['pen'])<=PEN_TOLERANCE and all(abs(a-b)<=COLOR_TOLERANCE for a,b in zip(color,signature['color']))


class SpeckleIndex:
    """Straight segments of a sheet of every colour, and the speckle signatures looked for among them."""
    def __init__(self,signatures=()):
        self.signatures=list(signatures);self.rows=[];self.shapes=[];self.tree=None

    def add(self,points,color,width,source=None):
        if color is None:return
        for a,b in zip(points,points[1:]):
            line=LineString([a,b])
            if line.length>0:self.rows.append((tuple(color),width,line.length,source));self.shapes.append(line)
        self.tree=None

    def near(self,region):
        if self.tree is None:self.tree=STRtree(self.shapes)
        return sorted(int(i)for i in self.tree.query(region,predicate='intersects'))

    def ink(self,region,near,signature):
        """Segments of the ink of the signature whose middle lies in the region; the dots come first in the pair."""
        own=[i for i in near if same_ink(*self.rows[i][:2],signature)and region.covers(self.shapes[i].interpolate(.5,normalized=True))]
        return[i for i in own if self.rows[i][2]<=DOT_MAX_PENS*signature['pen']],own

    def struck(self,region,near,signature):
        """True when the ink of the speckle also draws strokes here: these are the ends of a hatch, not a speckle.

        The swatch of a speckle has no such strokes, so a small piece of concrete with one or two of them is enough."""
        inner=region.buffer(-BOUNDARY_PT)
        length=sum(self.shapes[i].intersection(inner).length for i in near if self.rows[i][2]>MARK_MAX_PT and same_ink(*self.rows[i][:2],signature))
        return length*HATCH_MAX_PITCH_PT>=region.area

    def hatched(self,region,near):
        """True when parallel strokes of any ink fill the region: a hatch, whatever dots stand between its lines."""
        inner=region.buffer(-BOUNDARY_PT);groups=collections.defaultdict(list)
        for i in near:
            color,width,length,_=self.rows[i]
            if length<=MARK_MAX_PT:continue
            inside=self.shapes[i].intersection(inner).length
            if inside<=0:continue
            (x0,y0),(x1,y1)=self.shapes[i].coords
            groups[tuple(round(c,2)for c in color),round(width,2)].append((math.degrees(math.atan2(y1-y0,x1-x0))%180,inside,(x0+x1)/2,(y0+y1)/2))
        for strokes in groups.values():
            for angle in{round(row[0])for row in strokes}:
                parallel=[row for row in strokes if min(abs(row[0]-angle),180-abs(row[0]-angle))<=ANGLE_TOLERANCE_DEG]
                if len(parallel)<HATCH_MIN_LINES or sum(row[1]for row in parallel)*HATCH_MAX_PITCH_PT<region.area:continue
                nx,ny=-math.sin(math.radians(angle)),math.cos(math.radians(angle))
                offsets=sorted(nx*x+ny*y for _,_,x,y in parallel)
                if 1+sum(b-a>SAME_LINE_PT for a,b in zip(offsets,offsets[1:]))>=HATCH_MIN_LINES:return True
        return False

    def bare_share(self,region,dots,density):
        """Share of the region farther than REACH_STEPS mean steps of the speckle from every dot."""
        points=unary_union([self.shapes[i].interpolate(.5,normalized=True)for i in dots])
        return region.difference(points.buffer(REACH_STEPS/math.sqrt(density))).area/region.area

    def detect(self,region):
        """Evidence of the first signature the region is filled with, or None."""
        if not self.shapes or region.is_empty:return None
        shapely.prepare(region);near=self.near(region);hatched=None
        for number,signature in enumerate(self.signatures):
            dots,own=self.ink(region,near,signature);density=signature['dots_per_pt2']
            ratio=len(dots)/region.area/density
            if len(dots)<MIN_DOTS or not DENSITY_RATIO[0]<=ratio<=DENSITY_RATIO[1]or self.struck(region,near,signature):continue
            if hatched is None:hatched=self.hatched(region,near)
            if hatched:return None
            bare=self.bare_share(region,dots,density)
            if bare>MAX_BARE_SHARE:continue
            return{'signature_index':number,'signature':signature,'dots':len(dots),'density_ratio':ratio,'bare_share':bare,'segments':own}
        return None

    def sample(self,region):
        """Speckle signature of a legend swatch: the ink with most dots, or None when the swatch is not a speckle."""
        if not self.shapes or region.is_empty:return None
        shapely.prepare(region);near=self.near(region)
        inks=collections.Counter((tuple(round(c,3)for c in self.rows[i][0]),round(self.rows[i][1],3))for i in near
                                 if self.rows[i][2]<=DOT_MAX_PENS*self.rows[i][1])
        if not inks:return None
        color,pen=inks.most_common(1)[0][0];signature={'color':list(color),'pen':pen}
        dots,own=self.ink(region,near,signature)
        if len(dots)<SAMPLE_MIN_DOTS or len(dots)<SAMPLE_MIN_DOT_SHARE*len(own):return None
        if self.struck(region,near,signature)or self.hatched(region,near):return None
        density=len(dots)/region.area
        return None if self.bare_share(region,dots,density)>MAX_BARE_SHARE else{**signature,'dots_per_pt2':round(density,3)}


def is_wall_wide(region,scale):
    """Width of a wall: the effective width and the largest disc inside (at a crossing of two walls it is width * sqrt 2)."""
    return 2*region.area/region.length*scale<=MAX_WIDTH_MM and region.buffer(-MAX_WIDTH_MM/math.sqrt(2)/scale).is_empty


def detect(white,index,faces,claimed,scale,acceptance,skip_ids=()):
    """Masonry rows of the white fills filled with a speckle of the profile, outside the claimed material: (rows, variant).

    `faces` is the StrokeIndex of the wall faces of the sheet. An edge along the claimed material needs no face of its own."""
    rows=[];rejected=collections.Counter()
    for item in white:
        if item['source_path']in skip_ids:continue
        region,_=area_part(shape(item['geometry']).difference(claimed))
        region=unary_union([part for part in shapely.get_parts(region)if part.area*scale*scale>=acceptance['min_area_mm2']
                            and 2*part.area/part.length*scale>=acceptance['min_effective_width_mm']])
        found=index.detect(region)
        if found is None:continue
        if not is_wall_wide(region,scale):rejected['wider_than_a_wall']+=1;continue
        free=region.boundary.difference(claimed.buffer(.2/scale))
        support=min(1,faces.support(free,FACE_TOLERANCE_PT)/free.length)if free.length else 0
        if support<max(FACE_MIN_SHARE,acceptance['min_boundary_fraction']):rejected['faces_not_drawn']+=1;continue
        segments=found.pop('segments')
        rows.append({**item,'geometry':mapping(region),'geometry_source':GEOMETRY_SOURCE,'masonry_speckle_signature':found,
            'hatch_lines':[{**index.rows[i][3],'points':list(index.shapes[i].coords)}for i in segments],
            'nominal_width_mm':None,'measured_short_side_mm':None,'boundary_support_fraction':support,
            'material':'masonry_or_partition_candidate; project material not independently confirmed','quantity_release_allowed':False})
        claimed=claimed.union(region)
    return rows,{'status':'legend_speckle_signature','signatures':len(index.signatures),'candidates':len(rows),'rejected':dict(rejected)}


def keep_apart(masonry,scale):
    """Leave a seam of SEAM_MM between the speckled walls and the rest of the masonry of the sheet, in place.

    Masonry is one union in the DXF, and concrete read there as hatched masonry would lose its hatch among the dots of a
    speckled wall it touches: cad_walls.concrete_by_hatch looks at the strokes of the whole construction. The seam goes along
    the walls as masonry_thickness prints them, with the bevelled corners made square, or they would meet at a corner."""
    speckled=[row for row in masonry if row.get('geometry_source')==GEOMETRY_SOURCE]
    if not speckled:return
    other=unary_union([shape(row['geometry'])for row in masonry if row.get('geometry_source')!=GEOMETRY_SOURCE])
    other=other.union(opening(other,OPEN_RADII_MM[0]/scale)).buffer(SEAM_MM/scale,join_style='mitre')
    for row in speckled:row['geometry']=mapping(area_part(shape(row['geometry']).difference(other))[0])
