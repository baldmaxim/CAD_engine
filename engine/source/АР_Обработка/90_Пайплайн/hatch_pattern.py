"""Pattern of a masonry hatch: how its strokes run and how dense they stand on paper.

The gray of a hatch names nothing by itself: insulation is printed with the same ink as a zigzag or a cross, and a wall of
another level is outlined with it. The pattern is measured on a masonry sample (style_samples, legend_samples) and comes with
the operator profile as the optional field `masonry_hatch_samples`: up to 16 objects {gray, directions, density_per_pt} and,
for a sample of something that is not masonry (the insulation row of the same legend), `negative: true`. `directions` are the
shares of the hatch length in 12 directions of 15 degrees (0, 15, ... 165, page space without rotation, y down), a stroke
between two of them is divided; `density_per_pt` is the hatch length over the area. Both are sizes on paper: a pattern keeps
its step whatever the scale of the plan. Without the field nothing here runs.
"""
from __future__ import annotations
import collections
import math
import shapely
from shapely.geometry import LineString,mapping,shape
from shapely.ops import unary_union
from area_geometry import area_part
from masonry_speckle import FACE_MIN_SHARE,FACE_TOLERANCE_PT,is_wall_wide

FIELD='masonry_hatch_samples'
SAMPLE_KEYS={'gray','directions','density_per_pt'}
SAMPLES_MAX=16
GRAY_TOLERANCE=.018             # как у pipeline.isgray
DIRECTIONS=12
# Доля длины, лежащая в других направлениях, чем у образца. Измерено на 333 стенах двух листов: мелкий узор плит на обрезках
# 60 мм — до 0,23. Две стороны зигзага или креста против одной диагонали — 0,5, обрезок зигзага из трёх штрихов — 0,33.
DIRECTION_DISTANCE_MAX=.3
DENSITY_RATIO=(.5,2)            # плотность стены к плотности образца (на тех же стенах 0,74-1,26)
DENSITY_SAME=1.25               # плотность того же рисунка: им одним отличаются два материала с одинаковыми направлениями
INK_MIN_SHARE=.5                # краска образца — не меньше половины штриховки стены
BOUNDARY_PT=.1                  # линии вдоль контура — грани и рамка, а не штрихи
MIN_LINES=3
BLACK_GEOMETRY_SOURCE='source_white_fill_with_black_masonry_hatch_sample'
SAMPLE,NEGATIVE,AMBIGUOUS='sample','negative','ambiguous'


def _number(value):
    return not isinstance(value,bool)and isinstance(value,(int,float))and math.isfinite(value)


def check_samples(values,name):
    """ValueError (Russian) names the profile and the field."""
    if not isinstance(values,list):raise ValueError(f'{name}: {FIELD} — должен быть список')
    if len(values)>SAMPLES_MAX:raise ValueError(f'{name}: {FIELD} — не больше {SAMPLES_MAX} образцов')
    for number,item in enumerate(values):
        where=f'{name}: {FIELD}[{number}]'
        if not isinstance(item,dict)or not SAMPLE_KEYS<=set(item)<=SAMPLE_KEYS|{'negative'}:
            raise ValueError(f'{where} — поля gray, directions, density_per_pt и необязательное negative')
        if not _number(item['gray'])or not 0<=item['gray']<=1:raise ValueError(f'{where}: gray — число от 0 до 1')
        shares=item['directions']
        if not isinstance(shares,list)or len(shares)!=DIRECTIONS or any(not _number(v)or not 0<=v<=1 for v in shares)or abs(sum(shares)-1)>.02:
            raise ValueError(f'{where}: directions — {DIRECTIONS} долей от 0 до 1 с суммой 1')
        if not _number(item['density_per_pt'])or item['density_per_pt']<=0:raise ValueError(f'{where}: density_per_pt — положительное число')
        if not isinstance(item.get('negative',False),bool):raise ValueError(f'{where}: negative — true или false')


def measure(region,strokes,derotate=None):
    """Pattern {directions, density_per_pt, inks, lines} of the strokes [(points, gray)] inside the region, or None.

    Strokes along the outline are the faces of the wall or the frame of a swatch and are not counted."""
    if region.is_empty:return None
    shapely.prepare(region);edge=region.boundary.buffer(BOUNDARY_PT);shapely.prepare(edge)
    shares=[0.0]*DIRECTIONS;inks=collections.Counter();lines=0;step=180/DIRECTIONS
    for points,gray in strokes:
        for a,b in zip(points,points[1:]):
            if a==b:continue
            line=LineString([a,b]);inside=line.intersection(region)
            if not inside.length or edge.covers(inside):continue
            if derotate:a,b=derotate(a),derotate(b)
            place=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))%180/step;index=int(place);part=place-index
            shares[index%DIRECTIONS]+=inside.length*(1-part);shares[(index+1)%DIRECTIONS]+=inside.length*part
            inks[round(gray,3)]+=inside.length;lines+=1
    total=sum(shares)
    if not total:return None
    return{'directions':[value/total for value in shares],'density_per_pt':total/region.area,'inks':inks,'lines':lines}


def as_sample(pattern,gray,negative=False):
    """The measured pattern as an entry of the profile field."""
    return{'gray':round(gray,3),'directions':[round(v,3)for v in pattern['directions']],
           'density_per_pt':round(pattern['density_per_pt'],4),**({'negative':True}if negative else{})}


def _runs_alike(pattern,sample,turn):
    shares=sample['directions']
    return sum(abs(v-shares[(k+turn)%DIRECTIONS])for k,v in enumerate(pattern['directions']))/2<=DIRECTION_DISTANCE_MAX


def _same_ink(pattern,sample):
    own=sum(length for gray,length in pattern['inks'].items()if abs(gray-sample['gray'])<GRAY_TOLERANCE)
    return own>=INK_MIN_SHARE*sum(pattern['inks'].values())


def judge(pattern,samples):
    """SAMPLE: the masonry of a sample; NEGATIVE: a pattern that is not masonry; AMBIGUOUS: both; None: none of them.

    A pattern is compared as drawn, then turned by a quarter: a CAD may lay it along the wall. The density of a zigzag follows
    the thickness of the insulation, so a negative sample needs only its directions, and two patterns of the same directions
    are told apart only when the density of the wall is that of the masonry sample and far from the negative one."""
    if pattern is None:return None
    near=[(s,pattern['density_per_pt']/s['density_per_pt'])for s in samples if _same_ink(pattern,s)]
    for turn in(0,DIRECTIONS//2):
        alike=[(s,ratio)for s,ratio in near if _runs_alike(pattern,s,turn)]
        own=[ratio for s,ratio in alike if not s.get('negative')and DENSITY_RATIO[0]<=ratio<=DENSITY_RATIO[1]]
        other=[ratio for s,ratio in alike if s.get('negative')]
        if own and other:
            apart=any(1/DENSITY_SAME<=r<=DENSITY_SAME for r in own)and not any(DENSITY_RATIO[0]<=r<=DENSITY_RATIO[1]for r in other)
            return SAMPLE if apart else AMBIGUOUS
        if own or other:return SAMPLE if own else NEGATIVE
    return None


def detect_black(white,black_index,faces,claimed,scale,acceptance,samples,skip_ids=(),derotate=None):
    """Masonry rows of the white fills hatched in black like a black masonry sample, on a sheet whose other masonry is gray.

    The branches of black hatched walls do not run there: black strokes between two faces are usually another symbol. A sample
    of the profile names this one symbol, so only its own pattern between two drawn faces of a wall is taken."""
    rows=[]
    for item in white:
        if item['source_path']in skip_ids:continue
        region,_=area_part(shape(item['geometry']).difference(claimed))
        region=unary_union([part for part in shapely.get_parts(region)if part.area*scale*scale>=acceptance['min_area_mm2']
                            and 2*part.area/part.length*scale>=acceptance['min_effective_width_mm']])
        if region.is_empty or not is_wall_wide(region,scale):continue
        lines=black_index.clips(region,1/scale);pattern=measure(region,[(row['points'],0)for row in lines],derotate)
        if pattern is None or pattern['lines']<MIN_LINES or judge(pattern,samples)!=SAMPLE:continue
        free=region.boundary.difference(claimed.buffer(.2/scale))
        support=min(1,faces.support(free,FACE_TOLERANCE_PT)/free.length)if free.length else 0
        if support<max(FACE_MIN_SHARE,acceptance['min_boundary_fraction']):continue
        rows.append({**item,'geometry':mapping(region),'geometry_source':BLACK_GEOMETRY_SOURCE,'hatch_lines':lines,
            'nominal_width_mm':None,'measured_short_side_mm':None,'boundary_support_fraction':support,
            'material':'masonry_or_partition_candidate; project material not independently confirmed','quantity_release_allowed':False})
        claimed=claimed.union(region)
    return rows
