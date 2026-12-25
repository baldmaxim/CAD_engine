"""Scale from the grid of coordination axes (ADR-0057, stage E4, step 2 of the scale cascade).

The axis marks of a plan (circles with a number or a letter) sit in rows and columns outside the plan; between a
row of marks and the plan run dimension chains whose numbers say the distance between neighbouring axes. The
distance between two axes on the page (centres of their marks, points) divided into the printed number (millimetres)
is a scale control. Two directions (vertical axes -> x, horizontal axes -> y) must both give at least
MIN_CONTROLS controls that agree. The printed "M 1:NN" is only a veto, never a source.

Moved from generators/cad_walls/cad_walls/axes.py (the engine archive packs engine/source only, so the generator
cannot be imported): the mark circle test, the line through a mark centre, the mark text reader. Not moved: split
rings, SHX annotations, oblique axis families, the scheme of buildings, merging of neighbour sections. Constants are
the values of generators/cad_walls/params/v1.json.

Differences from the generator that the scale needs:
 - a group of mark circles is not chosen by a score; each diameter group is run through the whole acceptance rule,
   and the group whose marks stand in rows/columns with labels forming an axis sequence (digits ascending/descending,
   or letters in alphabet order) and whose dimension chains agree is the grid. Apartment numbers in circles of a
   smaller diameter (scattered, no sequence) cannot win by their number;
 - a text printed twice in the PDF (same text, same place; or one span with the text doubled, "1111" for "11")
   is one label;
 - controls are counted per interval between axes, never per text span.
"""
from __future__ import annotations

import collections
import math
import re
import statistics
from dataclasses import dataclass

import numpy as np
import pymupdf as fitz

AXIS_RULES_REVISION = '2026.12.25'

# Mark circle (cad_walls params v1).
BUBBLE_MIN_D = 8.0
BUBBLE_MAX_D = 40.0
SQUARE_TOL = .08
CIRCLE_DEV = .1
LABEL_REACH_RATIO = .85
MIN_SEGMENTS = 10
MIN_BEZIERS = 4
DIAMETER_TOL = .06
# The axis line through a mark centre: segments of one direction, outside the mark, summing to LINE_MIN_LEN_RATIO diameters.
LINE_TOL = .15
LINE_MIN_LEN_RATIO = 4.0
LINE_MIN_SEG = 1.0
LINE_DIRECTION_TOL_DEG = 1.5
LINE_OPS = frozenset({'l', 'c'})
# A segment counts for a mark only when its nearest point lies within this many diameters of the mark centre (a collinear
# segment of another place of the sheet is not the axis line of this mark).
LINE_REACH_RATIO = 10.0

# Rows and columns: marks of one axis row share a coordinate within ROW_TOL points; a row needs MIN_ROW distinct labels.
ROW_TOL = 1.0
ALIGN_TOL_RATIO = .35
MIN_ROW = 3
AXIS_POS_TOL = 1.0
# Dimension labels (as scale_validation.dimension_candidates: 3-6 digits, 500...200000 mm).
LABEL_MIN_MM = 500
LABEL_MAX_MM = 200000
LEVEL_TOL = 3.0
CENTER_SHARE = .2
TEXT_ANGLE_TOL = 3.0
MIN_LEVEL_CONTROLS = 3
# Acceptance.
MIN_CONTROLS = 3
DIRECTION_AGREEMENT = .002
CONTROL_TOLERANCE_MM = 8.0
CONTROL_TOLERANCE_SHARE = .0015
GABARIT_TOLERANCE = .005
PRINTED_VETO_TOLERANCE = .005
# Chains and the grid disagree by more than this: the sheet stays on review.
CHAIN_CONFLICT = .01
# The grid must lie under the view: the rectangle of the extreme axes and the view crop overlap by this share of the
# smaller one, are of comparable size, and the crop centre lies in the axes rectangle.
VIEW_MIN_COVERAGE = .5
MIN_AREA_RATIO = .25
PANEL_MARGIN_PT = 150.0

_DIGITS = re.compile(r'\d{1,3}')
_LETTERS = re.compile(r'[A-ZА-ЯЁ]{1,2}')
_NUMBER = re.compile(r'\d{3,6}')
# A mark with the number of its building or section in front: "5.1", "12.Ж".
_PREFIXED = re.compile(r'([1-9]\d?)\.(\d{1,2}|[A-ZА-ЯЁ]{1,2})')
_CYRILLIC = re.compile(r'[А-ЯЁ]')
_LOOKALIKES = str.maketrans('ABCEHKMOPTXY','АВСЕНКМОРТХУ')


@dataclass(frozen=True)
class Bubble:
    label: str
    cx: float
    cy: float
    d: float
    vertical_line: bool = False
    horizontal_line: bool = False


@dataclass(frozen=True)
class NumericLabel:
    value: int
    cx: float
    cy: float
    angle: float
    span: int = 0


def label_rank(label):
    """('n', number) / ('l', letters as alphabet positions) of an axis mark; None when it is not an axis mark. The number
    of a building in front ("5.Ж") is a part of the kind: marks of different buildings are not one sequence."""
    prefixed=_PREFIXED.fullmatch(label)
    if prefixed:
        kind,value=label_rank(prefixed[2]);return prefixed[1]+'.'+kind,value
    if _DIGITS.fullmatch(label):return ('n',int(label))
    if _LETTERS.fullmatch(label):return ('l',tuple('АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯABCDEFGHIJKLMNOPQRSTUVWXYZ'.index(c)for c in label))
    return None


def _monotone(ranks):
    """Strictly ascending or strictly descending ranks of one kind."""
    if len(ranks)<2:return True
    if len({q[0]for q in ranks})!=1:return False
    values=[q[1]for q in ranks]
    return all(a<b for a,b in zip(values,values[1:]))or all(a>b for a,b in zip(values,values[1:]))


def _sequence(labels):
    """The marks of one row are an axis sequence. A row has one alphabet: in a row with a Cyrillic letter the Latin letters
    that look Cyrillic (a Latin "C" typed for "С") are also tried as Cyrillic; a wholly Latin row is read as printed."""
    if _monotone([label_rank(q)for q in labels]):return True
    return any(_CYRILLIC.search(q)for q in labels)and _monotone([label_rank(q.translate(_LOOKALIKES))for q in labels])


def normalize_mark(text):
    """The mark text of one circle: the doubled single span ("1111") is read as its half ("11")."""
    if label_rank(text)is not None:return text
    half=len(text)//2
    if len(text)%2==0 and text[:half]==text[half:]and label_rank(text[:half])is not None:return text[:half]
    return None


def _circle(drawing):
    """Centre and diameter when the path is a closed near-circle of a mark size (cad_walls axes._circle_center)."""
    rect=drawing['rect'];w,h=rect.width,rect.height;d=(w+h)/2
    if not BUBBLE_MIN_D<=d<=BUBBLE_MAX_D or abs(w-h)>SQUARE_TOL*max(w,h):return None
    items=drawing['items']
    if not items or any(q[0]not in LINE_OPS for q in items):return None
    lines=sum(1 for q in items if q[0]=='l');curves=len(items)-lines
    if lines<MIN_SEGMENTS and curves<MIN_BEZIERS:return None
    points=[]
    for q in items:points+=[q[1],q[-1]]
    closed=bool(drawing.get('closePath'))or math.dist((points[0].x,points[0].y),(points[-1].x,points[-1].y))<=.05*d
    if not closed:return None
    cx,cy=(rect.x0+rect.x1)/2,(rect.y0+rect.y1)/2;radius=d/2
    if any(abs(math.dist((q.x,q.y),(cx,cy))-radius)>CIRCLE_DEV*radius for q in points):return None
    return cx,cy,d


def _line_segments(drawings):
    rows=[]
    for drawing in drawings:
        for q in drawing['items']:
            if q[0]!='l':continue
            a,b=q[1],q[2]
            if math.dist((a.x,a.y),(b.x,b.y))>=LINE_MIN_SEG:rows.append((a.x,a.y,b.x,b.y))
    return np.array(rows,dtype=float).reshape(-1,4)


def _line_lengths(segments,cx,cy,d):
    """Summed length of (vertical, horizontal) segments on the line through the circle centre, outside the circle.

    A segment counts when it lies on the line (the line through it passes the centre within LINE_TOL) and its nearest
    point is within LINE_REACH_RATIO diameters of the centre: the segment is measured as a segment, not as an infinite line."""
    if not len(segments):return 0.,0.
    x0,y0,x1,y1=segments.T;dx,dy=x1-x0,y1-y0;length=np.hypot(dx,dy)
    safe=np.where(length>0,length,1.)
    distance=np.abs((cx-x0)*dy-(cy-y0)*dx)/safe
    # the nearest point of the segment to the centre: the projection of the centre clamped to the segment
    t=np.clip(((cx-x0)*dx+(cy-y0)*dy)/safe**2,0.,1.)
    reach=np.hypot(x0+t*dx-cx,y0+t*dy-cy)
    outside=np.maximum(np.hypot(x0-cx,y0-cy),np.hypot(x1-cx,y1-cy))>d/2
    near=(length>0)&(distance<=LINE_TOL)&(reach<=LINE_REACH_RATIO*d)&outside
    slope=math.sin(math.radians(LINE_DIRECTION_TOL_DEG))
    vertical=near&(np.abs(dx)<=slope*length);horizontal=near&(np.abs(dy)<=slope*length)
    return float(length[vertical].sum()),float(length[horizontal].sum())


def _near_words(words,cx,cy,reach):
    """Words whose centre is within reach of the centre; identical copies (same text, same place) count once."""
    found=[]
    for word in words:
        x0,y0,x1,y1=word[:4]
        if math.dist(((x0+x1)/2,(y0+y1)/2),(cx,cy))>reach:continue
        text=str(word[4])
        if any(text==q[2]and abs((x0+x1)/2-q[3])<=1 and abs((y0+y1)/2-q[4])<=1 for q in found):continue
        found.append((round(y0),x0,text,(x0+x1)/2,(y0+y1)/2))
    return found


def find_bubbles(page,drawings):
    """Mark circles of the page with their text, centres in displayed page coordinates."""
    circles=[]
    for drawing in drawings:
        circle=_circle(drawing)
        if circle is not None:circles.append(circle)
    if not circles:return []
    words=page.get_text('words')
    marks=[]
    for cx,cy,d in circles:
        near=_near_words(words,cx,cy,LABEL_REACH_RATIO*d/2)
        if not near:continue
        label=normalize_mark(''.join(q[2]for q in sorted(near)))
        if label is not None:marks.append((cx,cy,d,label))
    if not marks:return []
    segments=_line_segments(drawings)
    swap=page.rotation in(90,270);out=[]
    for cx,cy,d,label in marks:
        vertical,horizontal=_line_lengths(segments,cx,cy,d)
        if swap:vertical,horizontal=horizontal,vertical
        point=fitz.Point(cx,cy)*page.rotation_matrix
        out.append(Bubble(label,point.x,point.y,d,vertical>=LINE_MIN_LEN_RATIO*d,horizontal>=LINE_MIN_LEN_RATIO*d))
    return out


def numeric_labels(page):
    """Dimension numbers of the page (displayed coordinates); a duplicated text is one label."""
    rows=[];matrix=page.rotation_matrix;seen=[]
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines',[]):
            direction=fitz.Point(*line['dir'])*matrix-fitz.Point(0,0)*matrix
            angle=math.degrees(math.atan2(-direction.y,direction.x))
            for number,span in enumerate(line['spans']):
                text=re.sub(r'[\s  ]','',span['text'])
                if not _NUMBER.fullmatch(text)or not LABEL_MIN_MM<=int(text)<=LABEL_MAX_MM:continue
                rect=fitz.Rect(span['bbox'])*matrix;cx,cy=(rect.x0+rect.x1)/2,(rect.y0+rect.y1)/2
                if any(q.value==int(text)and abs(q.cx-cx)<=1 and abs(q.cy-cy)<=1 for q in seen):continue
                row=NumericLabel(int(text),cx,cy,angle,len(rows));seen.append(row);rows.append(row)
    return rows


def _chains(values,tol):
    order=sorted(range(len(values)),key=lambda i:values[i]);groups=[]
    for i in order:
        if groups and values[i]-values[groups[-1][-1]]<=tol:groups[-1].append(i)
        else:groups.append([i])
    return groups


def _by_diameter(bubbles):
    out=[]
    for b in sorted(bubbles,key=lambda q:q.d):
        if out and b.d-out[-1][0].d<=DIAMETER_TOL*out[-1][0].d:out[-1].append(b)
        else:out.append([b])
    return out


def _axes_of(group,vertical):
    """Axes of one direction from rows (vertical axes: marks share y) or columns (horizontal axes: marks share x).

    Returns (axes, row coordinates across the axes, problems). An axis is a label; its position is the coordinate along
    the row, the median over its marks. A label that stands at two places of one row, a row whose labels are not a
    sequence, and axes whose positions are not a sequence are problems, not axes."""
    perp=(lambda b:b.cy)if vertical else(lambda b:b.cx)
    along=(lambda b:b.cx)if vertical else(lambda b:b.cy)
    has_line=(lambda b:b.vertical_line)if vertical else(lambda b:b.horizontal_line)
    problems=[];positions=collections.defaultdict(list);row_coordinates=[];lined=collections.defaultdict(bool);row_labels=[]
    mean_d=sum(b.d for b in group)/len(group)
    for chain in _chains([perp(b)for b in group],ROW_TOL):
        members=[group[i]for i in chain]
        if len({b.label for b in members})<MIN_ROW:continue
        by_label=collections.defaultdict(list)
        for b in members:by_label[b.label].append(b)
        row={};
        for label,marks in by_label.items():
            spread=max(along(b)for b in marks)-min(along(b)for b in marks)
            if spread>AXIS_POS_TOL:problems.append(f'label {label} stands at two places of one row');continue
            row[label]=statistics.median(along(b)for b in marks)
            if any(has_line(b)for b in marks):lined[label]=True
        ordered=sorted(row,key=lambda label:row[label])
        if len(ordered)<MIN_ROW:continue
        if not _sequence(ordered):problems.append('row labels are not an axis sequence');continue
        line=statistics.median(perp(b)for b in members);row_coordinates.append(line);row_labels.append(set(row))
        # A mark shifted off the row line (an end mark of a column, 341: 4.7 pt at 22.7 pt) joins the row when the
        # sequence stays an axis sequence with it.
        inside={id(b)for b in members}
        near=sorted((b for b in group if id(b)not in inside and b.label not in row and abs(perp(b)-line)<=ALIGN_TOL_RATIO*mean_d),
            key=lambda b:abs(perp(b)-line))
        for b in near:
            trial={**row,b.label:along(b)}
            if b.label in row or not _sequence(sorted(trial,key=lambda label:trial[label])):continue
            row=trial
            if has_line(b):lined[b.label]=True
        for label,pos in row.items():positions[label].append(pos)
    if _disjoint_rows(row_labels):
        problems.append('rows of marks share no axis label (another plan of the sheet)')
        return [],sorted(row_coordinates),problems
    axes=[]
    for label,values in positions.items():
        if max(values)-min(values)>AXIS_POS_TOL:problems.append(f'axis {label} differs between rows');continue
        if not lined[label]:problems.append(f'axis {label} has no long axis line through its mark');continue
        axes.append({'label':label,'pos_pt':statistics.median(values),'line':lined[label]})
    axes.sort(key=lambda q:q['pos_pt'])
    if axes and not _sequence([q['label']for q in axes]):
        problems.append('axes are not an axis sequence');axes=[]
    return axes,sorted(row_coordinates),problems


def _disjoint_rows(row_labels):
    """True when the rows of marks of one direction fall into groups with no label in common between the groups: the rows
    of one grid (the top and the bottom row of one plan) carry the same axes, rows with other labels belong to another plan."""
    if len(row_labels)<2:return False
    reached={0};todo=[0]
    while todo:
        i=todo.pop()
        for j,labels in enumerate(row_labels):
            if j not in reached and row_labels[i]&labels:reached.add(j);todo.append(j)
    return len(reached)<len(row_labels)


def _strips(rows,other,half):
    """Perpendicular intervals between each row of marks and the extreme axis of the other direction."""
    if not other:return []
    low,high=min(other),max(other);out=[]
    for y in rows:
        if y>high:out.append((high,y-half))
        elif y<low:out.append((y+half,low))
    return out


def _direction(axes,rows,other,labels,bubbles,half,vertical):
    """Controls, gabarit labels and diagnostics of one direction."""
    positions=[q['pos_pt']for q in axes];strips=_strips(rows,other,half)
    want=0. if vertical else 90.
    def straight(angle):
        a=angle%180;return min(abs(a-want),abs(a-want-180),abs(a-want+180))<=TEXT_ANGLE_TOL
    controls=[];free=[]
    for lo,hi in strips:
        chosen=[]
        for q in labels:
            along,perp=(q.cx,q.cy)if vertical else(q.cy,q.cx)
            if not straight(q.angle)or not lo<perp<hi or not positions[0]-half<=along<=positions[-1]+half:continue
            if any(math.dist((q.cx,q.cy),(b.cx,b.cy))<=b.d/2+2 for b in bubbles):continue
            chosen.append((q,perp,along))
        levels=[];
        for chain in _chains([c[1]for c in chosen],LEVEL_TOL):levels.append([chosen[i]for i in chain])
        for level in levels:
            matched=[]
            for q,perp,along in level:
                for i in range(len(positions)-1):
                    a,b=positions[i],positions[i+1];length=b-a
                    if length<=0:continue
                    if abs(along-(a+b)/2)<=CENTER_SHARE*length:
                        matched.append((q,perp,i,length));break
            if len({m[2]for m in matched})>=MIN_LEVEL_CONTROLS:
                ids={id(m[0])for m in matched}
                for q,perp,i,length in matched:
                    controls.append({'direction':'X'if vertical else'Y','interval':[axes[i]['label'],axes[i+1]['label']],
                        'interval_index':i,'value_mm':q.value,'length_pt':length,'mm_per_pt':q.value/length,
                        'level_pt':perp,'span_index':q.span})
                free+=[c for c in level if id(c[0])not in ids]
            else:free+=level
    return controls,[c[0]for c in free]


def _tolerance(value):
    return max(CONTROL_TOLERANCE_MM,CONTROL_TOLERANCE_SHARE*value)


def _gabarit(axes,controls,rest,scale,vertical):
    """Whole-grid dimension label of one direction.

    Found when a label larger than every span equals the extent of the extreme axes (at the scale of the controls) or
    the sum of the spans, within GABARIT_TOLERANCE. A found label is one more control, between the extreme axes, and is
    not counted towards MIN_CONTROLS. A large label that matches neither is ignored: it may be a sub-total, or the grid
    may lack an end mark. The sum is implied by the controls when they cover all intervals; it is checked anyway."""
    positions=[q['pos_pt']for q in axes];extent=positions[-1]-positions[0]
    if extent<=0:return{'axes':[axes[0]['label'],axes[-1]['label']],'extent_pt':extent,'extent_mm':None,'spans_sum_mm':None,
        'label_mm':None,'found':False,'converges':False,'reason':'the extreme axes stand at one place','control':None}
    per_interval=collections.defaultdict(list)
    for c in controls:per_interval[c['interval_index']].append(c['value_mm'])
    covered=len(per_interval)==len(axes)-1
    span_sum=sum(statistics.median(v)for v in per_interval.values())if covered else None
    result={'axes':[axes[0]['label'],axes[-1]['label']],'extent_pt':extent,'extent_mm':extent*scale,
        'spans_sum_mm':span_sum,'label_mm':None,'found':False,'converges':True,'reason':None,'control':None}
    if not controls:return result
    biggest=max(c['value_mm']for c in controls)
    candidates=[q for q in rest if q.value>biggest]
    by_extent=[q for q in candidates if abs(q.value-extent*scale)<=max(CONTROL_TOLERANCE_MM,GABARIT_TOLERANCE*q.value)]
    by_sum=[q for q in candidates if span_sum is not None and abs(q.value-span_sum)<=max(CONTROL_TOLERANCE_MM,GABARIT_TOLERANCE*q.value)]
    if by_extent or by_sum:
        label=(by_extent or by_sum)[0]
        result.update(found=True,label_mm=label.value,control={'direction':'X'if vertical else'Y','kind':'gabarit',
            'interval':[axes[0]['label'],axes[-1]['label']],'value_mm':label.value,'length_pt':extent,'mm_per_pt':label.value/extent,
            'span_index':label.span})
    if by_sum and not by_extent:
        result.update(converges=False,reason='the whole-grid label equals the sum of the spans but not the extent of the axes')
    elif by_extent and span_sum is not None and abs(by_extent[0].value-span_sum)>max(CONTROL_TOLERANCE_MM,GABARIT_TOLERANCE*span_sum):
        result.update(converges=False,reason='the whole-grid label differs from the sum of the spans')
    return result


def _axes_block(axes):
    return [{'label':q['label'],'pos_pt':round(q['pos_pt'],3),'line':q['line']}for q in axes]


def evaluate_group(group,labels):
    """Run one diameter group of marks through the whole acceptance rule. Diagnostic dict; `accepted` tells."""
    d=sum(b.d for b in group)/len(group);half=d/2
    vertical,v_rows,v_problems=_axes_of(group,True)
    horizontal,h_rows,h_problems=_axes_of(group,False)
    result={'diameter_pt':round(d,2),'marks':len(group),'axes':{'X':_axes_block(vertical),'Y':_axes_block(horizontal)},
        'problems':sorted({*v_problems,*h_problems}),'accepted':False,'reason':None,'controls':[],'medians':{'X':None,'Y':None},
        'control_intervals':{'X':0,'Y':0},'gabarit_check':{'X':None,'Y':None},'mm_per_pdf_point':None}
    if len(vertical)<MIN_CONTROLS+1 or len(horizontal)<MIN_CONTROLS+1:
        side='vertical axes (X)'if len(vertical)<MIN_CONTROLS+1 else'horizontal axes (Y)'
        result['reason']=f'not enough {side}: need a sequence of {MIN_CONTROLS+1} marks in a row'
        return result
    for tag,axes in(('X',vertical),('Y',horizontal)):
        # two axes of one direction at one place give a zero interval: a mark text read twice, or a broken row
        for a,b in zip(axes,axes[1:]):
            if b['pos_pt']-a['pos_pt']<=AXIS_POS_TOL:
                result['reason']=f"{tag}: axes {a['label']} and {b['label']} stand at one place (within {AXIS_POS_TOL:g} pt)";return result
    x_controls,x_rest=_direction(vertical,v_rows,[q['pos_pt']for q in horizontal],labels,group,half,True)
    y_controls,y_rest=_direction(horizontal,h_rows,[q['pos_pt']for q in vertical],labels,group,half,False)
    controls=x_controls+y_controls
    counts={'X':len({c['interval_index']for c in x_controls}),'Y':len({c['interval_index']for c in y_controls})}
    result.update(controls=controls,control_intervals=counts)
    for tag,rows in(('X',x_controls),('Y',y_controls)):
        if rows:result['medians'][tag]=statistics.median(c['mm_per_pt']for c in rows)
    short=[tag for tag in('X','Y')if counts[tag]<MIN_CONTROLS]
    if short:
        result['reason']=f'fewer than {MIN_CONTROLS} controls in direction '+'/'.join(short);return result
    scale=statistics.median(c['mm_per_pt']for c in controls)
    result['mm_per_pdf_point']=scale
    if abs(result['medians']['X']/result['medians']['Y']-1)>DIRECTION_AGREEMENT:
        result['reason']='scale of X and Y differ by more than 0.2 %';return result
    for c in controls:
        c['residual_mm']=c['length_pt']*scale-c['value_mm'];c['within_tolerance']=abs(c['residual_mm'])<=_tolerance(c['value_mm'])
    if not all(c['within_tolerance']for c in controls):
        result['reason']='a control is outside the tolerance of the common scale';return result
    for tag,axes,rows,rest in(('X',vertical,x_controls,x_rest),('Y',horizontal,y_controls,y_rest)):
        check=_gabarit(axes,rows,rest,scale,tag=='X');result['gabarit_check'][tag]=check
        if not check['converges']:result['reason']=f'{tag}: '+check['reason'];return result
        if check['control']:
            c=check['control'];c['residual_mm']=c['length_pt']*scale-c['value_mm'];c['within_tolerance']=abs(c['residual_mm'])<=_tolerance(c['value_mm'])
            controls.append(c)
            if not c['within_tolerance']:result['reason']=f'{tag}: the whole-grid label is outside the tolerance of the common scale';return result
    result['accepted']=True
    return result


def _printed_veto(scale,printed):
    denominator=scale*72/25.4;known=[q for q in printed if q and q>0]
    block={'printed_scales':list(known),'denominator':denominator,'matches':None,'vetoed':False}
    if known:
        block['matches']=any(abs(denominator/q-1)<=PRINTED_VETO_TOLERANCE for q in known)
        block['vetoed']=not block['matches']
    return block


def _grid_box(result):
    xs=[q['pos_pt']for q in result['axes']['X']];ys=[q['pos_pt']for q in result['axes']['Y']]
    return [min(xs),min(ys),max(xs),max(ys)]


def _grid_under_view(box,crop):
    """(overlap share, the two rectangles are of comparable size, the crop centre lies in the axes rectangle).

    The overlap share is of the smaller rectangle: the view crop is wider than the grid on a full plan (it takes the
    dimension margin) and narrower on a plan with a small footprint. A detail view standing in an empty corner of the
    axes rectangle is told apart by size (MIN_AREA_RATIO)."""
    x0,y0=max(box[0],crop[0]),max(box[1],crop[1]);x1,y1=min(box[2],crop[2]),min(box[3],crop[3])
    grid_area=(box[2]-box[0])*(box[3]-box[1]);crop_area=(crop[2]-crop[0])*(crop[3]-crop[1])
    if grid_area<=0 or crop_area<=0:return 0.,False,False
    share=max(0,x1-x0)*max(0,y1-y0)/min(grid_area,crop_area)
    centre=((crop[0]+crop[2])/2,(crop[1]+crop[3])/2)
    return share,min(grid_area,crop_area)/max(grid_area,crop_area)>=MIN_AREA_RATIO,box[0]<=centre[0]<=box[2]and box[1]<=centre[1]<=box[3]


def decide(groups,printed_scales=(),crop=None,panel=False):
    """The axis_grid block of Масштаб.json from evaluated groups (see evaluate_group)."""
    block={'rules_revision':AXIS_RULES_REVISION,'source':'axis_grid','accepted':False,'reason':None,'mm_per_pdf_point':None,
        'scale_denominator':None,'axes':None,'controls':[],'control_intervals':None,'medians':None,'gabarit_check':None,
        'printed_veto':None,'diameter_pt':None,'groups_tried':[],'view_coverage':None}
    for g in groups:
        block['groups_tried'].append({k:g[k]for k in('diameter_pt','marks','accepted','reason','control_intervals','mm_per_pdf_point')}
            |{'axes_x':len(g['axes']['X']),'axes_y':len(g['axes']['Y']),'problems':g['problems']})
    if not groups:block['reason']='no axis marks (circles with a number or a letter) found';return block
    passed=[g for g in groups if g['accepted']]
    if not passed:
        best=max(groups,key=lambda g:(sum(g['control_intervals'].values()),len(g['axes']['X'])+len(g['axes']['Y'])))
        block.update(reason=best['reason'],axes=best['axes'],controls=best['controls'],control_intervals=best['control_intervals'],
            medians=best['medians'],gabarit_check=best['gabarit_check'],diameter_pt=best['diameter_pt'])
        return block
    if len(passed)>1:
        scales=sorted(g['mm_per_pdf_point']for g in passed)
        if scales[-1]/scales[0]-1>DIRECTION_AGREEMENT:
            block['reason']='several groups of marks give different scales';return block
    chosen=max(passed,key=lambda g:sum(g['control_intervals'].values()))
    scale=chosen['mm_per_pdf_point']
    block.update(axes=chosen['axes'],controls=chosen['controls'],control_intervals=chosen['control_intervals'],
        medians=chosen['medians'],gabarit_check=chosen['gabarit_check'],diameter_pt=chosen['diameter_pt'],
        mm_per_pdf_point=scale,scale_denominator=scale*72/25.4)
    if crop is not None:
        coverage,comparable,centred=_grid_under_view(_grid_box(chosen),crop);block['view_coverage']=coverage
        if coverage<VIEW_MIN_COVERAGE or not comparable or not centred:
            block.update(reason='axes grid does not lie under the view (another plan of the sheet)',mm_per_pdf_point=None,scale_denominator=None)
            return block
    veto=_printed_veto(scale,printed_scales);block['printed_veto']=veto
    if veto['vetoed']:
        block.update(reason='printed_scale_mismatch',mm_per_pdf_point=None,scale_denominator=None);return block
    block['accepted']=True
    return block


def read_axis_grid(page,drawings,crop=None,printed_scales=(),panel=False):
    """The axis_grid block for a page. `crop` is the view region (displayed pt): the grid must lie under it; with
    `panel` (an explicit panel of a multi-plan sheet) only marks within PANEL_MARGIN_PT of it are read."""
    bubbles=find_bubbles(page,drawings)
    if panel and crop is not None:
        c=crop;m=PANEL_MARGIN_PT
        bubbles=[b for b in bubbles if c[0]-m<=b.cx<=c[2]+m and c[1]-m<=b.cy<=c[3]+m]
    if not bubbles:return decide([],printed_scales,crop)
    labels=numeric_labels(page)
    groups=[evaluate_group(g,labels)for g in _by_diameter(bubbles)]
    return decide(groups,printed_scales,crop)


def _chain_evidence(chain_report):
    """(fitted scale, the fit has its own controls, number of anchored conflicts) of the dimension chains' report."""
    report=chain_report or{}
    fitted=report.get('mm_per_pdf_point_fitted')
    usable=isinstance(fitted,(int,float))and not isinstance(fitted,bool)and math.isfinite(fitted)and fitted>0
    own_fit=usable and (report.get('fit_controls')or 0)>=MIN_CONTROLS
    return (fitted if usable else None),bool(own_fit),len(report.get('anchored_conflicts')or[])


def combine(chain_scale,chain_basis,chain_status,grid,chain_report=None):
    """Cascade of the scale sources: (scale, basis, status, note).

    The dimension chains stay first. When they passed and the grid agrees (<= CHAIN_CONFLICT), the chains' scale stands;
    when they disagree the sheet is needs_review (conflict of sources). When the chains did not pass and the grid is
    accepted, the grid's scale is the sheet's scale, unless the chains' report speaks against it: a fit of its own
    (`fit_controls` >= MIN_CONTROLS) that disagrees with the grid by more than CHAIN_CONFLICT, or anchored conflicts
    (a label bound to a chain that does not agree with it). Then the sheet is needs_review and the grid is not taken.
    A printed scale is never a source. `chain_report` is the Масштаб.json report of the chains."""
    chains_passed=bool(chain_scale)and chain_basis=='dimension_chains'and chain_status=='dimension_checks_passed'
    accepted=bool(grid)and grid.get('accepted')and grid.get('mm_per_pdf_point')
    if chains_passed and accepted:
        deviation=abs(grid['mm_per_pdf_point']/chain_scale-1)
        if deviation>CHAIN_CONFLICT:
            return chain_scale,chain_basis,'needs_review',{'conflict':True,'deviation':deviation,'chain_mm_per_pt':chain_scale,
                'reason':f'dimension chains and axis grid disagree by {deviation*100:.1f} %'}
        return chain_scale,chain_basis,chain_status,{'conflict':False,'deviation':deviation,'reason':None}
    if accepted:
        fitted,own_fit,conflicts=_chain_evidence(chain_report)
        deviation=abs(grid['mm_per_pdf_point']/fitted-1)if own_fit else None
        reasons=[]
        if deviation is not None and deviation>CHAIN_CONFLICT:
            reasons.append(f'the fit of the dimension chains and the axis grid disagree by {deviation*100:.1f} %')
        if conflicts:reasons.append(f'the dimension chains have {conflicts} anchored conflict(s) with their labels')
        if reasons:
            return chain_scale,chain_basis,'needs_review',{'conflict':True,'deviation':deviation,'chain_mm_per_pt':fitted if own_fit else chain_scale,
                'reason':'sources disagree, the chains did not pass: '+'; '.join(reasons)}
        return grid['mm_per_pdf_point'],'axis_grid','dimension_checks_passed',{'conflict':False,'deviation':None,'reason':None}
    return chain_scale,chain_basis,chain_status,{'conflict':False,'deviation':None,'reason':None}


_CHAIN_KEYS=('status','mm_per_pdf_point_fitted','fit_controls','heldout_controls','fit_chains','heldout_chains','independent_axes',
    'geometry_checks_passed')


def apply_to_report(report,grid,chain_choice,merge=True):
    """Merge the cascade into the scale report (Масштаб.json) and return (scale, basis, status).

    `chain_choice` is choose_scale(...) of the dimension chains. The report keeps every chain field. When the grid
    becomes the source, the chain result is kept under `dimension_chain_result`, and status, fitted scale and control
    counts are the grid's (the require_dimension_verified_scale gate reads report['status']).
    The chain-only flags `independent_axes` and `geometry_checks_passed` are not claimed for the grid (None, and
    `checks_basis='axis_grid'` says what the status rests on). When the grid is accepted but the chains' own fit or their
    anchored conflicts speak against it, the report is needs_review with `scale_source_conflict` and the grid is not taken.
    `merge=False` (operator calibration, a fixed source view, a baseline view): the grid is only recorded in the
    report; the choice, the status and the chain fields stay as they were."""
    scale,basis,status=chain_choice
    report['axis_grid']=grid
    if not merge:return chain_choice
    new_scale,new_basis,new_status,note=combine(scale,basis,status,grid,report)
    if new_basis=='axis_grid':
        report['dimension_chain_result']={k:report.get(k)for k in _CHAIN_KEYS}
        counts=grid['control_intervals']
        report.update(status='dimension_checks_passed',mm_per_pdf_point_fitted=new_scale,fit_controls=counts['X']+counts['Y'],
            heldout_controls=0,fit_chains=0,heldout_chains=0,independent_axes=None,geometry_checks_passed=None,checks_basis='axis_grid',
            scale_source_cascade={'source':'axis_grid','chains_passed':False,'reason':'dimension chains did not pass; the axis grid did'})
    elif note['conflict']:
        report['dimension_chain_result']={k:report.get(k)for k in _CHAIN_KEYS}
        report.update(status='needs_review',scale_source_conflict={'chain_mm_per_pt':note['chain_mm_per_pt'],'axis_grid_mm_per_pt':grid['mm_per_pdf_point'],
            'deviation':note['deviation'],'reason':note['reason']})
    elif grid.get('accepted')and new_basis=='dimension_chains':
        report['scale_source_cascade']={'source':'dimension_chains','axis_grid_agrees':True,'deviation':note['deviation']}
    return new_scale,new_basis,new_status
