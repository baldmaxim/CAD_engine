"""Source-bound reference inputs and structural fill extents for plan regions."""
from __future__ import annotations
import copy
import math
import pipeline as p


def reference_regions(page_number,source_sha,entries):
    return sorted([copy.deepcopy(q)for q in entries if q['pdf_page']==page_number
                   and q['source_sha256']==source_sha and q.get('input_fixed_to_baseline')],key=lambda q:q['view'])


def structural_fill_region(page,drawings):
    from material_profiles import select_profile
    # Scale is unknown while the region is located: the shaft size rule is skipped, labels and sheet-wide rules decide.
    profile,_=select_profile(drawings,page.get_text('words'),page,page.rect,None)
    structural_grays=[*profile['monolith_fill_gray'],*profile['shaft_fill_gray']]
    spans=p.native_spans(page,page.rect)
    legends=[q for q in spans if 'условные обозначения'in q['text'].lower()]
    solids=[];excluded=[]
    for sid,drawing in enumerate(drawings):
        if drawing['type']not in('f','fs')or not any(p.isgray(drawing.get('fill'),value)for value in structural_grays):continue
        rect=p.displayed_rect(page,drawing['rect'])
        if rect.width<=0 or rect.height<=0:continue
        # The symbol column sits left of its text heading. This is an
        # annotation exclusion only, never a rule assigning wall material.
        if any(rect.y0>=q['bbox'][1]-5 and rect.x0>=q['bbox'][0]-100 for q in legends):
            excluded.append(sid);continue
        solids.append(rect)
    if len(solids)<8:return None
    core=p.fitz.Rect(min(r.x0 for r in solids),min(r.y0 for r in solids),max(r.x1 for r in solids),max(r.y1 for r in solids))
    crop=(core+(-96,-96,96,96))&page.rect
    return {'crop':list(crop),'core':list(core),'scale_crop':list(page.rect),
            'method':'source_structural_fill_extent_excluding_text_located_legend','approved':False,
            'source_structural_fills':len(solids),'legend_symbol_source_paths_excluded':excluded}


GRID_EDGE_MM=1000           # columns on the outer axes stand partly outside the grid
GRID_SCALE_TOLERANCE=.005   # as the veto of the printed scale (axis_scale.PRINTED_VETO_TOLERANCE)
TOUCH_PT=.6                 # faces of one structure, and its hatch to them: half of the wall pen and the clipping gap
MIN_CONCRETE_STROKES=3      # of two lines at least: the pieces of one dash-dot diagonal are not a hatch


def grid_for_extension(region,grid,page,drawings,scale,printed_scales=()):
    """The axis grid to grow the region by: the accepted grid of the view, or that of the whole sheet, or None.

    The grid of a view must be of its size (axis_scale.decide), and a small core with free-standing columns around it is
    refused for that very reason. Read without the view, the grid has to pass on its own and to give the scale of the view."""
    if region.get('method')!='structural_stroke_components'or not scale:return None
    if(grid or{}).get('accepted'):return grid
    from axis_scale import read_axis_grid
    grid=read_axis_grid(page,drawings,None,printed_scales)
    return grid if grid['accepted']and abs(grid['mm_per_pdf_point']/scale-1)<=GRID_SCALE_TOLERANCE else None


def concrete_groups(page,drawings,box,signatures):
    """Rectangles of the groups of touching thick black lines inside the box that hold concrete hatch.

    The hatch has the pen and the direction of the signatures of the profile and is black, as the walls have it (plan_layers),
    or of the ink of the signature. At least MIN_CONCRETE_STROKES of its strokes must lie on lines that run from side to side of the
    group: a frame drawn around a column, a table or a node without the hatch is not a structure. The block of the legend is left
    out as in structural_fill_region."""
    from shapely import get_coordinates,linestrings,points
    from shapely.strtree import STRtree
    from plan_layers import HATCH_SIGNATURE_SAME_LINE_PT,HatchSignatureIndex
    legends=[q['bbox']for q in p.native_spans(page,page.rect)if'условные обозначения'in q['text'].lower()]
    ink=HatchSignatureIndex([*signatures,*({**row,'color':(0.0,0.0,0.0)}for row in signatures)]);faces=[];ends=[];offsets=[]
    for drawing in drawings:
        color=drawing.get('color');width=drawing.get('width')or 0
        thick=p.isgray(color,0)and .44<=width<=.90 and drawing.get('dashes')in(None,'[] 0','[ ] 0')
        if color is None or not thick and not any(ink.matches(color,width,row['angle_deg'])for row in signatures):continue
        for path in p.path_parts(page,drawing,1,(0,0)):
            line=[(v.x,-v.y)for v in path.flattening(distance=.05,segments=3)]
            for a,b in zip(line,line[1:]):
                x0,x1=sorted((a[0],b[0]));y0,y1=sorted((a[1],b[1]))
                if a==b or x0<box.x0 or y0<box.y0 or x1>box.x1 or y1>box.y1:continue
                if any(y0>=q[1]-5 and x0>=q[0]-100 for q in legends):continue
                raw=[tuple(p.fitz.Point(*q)*page.derotation_matrix)for q in(a,b)]
                count=len(ink.hits);ink.add(raw,color,width)
                if len(ink.hits)>count and ink.hits[-1]:
                    angle=math.radians(ink.signatures[ink.hits[-1][0]]['angle_deg'])
                    x,y=((q+r)/2 for q,r in zip(*raw));offset=y*math.cos(angle)-x*math.sin(angle)
                    # Both ends of a dot lie on the same face.
                    for end in(a,b)if math.dist(a,b)>2*TOUCH_PT else(a,):ends.append(end);offsets.append((offset,len(ink.hits)))
                elif thick:faces.append((a,b))
    if not faces or not ends:return[]
    lines=linestrings(faces);tree=STRtree(lines);group=list(range(len(faces)))
    def root(i):
        while group[i]!=i:group[i]=group[group[i]];i=group[i]
        return i
    for i,j in tree.query(lines,predicate='dwithin',distance=TOUCH_PT).T:group[root(int(i))]=root(int(j))
    # The ends of the hatch on the lines of each group. A dash-dot line comes to one side with one piece and to the other with another.
    held={}
    for number,i in sorted({(root(int(j)),int(i))for i,j in tree.query(points(ends),predicate='dwithin',distance=TOUCH_PT).T}):
        held.setdefault(number,[]).append(offsets[i])
    concrete=set()
    for number,values in held.items():
        hatch_lines=[]
        for offset,stroke in sorted(values):
            if hatch_lines and offset-hatch_lines[-1][-1][0]<=HATCH_SIGNATURE_SAME_LINE_PT:hatch_lines[-1].append((offset,stroke))
            else:hatch_lines.append([(offset,stroke)])
        across=[{stroke for _,stroke in line}for line in hatch_lines if len(line)>1]
        if len(across)>1 and sum(map(len,across))>=MIN_CONCRETE_STROKES:concrete.add(number)
    bounds={}
    for i,line in enumerate(lines):
        if root(i)in concrete:bounds.setdefault(root(i),[]).append(line)
    result=[]
    for group_lines in bounds.values():
        xy=get_coordinates(group_lines);result.append(p.fitz.Rect(*xy.min(axis=0),*xy.max(axis=0)))
    return result


def extend_to_axis_grid(region,grid,page,drawings,scale,signatures):
    """The region grown to the concrete structures inside the axis grid, or the same region.

    detect_regions keeps the largest cluster of thick strokes, so free-standing columns around a small core (an open ground
    floor) fall out of the view. The axes say how far the plan goes, the hatch of the legend says what is a structure."""
    axes=(grid or{}).get('axes')or{};xs=[q['pos_pt']for q in axes.get('X')or[]];ys=[q['pos_pt']for q in axes.get('Y')or[]]
    if len(xs)<2 or len(ys)<2:return region
    edge=GRID_EDGE_MM/scale;box=p.fitz.Rect(min(xs)-edge,min(ys)-edge,max(xs)+edge,max(ys)+edge)
    core=p.fitz.Rect(region['core'])
    # A grid that does not hold the found plan is the grid of something else.
    if(core&box).get_area()<.5*core.get_area():return region
    grown=p.fitz.Rect(core)
    for rect in concrete_groups(page,drawings,box,signatures):grown|=rect
    if grown==core:return region
    crop=(p.fitz.Rect(region['crop'])|(grown+(-64,-64,64,64)))&page.rect
    return{**region,'core':list(grown),'crop':list(crop),'extended_to_axis_grid':{'core_before':list(core),'grid_box':list(box)}}
