"""Dimension-chain scale checks from PDF ink, without CAD or nominal-size priors.

Select dimension intervals geometrically before inspecting their numeric ratio.
Split at every tick, including ticks inside an extended/shared dimension line.
Whole collinear chains stay together in the fit/held-out split.
"""
from __future__ import annotations
import collections
import json
import math
import re
import statistics
import pipeline as p
import numpy as np
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree


APARTMENT_LABEL = re.compile(r'Кв\.?\s*(\d+)', re.IGNORECASE)


def native_spans(page,crop):
    """Keep the actual text quadrilateral for rotated/mirrored associations."""
    rows=[]
    for block_index,block in enumerate(page.get_text('dict')['blocks']):
        lines=block.get('lines',[])
        apartment_labels=collections.defaultdict(list)
        for line_index,line in enumerate(lines):
            text=' '.join(span['text'].strip() for span in line['spans'])
            match=APARTMENT_LABEL.fullmatch(text)
            if match:
                apartment_labels[match[1]].append((line_index,line,text))
        for line in lines:
            direction=p.fitz.Point(*line['dir'])*page.rotation_matrix-p.fitz.Point(0,0)*page.rotation_matrix
            for span in line['spans']:
                rect=p.displayed_rect(page,span['bbox'])
                if not crop.intersects(rect):continue
                quad=p.fitz.recover_quad(line['dir'],span)
                row={'text':span['text'],'bbox':list(rect),'size':span['size'],
                    'angle':math.degrees(math.atan2(-direction.y,direction.x)),
                    'quad':[list(q*page.rotation_matrix)for q in quad]}
                # Baseline origin and font ascent: the glyph box of a digit label can be rebuilt from them
                # (baseline_band_spans) when the native quad lies on the wrong side of the baseline.
                if span.get('origin')is not None:row['origin']=list(p.fitz.Point(*span['origin'])*page.rotation_matrix)
                if span.get('ascender'):row['ascender']=span['ascender']
                for line_index,tag,text in apartment_labels.get(span['text'].strip(),()):
                    # The source may print both a full tag and an overlaid
                    # numeric span. Keep equal dimensions elsewhere eligible.
                    ux,uy=tag['dir']
                    x,y=span['origin'];tx,ty=tag['spans'][0]['origin']
                    bbox=p.fitz.Rect(tag['bbox'])+(-.01,-.01,.01,.01)
                    if (line['dir']==tag['dir'] and abs((x-tx)*uy-(y-ty)*ux)<=.01
                            and bbox.contains(p.fitz.Rect(span['bbox']))):
                        row['apartment_label_context']={'text':text,'block_index':block_index,'line_index':line_index}
                        break
                rows.append(row)
    return rows


# Neutral-grey dimension graphics (object 341, АР2: strokes 0.435-0.667). A stroke is neutral grey when its channels
# differ by less than GRAY_NEUTRAL_SPREAD; black is included. GRAY_DIMENSION_MAX is the lightest level the fallback pass reads.
GRAY_NEUTRAL_SPREAD=.02
GRAY_DIMENSION_MAX=.7
GRAY_RULES_REVISION='2026.11.27'


def _stroke_colour_accepted(color,gray_max):
    if gray_max is None:return p.isgray(color,0)
    return color is not None and max(color)-min(color)<GRAY_NEUTRAL_SPREAD and max(color)<=gray_max


def pdf_segments(page,drawings,crop,gray_max=None):
    """Line strokes of a page. None: black only (default). A number: neutral grey up to that level, black included."""
    result=[]
    for sid,d in enumerate(drawings):
        if d['type']not in ('s','fs')or not _stroke_colour_accepted(d.get('color'),gray_max):continue
        if not p.overlaps(crop,p.displayed_rect(page,d['rect'])):continue
        for part,item in enumerate(d['items']):
            if item[0]!='l':continue
            a,b=item[1]*page.rotation_matrix,item[2]*page.rotation_matrix
            if abs(a-b)<1e-5:continue
            result.append({'a':list(a),'b':list(b),'width':d.get('width')or 0,
                'source_path':sid,'item':part,'dashes':d.get('dashes')})
    return result



def _source_line_tick_pairs(ticks, segment_indices, segments, axis, font, tolerance):
    """An overlapping total may span intermediate ticks on the same chain."""
    result={}
    for index in segment_indices:
        segment=segments[index]
        lo,hi=sorted(float(np.array(point)@axis)for point in (segment['a'],segment['b']))
        inside=[tick for tick in ticks if lo<=tick['position']<=hi]
        if len(inside)<2:
            continue
        first,last=inside[0],inside[-1]
        leading,trailing=first['position']-lo,hi-last['position']
        if tolerance<min(leading,trailing) and max(leading,trailing)<=font and abs(leading-trailing)<=tolerance:
            key=(first['position'],last['position'])
            result[key]=(first,last,[segment['source_path'],segment['item']])
    return result

# The two halves of a dimension slash must be collinear. PDF coordinates of some sources are quantised (about 0.12 pt)
# while a half is about 3 pt long, so the halves of one slash can be off by a few degrees (object 346: 3 degrees).
# SLASH_COSINE is the default (2.6 degrees); BENT_SLASH_COSINE is the relaxed value of the last-resort attempt
# (8 degrees), used only after every other path failed.
SLASH_COSINE=-.999
BENT_SLASH_COSINE=-.99
# A slash centre must lie on its dimension line within the tolerance below. On a dimension line that is not parallel to
# a page axis the quantised slash centre can miss the line by up to the grid step of the source (0.12 pt on object 346,
# a grid rotated by 7 degrees); the last-resort attempt allows 0.15 pt.
QUANTISED_TICK_OFFSET=.15
# The native glyph box can lie on the wrong side of the baseline or reach below it for digits that have no descender.
# A digit label occupies [baseline - BASELINE_BAND_BELOW_EM, baseline + font ascent] in the reading-up direction.
BASELINE_BAND_BELOW_EM=.05
# A slash is drawn with a pen at least this many times heavier than its dimension line (default). Some sources draw the
# whole dimension with one pen (slash and line both 0.24 pt); EQUAL_PEN_RATIO is the value of the very last attempt, where
# a slash is told by its geometry alone: 30-60 degrees to the line, centre on the line, an extension line through it.
TICK_PEN_RATIO=1.5
EQUAL_PEN_RATIO=.99


def dimension_candidates(segments,spans,*,text_edge_fraction=0,include_source_totals=False,text_above_only=False,
        slash_cosine=SLASH_COSINE,tick_offset=None,tick_pen_ratio=TICK_PEN_RATIO):
    numeric=[];rejected=[];font_sizes=[]
    for index,row in enumerate(spans):
        label=re.sub(r'[\s\u00a0\u202f]','',row['text'])
        if re.fullmatch(r'\d{3,6}',label)and 500<=int(label)<=200000:
            # Retain the source drawing tolerances. This exclusion changes
            # label eligibility, never the tick or line detection thresholds.
            font_sizes.append(row.get('size',6))
            if 'apartment_label_context' in row:
                rejected.append({'span_index':index,'label_mm':int(label),'label_bbox':row['bbox'],
                    'reason':'native_apartment_number','apartment_label_context':row['apartment_label_context']})
                continue
            numeric.append((index,row,int(label)))
    if not numeric:return [],rejected
    font=statistics.median(font_sizes)
    tolerance=max(.005,font*.002)
    widths=[q['width']for q in segments if q['width']>0]
    thin=sorted(widths)[len(widths)//4]if widths else .24
    lines=[LineString([q['a'],q['b']])for q in segments]
    tree=STRtree(lines)
    # Use the centre of a whole slash. Intersecting its edge at an unrelated
    # nearby wall line would shift the measured endpoints by several mm.
    heavy=[i for i,q in enumerate(segments)if q['width']>=thin*tick_pen_ratio and font*.15<=lines[i].length<=font*2.2]
    endpoints=collections.defaultdict(list)
    for i in heavy:
        for end in ('a','b'):
            point=np.array(segments[i][end]);other=np.array(segments[i]['b'if end=='a'else'a'])
            endpoints[tuple(round(float(q)/tolerance)for q in point)].append((i,point,(other-point)/lines[i].length))
    markers=[]
    for rows in endpoints.values():
        pairs=[(a,b)for a in rows for b in rows if a[0]<b[0] and float(a[2]@b[2])<slash_cosine]
        if not pairs:continue
        a,b=pairs[0];markers.append({'point':a[1],'direction':a[2],
            'width':min(segments[a[0]]['width'],segments[b[0]]['width']),
            'source_parts':[[segments[i]['source_path'],segments[i]['item']]for i in (a[0],b[0])]})
    joined={tuple(q)for m in markers for q in m['source_parts']}
    for i in heavy:
        row=segments[i]
        if (row['source_path'],row['item'])in joined:continue
        a,b=np.array(row['a']),np.array(row['b']);u=(b-a)/lines[i].length
        markers.append({'point':(a+b)/2,'direction':u,'width':row['width'],
            'source_parts':[[row['source_path'],row['item']]]})
    marker_tree=STRtree([Point(q['point'])for q in markers])
    tick_tolerance=max(tolerance,tick_offset or 0)
    chains={}
    for sid,segment in enumerate(segments):
        if segment['width']<=0 or segment['width']>thin*1.4 or segment.get('dashes')not in (None,'[] 0','[ ] 0'):continue
        a,b=np.array(segment['a']),np.array(segment['b']);delta=b-a;length=float(np.linalg.norm(delta))
        if length<font*.8:continue
        u=delta/length
        if u[0]<-1e-8 or(abs(u[0])<1e-8 and u[1]<0):u=-u
        n=np.array([-u[1],u[0]])
        angle=math.atan2(u[1],u[0]);offset=float(a@n)
        key=(round(angle,5),round(offset/tolerance))
        if key not in chains:chains[key]={'u':u,'n':n,'offset':offset,'segments':[],'ticks':{}}
        chain=chains[key];chain['segments'].append(sid)
        for ti in marker_tree.query(lines[sid].buffer(tick_tolerance)):
            tick=markers[int(ti)];v=tick['direction']
            if tick['width']<segment['width']*tick_pen_ratio:continue
            # Architectural slashes, not perpendicular extension lines.
            if not .5<=abs(float(v@u))<=.87:continue
            crossing=tick['point']
            if abs(float(crossing@n)-offset)>tick_tolerance:continue
            along=float((crossing-a)@(delta/length))
            if not -tolerance<=along<=length+tolerance:continue
            extensions=[]
            for ei in tree.query(Point(crossing).buffer(tolerance)):
                ei=int(ei);edge=segments[ei];direction=(np.array(edge['b'])-edge['a'])/lines[ei].length
                if edge['width']<=segment['width']*1.4 and abs(float(direction@u))<.015 and lines[ei].length>=font*.35:
                    extensions.append([edge['source_path'],edge['item']])
            if not extensions:continue
            x=float(crossing@u);tk=round(x/tolerance)
            entry=chain['ticks'].setdefault(tk,{'position':x,'source_parts':[],'extension_parts':[]})
            entry['source_parts'].extend(tick['source_parts']);entry['extension_parts'].extend(extensions)
    intervals=[]
    for chain_id,(key,chain)in enumerate(sorted(chains.items()),1):
        ticks=sorted(chain['ticks'].values(),key=lambda q:q['position'])
        u,n=chain['u'],chain['n'];off=chain['offset']
        totals=_source_line_tick_pairs(ticks,chain['segments'],segments,u,font,tolerance)if include_source_totals else {}
        pairs={(a['position'],b['position']):(a,b)for a,b in zip(ticks,ticks[1:])}
        pairs.update({key:(a,b)for key,(a,b,_)in totals.items()})
        for key,(first,last)in pairs.items():
            lo,hi=first['position'],last['position']
            if hi-lo<font*.7:continue
            aa,bb=u*lo+n*off,u*hi+n*off
            # Fragmented linework must cover the complete interval. A pair of
            # nearby slashes alone cannot create a dimension line.
            coverage=[]
            for index in chain['segments']:
                xs=sorted(float(np.array(q)@u)for q in (segments[index]['a'],segments[index]['b']))
                if xs[1]>=lo-tolerance and xs[0]<=hi+tolerance:coverage.append((max(lo,xs[0]),min(hi,xs[1]),index))
            end=lo;support=[]
            for start,finish,index in sorted(coverage):
                if start>end+tolerance:break
                if finish>end:end=finish;support.append(index)
            if end<hi-tolerance:continue
            intervals.append({'chain_id':chain_id,'u':u,'n':n,'offset':off,'lo':lo,'hi':hi,
                'endpoints_pt':[aa.tolist(),bb.tolist()],
                'source_line_parts':[[segments[i]['source_path'],segments[i]['item']]for i in support],
                'dimension_tick_parts':[first['source_parts'],last['source_parts']],
                'extension_line_parts':[first['extension_parts'],last['extension_parts']]})
            if key in totals:
                intervals[-1]['source_line_terminal_tick_part']=totals[key][2]
    candidates=[]
    for index,span,value in numeric:
        theta=math.radians(span['angle']);direction=np.array([math.cos(theta),-math.sin(theta)])
        b=span['bbox'];center=np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]);size=span.get('size',font)
        matches=[];opposite_side=False
        for interval in intervals:
            u,n=interval['u'],interval['n']
            if abs(float(direction@u))<.985:continue
            vertices=span.get('quad',[(b[0],b[1]),(b[2],b[1]),(b[2],b[3]),(b[0],b[3])])
            normal_extent=[float(np.array(point)@n)for point in vertices]
            # PDF font quads include a small descender/shear overhang beyond
            # the visible digits. A source-format fallback can allow only
            # that edge band; lines crossing the text interior still fail.
            edge_tolerance=tolerance+size*text_edge_fraction
            if min(normal_extent)+edge_tolerance<interval['offset']<max(normal_extent)-edge_tolerance:continue
            x=float(center@u);gap=abs(float(center@n)-interval['offset'])
            lo,hi=interval['lo'],interval['hi'];length=hi-lo
            if gap>size*1.5 or not lo+length*.08-tolerance<=x<=hi-length*.08+tolerance:continue
            if text_above_only and float(direction@u)*(float(center@n)-interval['offset'])>=0:
                opposite_side=True
                continue
            score=gap/size+abs(x-(lo+hi)/2)/length
            matches.append((score,interval))
        if not matches:
            rejected.append({'span_index':index,'label_mm':value,'label_bbox':b,
                'reason':'source_text_on_opposite_side_of_dimension_line'if opposite_side else'no_geometric_tick_pair_and_dimension_line'});continue
        _,selected=min(matches,key=lambda q:q[0])
        length=selected['hi']-selected['lo'];u=selected['u']
        candidates.append({k:v for k,v in selected.items()if k not in ('u','n','offset','lo','hi')})
        candidates[-1].update(label_mm=value,length_pt=length,scale_mm_per_pt=value/length,
            label_bbox=b,span_index=index,axis_angle_deg=math.degrees(math.atan2(u[1],u[0]))%180,
            measured_between='source_dimension_ticks',association_uses_nominal_scale=False,
            text_edge_tolerance_fraction=text_edge_fraction)
    # One numeric label and one tick interval each; retain conflicts for review.
    unique={}
    for row in candidates:
        key=tuple(round(v,4)for point in row['endpoints_pt']for v in point)
        if key in unique and unique[key]['label_mm']!=row['label_mm']:
            rejected.append({**row,'reason':'multiple_numeric_labels_for_one_tick_interval'})
        else:unique[key]=row
    return list(unique.values()),rejected


def orthogonal_axes(values):
    return any(abs(math.sin(math.radians(a-b)))>.9 for a in values for b in values)


def balanced_chain_holdout(rows,groups):
    """Balance counts using complete source chains, not errors or scale values."""
    counts=collections.Counter(q['chain_id']for q in rows)
    combined={0:()}
    for angle,ids in sorted(groups.items()):
        ids=sorted(set(ids))
        if len(ids)<2:options={0:()}
        else:
            options={0:()}
            for id in ids:
                for count,chosen in list(options.items()):
                    key=count+counts[id];candidate=chosen+(id,)
                    if key not in options or candidate<options[key]:options[key]=candidate
            total=sum(counts[id]for id in ids)
            options={k:v for k,v in options.items()if 0<k<total}
        next_options={}
        for first,held in combined.items():
            for second,choice in options.items():
                key=first+second;candidate=tuple(sorted(held+choice))
                if key not in next_options or candidate<next_options[key]:next_options[key]=candidate
        combined=next_options
    accepted=[];total=len(rows)
    for count,ids in combined.items():
        held=set(ids)
        if min(count,total-count)<3:continue
        fit_axes={round(q['axis_angle_deg']/5)*5%180 for q in rows if q['chain_id']not in held}
        hold_axes={round(q['axis_angle_deg']/5)*5%180 for q in rows if q['chain_id']in held}
        if orthogonal_axes(fit_axes)and orthogonal_axes(hold_axes):accepted.append((abs(total-2*count),ids))
    return set(min(accepted)[1])if accepted else None


def length_weighted_median(rows):
    """Median of the controls' scales, each weighted by its tick-interval length: a source with quantised coordinates
    measures a long interval to a much smaller relative error than a short one."""
    ordered=sorted(rows,key=lambda q:q['scale_mm_per_pt'])
    half=sum(q['length_pt']for q in ordered)/2;run=0
    for q in ordered:
        run+=q['length_pt']
        if run>=half:return q['scale_mm_per_pt']


def validate_candidates(candidates,printed_scales=(),existing_scale=None,*,fit_estimator='median'):
    if not candidates:return {'status':'unknown','controls':[],'release_allowed':False}
    # Consensus rejects geometric associations only with an explicit conflict
    # record. An anchored conflict keeps the global result open for review.
    seed=max(candidates,key=lambda a:sum(abs(b['scale_mm_per_pt']/a['scale_mm_per_pt']-1)<=.002 for b in candidates))
    seed_scale=seed['scale_mm_per_pt']
    chosen=[]
    conflicts=[]
    for row in candidates:
        # A short, correctly anchored dimension can exceed the relative
        # consensus band and still satisfy the absolute dimension tolerance.
        tolerance=max(8,.0015*row['label_mm'])
        residual=abs(row['length_pt']*seed_scale-row['label_mm'])
        if abs(row['scale_mm_per_pt']/seed_scale-1)<=.002 or residual<=tolerance:
            chosen.append({**row,'tolerance_mm':tolerance})
        else:
            conflicts.append(row)
    groups=collections.defaultdict(list)
    for row in chosen:
        # Opposite/mirrored text directions describe the same geometric axis.
        orientation=round(row['axis_angle_deg']/5)*5%180
        groups[orientation].append(row['chain_id'])
    heldout=set()
    for orientation,ids in groups.items():heldout.update(sorted(set(ids))[1::2])
    fit=[q for q in chosen if q['chain_id']not in heldout]
    controls=[q for q in chosen if q['chain_id']in heldout]
    partition='interleaved_whole_source_chains'
    if min(len(fit),len(controls))<3:
        balanced=balanced_chain_holdout(chosen,groups)
        if balanced is not None:
            heldout=balanced;partition='whole_source_chains_balanced_by_label_counts_only'
            fit=[q for q in chosen if q['chain_id']not in heldout]
            controls=[q for q in chosen if q['chain_id']in heldout]
    if fit_estimator=='length_weighted_median':scale=length_weighted_median(fit)if fit else None
    else:scale=statistics.median(q['scale_mm_per_pt']for q in fit)if fit else None
    for row in chosen:
        row['role']='held_out'if row['chain_id']in heldout else'fit'
        row['fitted_measured_mm']=row['length_pt']*scale if scale else None
        row['residual_mm']=row['fitted_measured_mm']-row['label_mm']if scale else None
        row['within_tolerance']=scale is not None and abs(row['residual_mm'])<=row['tolerance_mm']
        if existing_scale:
            row['existing_cad_residual_mm']=row['length_pt']*existing_scale-row['label_mm']
            row['existing_cad_within_tolerance']=abs(row['existing_cad_residual_mm'])<=row['tolerance_mm']
    directions=sorted(groups)
    independent_axes=orthogonal_axes(directions)
    holdout_axes={round(q['axis_angle_deg']/5)*5%180 for q in controls}
    fit_axes={round(q['axis_angle_deg']/5)*5%180 for q in fit}
    denominator=scale*72/25.4 if scale else None
    printed_ok=not printed_scales or any(abs(denominator/q-1)<=.005 for q in printed_scales)
    geometry_ok=(len(controls)>=3 and len(fit)>=3 and independent_axes and orthogonal_axes(holdout_axes)and orthogonal_axes(fit_axes)
        and all(q['within_tolerance']for q in chosen)and printed_ok)
    passed=geometry_ok and not conflicts
    return {'status':'dimension_checks_passed'if passed else'needs_review','geometry_checks_passed':geometry_ok,
        'method':'geometric_tick_intervals_with_whole_chain_holdout','mm_per_pdf_point_fitted':scale,
        'existing_cad_mm_per_pdf_point':existing_scale,'scale_denominator_fitted':denominator,
        'printed_scale_labels':list(printed_scales),'printed_scale_consistent':printed_ok,
        'fit_controls':len(fit),'heldout_controls':len(controls),
        'fit_chains':len({q['chain_id']for q in fit}),'heldout_chains':len(heldout),
        'holdout_partition':partition,'partition_uses_numeric_values_or_residuals':False,
        'fit_and_holdout_chains_disjoint':not({q['chain_id']for q in fit}&heldout),
        'independent_axes':independent_axes,'controls':chosen,'anchored_conflicts':conflicts,
        'existing_cad_scale_validated':bool(existing_scale and passed and all(q['existing_cad_within_tolerance']for q in chosen)),
        'scale_engineering_acceptance':'not_inferred_from_node_acceptance',
        'release_allowed':False,'quantity_release_allowed':False}



def _recover_source_totals(page, drawings, spans, printed_scales, existing_scale, base):
    rejected=base.get('unassociated_numeric_labels',[])
    duplicate_indices={q['span_index']for q in rejected if q['reason']=='multiple_numeric_labels_for_one_tick_interval'}
    if (page is None or not duplicate_indices or base.get('anchored_conflicts')
            or not all(q['within_tolerance']for q in base['controls'])):
        return None
    candidates,remaining=dimension_candidates(pdf_segments(page,drawings,page.rect),spans,
        text_edge_fraction=base['text_edge_tolerance_fraction'],include_source_totals=True)
    old={q['span_index']:q['endpoints_pt']for q in base['controls']}
    bound={q['span_index']:q for q in candidates}
    if not all(i in bound and bound[i]['endpoints_pt']==ends for i,ends in old.items()):
        return None
    if not all(i in bound and bound[i].get('source_line_terminal_tick_part')for i in duplicate_indices):
        return None
    kept=set(old)|duplicate_indices
    if any(q['reason']=='multiple_numeric_labels_for_one_tick_interval' and q['span_index']in kept for q in remaining):
        return None
    result=validate_candidates([q for q in candidates if q['span_index']in kept],printed_scales,existing_scale)
    if result['status']!='dimension_checks_passed':
        return None
    result.update(unassociated_numeric_labels=[q for q in rejected if q['span_index']not in duplicate_indices],
        text_edge_tolerance_fraction=base['text_edge_tolerance_fraction'],
        association_variant='native_total_line_terminal_ticks_preserve_view_label_scope',
        source_total_recovery={'preserved_tick_pair_count':len(old),'recovered_span_indices':sorted(duplicate_indices),
            'expanded_native_stroke_scope':'full_page','expanded_numeric_label_scope':False})
    return result

def _text_above_associated_line(candidate,span):
    x0,y0,x1,y1=span['bbox']
    a,b=candidate['endpoints_pt']
    angle=math.radians(span['angle'])
    dx=(x0+x1-a[0]-b[0])/2;dy=(y0+y1-a[1]-b[1])/2
    return dx*math.sin(angle)+dy*math.cos(angle)<0


def _attempt(segments,spans,fraction,printed_scales,existing_scale,*,text_above_only=False,slash_cosine=SLASH_COSINE,
        tick_offset=None,fit_estimator='median',tick_pen_ratio=TICK_PEN_RATIO):
    candidates,rejected=dimension_candidates(segments,spans,text_edge_fraction=fraction,text_above_only=text_above_only,
        slash_cosine=slash_cosine,tick_offset=tick_offset,tick_pen_ratio=tick_pen_ratio)
    result=validate_candidates(candidates,printed_scales,existing_scale,fit_estimator=fit_estimator)
    result['unassociated_numeric_labels']=rejected
    result['text_edge_tolerance_fraction']=fraction
    if any(q['reason']=='multiple_numeric_labels_for_one_tick_interval'for q in rejected):
        result['status']='needs_review';result['existing_cad_scale_validated']=False
    return result


def baseline_band_spans(spans):
    """The same rows with the glyph box rebuilt from the baseline origin, for rows that carry one.

    The native quad of a digit label can sit on the wrong side of the baseline (rotated text of object 346: the quad
    covers the dimension line, the digits are clear of it) or reach below it by a descender digits do not have. A digit
    label is the band from just under the baseline up to the font ascent, along the reading-up direction, over the
    reading-direction extent of the native quad. Rows without origin or ascent are returned unchanged.
    """
    rebuilt=[]
    for row in spans:
        origin,ascent,quad=row.get('origin'),row.get('ascender'),row.get('quad')
        if origin is None or not ascent or ascent<=0 or not quad:
            rebuilt.append(row);continue
        theta=math.radians(row['angle']);size=row.get('size',6)
        reading=np.array([math.cos(theta),-math.sin(theta)]);up=np.array([-math.sin(theta),-math.cos(theta)])
        along=np.array(quad,dtype=float)@reading
        base=float(np.array(origin,dtype=float)@up)
        corners=np.array([reading*a+up*(base+b)for a,b in((along.min(),-BASELINE_BAND_BELOW_EM*size),
            (along.max(),-BASELINE_BAND_BELOW_EM*size),(along.max(),ascent*size),(along.min(),ascent*size))])
        rebuilt.append({**row,'quad':corners.tolist(),'bbox':[float(corners[:,0].min()),float(corners[:,1].min()),
            float(corners[:,0].max()),float(corners[:,1].max())],'native_quad':quad,'native_bbox':row['bbox']})
    return rebuilt


# Last-resort detection (object 346, tech/roof sheets): attempts that relax how ticks and label boxes are read, never
# how the scale is accepted. Each attempt feeds the same validation (whole-chain holdout, controls on two orthogonal
# axes, every control inside its tolerance, printed scale, anchored conflicts) and the outlier tolerance. They run
# only after every attempt above failed, so a sheet confirmed without them is unchanged. A confirmation records which
# relaxation it needed (association_variant, relaxed_detection).
RELAXED_RULES_REVISION='2026.11.20'
# The full-sheet area looks past the view crop, because the dimension chains of a plan can lie outside the structural
# region. A view is not confirmed by chains that belong to another plan of the sheet: at least this many agreeing
# controls must lie inside the view crop (both tick ends), and an explicit panel crop (several plans on one sheet)
# is never widened (analyze(..., full_sheet=False)).
FULL_SHEET_MIN_VIEW_CONTROLS=3
RELAXED_STAGES=(('quantised_tick_geometry',False),('quantised_tick_geometry_with_baseline_text_box',True))
_SUMMARY_KEYS=('status','geometry_checks_passed','mm_per_pdf_point_fitted','fit_controls','heldout_controls','fit_chains',
    'heldout_chains','independent_axes')


def _inside(box,endpoints):
    return all(box[0]<=x<=box[2]and box[1]<=y<=box[3]for x,y in endpoints)


def _restore_native_boxes(result,spans):
    for key in('controls','anchored_conflicts','unassociated_numeric_labels'):
        for row in result.get(key,[]):
            index=row.get('span_index')
            if index is not None and 'native_bbox'in spans[index]and row.get('label_bbox')is not None:
                row['label_band_bbox']=row['label_bbox'];row['label_bbox']=spans[index]['native_bbox']


def _relaxed_detection(page,drawings,crop,segments,spans,printed_scales,existing_scale,default,full_sheet=False):
    areas=[('scale_crop',crop,segments,spans)]
    if full_sheet and page is not None and crop is not None and not p.fitz.Rect(crop).contains(page.rect):
        areas.append(('full_sheet',page.rect,None,None))
    attempts=[]
    for area,box,area_segments,area_spans in areas:
        if area_segments is None:
            area_segments=pdf_segments(page,drawings,box);area_spans=native_spans(page,box)
        for stage,baseline in RELAXED_STAGES:
            used=baseline_band_spans(area_spans)if baseline else area_spans
            result=_attempt(area_segments,used,0,printed_scales,existing_scale,slash_cosine=BENT_SLASH_COSINE,
                tick_offset=QUANTISED_TICK_OFFSET,fit_estimator='length_weighted_median')
            if result['status']!='dimension_checks_passed':result=tolerate_outliers(result)or result
            attempts.append({'attempt':stage,'search_area':area,**{k:result.get(k)for k in _SUMMARY_KEYS},
                'anchored_conflicts':len(result.get('anchored_conflicts',[]))})
            view_controls=None
            if result['status']=='dimension_checks_passed' and area=='full_sheet':
                view_controls=sum(_inside(crop,q['endpoints_pt'])for q in result['controls'])
                attempts[-1]['view_controls']=view_controls
                if view_controls<FULL_SHEET_MIN_VIEW_CONTROLS:
                    attempts[-1]['status']='rejected_too_few_controls_inside_the_view_crop'
                    continue
            if result['status']=='dimension_checks_passed':
                _restore_native_boxes(result,used)
                result.update(association_variant=stage,relaxed_detection={'rules_revision':RELAXED_RULES_REVISION,
                    'search_area':area,'search_area_pdf_display_pt':list(box)if box is not None else None,
                    'slash_pairing_cosine':BENT_SLASH_COSINE,'default_slash_pairing_cosine':SLASH_COSINE,
                    'tick_centre_offset_pt':QUANTISED_TICK_OFFSET,'fit_estimator':'length_weighted_median',
                    'text_box':'baseline_origin_digit_band'if baseline else'native_quad',
                    'baseline_band_below_em':BASELINE_BAND_BELOW_EM if baseline else None,
                    'view_crop_pdf_display_pt':list(crop)if crop is not None else None,
                    'controls_inside_view_crop':view_controls,'controls_outside_view_crop':
                        len(result['controls'])-view_controls if view_controls is not None else None,
                    'default_attempt':{k:default.get(k)for k in _SUMMARY_KEYS},'earlier_relaxed_attempts':attempts[:-1]})
                return result
    default['relaxed_detection_attempts']=attempts
    return None


def _gray_stroke_detection(page,drawings,crop,segments,spans,printed_scales,existing_scale,default):
    """Fallback after the black-stroke paths failed: read neutral-grey strokes too (dimension graphics drawn grey).

    Same acceptance as the default paths (strict and padded label box, outlier tolerance); nothing is relaxed. Runs only
    when the page has grey strokes beyond the black ones, so a sheet without them costs nothing."""
    grey=pdf_segments(page,drawings,crop,gray_max=GRAY_DIMENSION_MAX)
    if len(grey)<=len(segments):return None
    strict=_attempt(grey,spans,0,printed_scales,existing_scale)
    result=strict if strict['status']=='dimension_checks_passed'else None
    if result is None:
        padded=_attempt(grey,spans,.03,printed_scales,existing_scale)
        if padded['status']=='dimension_checks_passed':result=padded
        else:result=tolerate_outliers(padded if len(padded.get('controls',[]))>len(strict.get('controls',[]))else strict)
    if result is None:return None
    inner=result.get('association_variant')
    result.update(association_variant='gray_dimension_strokes',gray_dimension_strokes={
        'rules_revision':GRAY_RULES_REVISION,'gray_max':GRAY_DIMENSION_MAX,'neutral_spread':GRAY_NEUTRAL_SPREAD,
        'black_segments':len(segments),'neutral_segments':len(grey),'inner_association_variant':inner,
        'default_attempt':{k:default.get(k)for k in _SUMMARY_KEYS}})
    return result


# The very last attempt: dimension slashes drawn with the pen of their own line. The acceptance is the strict one, without
# the outlier tolerance: once the pen no longer tells a slash from a hatch stroke, a disagreeing label may be a sign of
# false ticks, so it blocks the sheet. A sheet that is not confirmed keeps the result of the earlier paths unchanged (the
# axis grid cascade reads its fit and conflicts); the attempts are only listed in it.
EQUAL_PEN_RULES_REVISION='2026.12.25'


def _equal_pen_detection(segments,spans,printed_scales,existing_scale,default):
    attempts=[]
    for fraction in(0,.03):
        result=_attempt(segments,spans,fraction,printed_scales,existing_scale,tick_pen_ratio=EQUAL_PEN_RATIO)
        if result['status']=='dimension_checks_passed':
            result.update(association_variant='equal_pen_ticks',equal_pen_ticks={
                'rules_revision':EQUAL_PEN_RULES_REVISION,'tick_pen_ratio':EQUAL_PEN_RATIO,
                'default_tick_pen_ratio':TICK_PEN_RATIO,'default_attempt':{k:default.get(k)for k in _SUMMARY_KEYS}})
            return result
        attempts.append({'text_edge_tolerance_fraction':fraction,**{k:result.get(k)for k in _SUMMARY_KEYS},
            'anchored_conflicts':len(result.get('anchored_conflicts',[]))})
    default['equal_pen_attempts']=attempts
    return None


def analyze(page,drawings,crop,spans,printed_scales=(),existing_scale=None,*,full_sheet=False):
    segments=pdf_segments(page,drawings,crop)
    def attempt(fraction,*,text_above_only=False):
        return _attempt(segments,spans,fraction,printed_scales,existing_scale,text_above_only=text_above_only)
    strict=attempt(0)
    if strict['status']=='dimension_checks_passed':return strict
    padded=attempt(.03)
    padded['strict_text_clearance_attempt']={k:strict.get(k)for k in(
        'status','mm_per_pdf_point_fitted','fit_controls','heldout_controls','fit_chains','heldout_chains')}
    if padded['status']=='dimension_checks_passed':
        padded['association_variant']='font_quad_edge_overhang_with_unchanged_source_tick_centres'
        return padded
    base=padded if len(padded.get('controls',[]))>len(strict.get('controls',[]))else strict
    recovered=_recover_source_totals(page,drawings,spans,printed_scales,existing_scale,base)
    if recovered:
        return recovered
    conflicts=base.get('anchored_conflicts',[])
    if (conflicts and base.get('controls')
            and all(q['within_tolerance'] and _text_above_associated_line(q,spans[q['span_index']])for q in base['controls'])
            and not any(_text_above_associated_line(q,spans[q['span_index']])for q in conflicts)):
        reviewed=attempt(base['text_edge_tolerance_fraction'],text_above_only=True)
        prior={q['span_index']:q['endpoints_pt']for q in base['controls']}
        later={q['span_index']:q['endpoints_pt']for q in reviewed['controls']}
        if reviewed['status']=='dimension_checks_passed' and all(later.get(i)==ends for i,ends in prior.items()):
            reviewed.update(association_variant='native_glyph_side_preserves_existing_tick_pairs',
                source_text_side_recovery={'preserved_tick_pair_count':len(prior),
                    'opposite_side_span_indices':[q['span_index']for q in conflicts]})
            return reviewed
    # Keep incomplete evidence visible for diagnosis; never discard anchored
    # conflicts or weaken the independent-chain acceptance requirements.
    if len(padded.get('controls',[]))>len(strict.get('controls',[])):final=padded
    else:
        strict['font_edge_attempt']={k:padded.get(k)for k in(
            'status','mm_per_pdf_point_fitted','fit_controls','heldout_controls')}
        final=strict
    accepted=tolerate_outliers(final)
    if accepted:return accepted
    grey=_gray_stroke_detection(page,drawings,crop,segments,spans,printed_scales,existing_scale,final)
    if grey:return grey
    return (_relaxed_detection(page,drawings,crop,segments,spans,printed_scales,existing_scale,final,full_sheet)
        or _equal_pen_detection(segments,spans,printed_scales,existing_scale,final)or final)


# Outlier tolerance (owner decision 2026-11-18, consumer ADR-0045): a few dimension labels that disagree
# with otherwise consistent chains must not block the sheet. Applied only after every stricter path above
# failed and only when all geometric checks passed (agreeing controls on both axes, whole-chain holdout,
# printed scale label consistent with the fit when the sheet has one). The outliers stay in the report as
# documentation questions. Two cases:
#  - many agreeing controls: at least OUTLIER_MIN_AGREEING, outliers at most max(1, OUTLIER_MAX_SHARE of them);
#  - one gross outlier: its label and tick interval imply a scale more than GROSS_OUTLIER_SCALE_DEVIATION off
#    the fit (a mislabelled or misassociated interval, not a scale ambiguity), with at least
#    GROSS_OUTLIER_MIN_AGREEING agreeing controls from GROSS_OUTLIER_MIN_CHAINS chains.
OUTLIER_MIN_AGREEING=20
OUTLIER_MAX_SHARE=.10
GROSS_OUTLIER_SCALE_DEVIATION=.20
GROSS_OUTLIER_MIN_AGREEING=8
GROSS_OUTLIER_MIN_CHAINS=3
SECOND_SCALE_AGREEMENT=.002
DUPLICATE_LABEL='multiple_numeric_labels_for_one_tick_interval'
SPLIT_INTERVAL='labels_of_one_tick_interval_add_up_to_its_length'
STRAY_LABEL='extra_label_on_a_confirmed_tick_interval'


# Explained outliers (object 346): labels that sit on a tick interval without contradicting the fitted scale.
#  - STRAY_LABEL: the interval is confirmed by one of its labels (a control, or a label within the absolute
#    dimension tolerance at the fitted scale); its other labels have no interval of their own (a nested dimension
#    whose ticks were not found, a mark next to the line);
#  - SPLIT_INTERVAL: a chain point whose tick was not found merges two intervals and both labels land on the
#    merged one; accepted when the labels stand in order along it, each text centre over its own part, and add up
#    to its length within the absolute dimension tolerance.
# Neither is a documentation error, so neither becomes a documentation question.
def explained_outliers(outliers,controls,scale):
    """Records of explained outliers and the outliers that remain."""
    if not scale:return [],list(outliers)
    def key(q):return tuple(round(v,4)for point in q['endpoints_pt']for v in point)
    def fits(q):return abs(q['length_pt']*scale-q['label_mm'])<=max(8,.0015*q['label_mm'])
    confirmed={key(q)for q in controls if q.get('endpoints_pt')and q.get('within_tolerance')}
    groups=collections.defaultdict(list)
    for q in outliers:
        if q.get('endpoints_pt')and q.get('length_pt')and q.get('label_mm'):groups[key(q)].append(q)
    resolved=set();records=[]
    for interval,rows in groups.items():
        measured=rows[0]['length_pt']*scale
        if interval in confirmed or any(fits(q)for q in rows):
            resolved.update(id(q)for q in rows)
            stray=[q for q in rows if not fits(q)]
            if stray:
                labels=[q['label_mm']for q in stray]
                records.append({'reason':STRAY_LABEL,'labels_mm':labels,'interval_mm':measured,
                    'span_indices':[q.get('span_index')for q in stray],'endpoints_pt':rows[0]['endpoints_pt'],
                    'note':'Подпись '+', '.join(f'{v:g}'for v in labels)+f' на интервале {measured:.0f} мм, '
                        'подтверждённом своей подписью: своего интервала у неё нет'})
            continue
        if len(rows)<2 or len({q.get('span_index')for q in rows})<len(rows)or not all(q.get('label_bbox')for q in rows):
            continue
        a=np.array(rows[0]['endpoints_pt'][0],dtype=float);b=np.array(rows[0]['endpoints_pt'][1],dtype=float)
        if not np.linalg.norm(b-a)>0:continue
        u=(b-a)/np.linalg.norm(b-a)
        def along(q):
            box=q['label_bbox'];return float((np.array([(box[0]+box[2])/2,(box[1]+box[3])/2])-a)@u)
        ordered=sorted(rows,key=along)
        total=sum(q['label_mm']for q in ordered)
        if abs(measured-total)>max(8,.0015*total):continue
        start=0;placed=True
        for q in ordered:
            if not start/scale<=along(q)<=(start+q['label_mm'])/scale:placed=False;break
            start+=q['label_mm']
        if not placed:continue
        resolved.update(id(q)for q in rows)
        labels=[q['label_mm']for q in ordered]
        records.append({'reason':SPLIT_INTERVAL,'labels_mm':labels,'interval_mm':measured,
            'span_indices':[q.get('span_index')for q in ordered],'endpoints_pt':rows[0]['endpoints_pt'],
            'note':' + '.join(f'{v:g}'for v in labels)+f' = {measured:.0f} мм: промежуточная засечка цепочки не распознана'})
    return records,[q for q in outliers if id(q)not in resolved]


def outlier_tolerance(chosen,outliers,scale):
    """The tolerance record when the outliers may stay as documentation questions, else None."""
    if not outliers or not scale or not chosen:return None
    agreeing=len(chosen);chains=len({q['chain_id']for q in chosen})
    rows=[]
    for q in outliers:
        implied=q.get('scale_mm_per_pt')
        rows.append({'span_index':q.get('span_index'),'label_mm':q.get('label_mm'),'length_pt':q.get('length_pt'),
            'reason':q.get('reason','anchored_conflict'),'implied_scale_ratio':implied/scale if implied else None,
            'fitted_measured_mm':q['length_pt']*scale if q.get('length_pt')else None})
    # Two outliers that agree with each other describe a second scale on the view (a detail drawn at another
    # scale), not a typo: the sheet stays on review. Copies of one dimension (the same label on the same length,
    # e.g. a mirrored section of the plan, object 346) are one piece of evidence, not two.
    distinct={}
    for r in rows:
        if r['implied_scale_ratio']:distinct.setdefault((r['label_mm'],round(r['length_pt']or 0,1)),r['implied_scale_ratio'])
    ratios=sorted(distinct.values())
    if any(b/a-1<=SECOND_SCALE_AGREEMENT for a,b in zip(ratios,ratios[1:])):return None
    if agreeing>=OUTLIER_MIN_AGREEING and len(rows)<=max(1,int(OUTLIER_MAX_SHARE*agreeing)):
        rule='few_outliers_among_many_agreeing'
    elif (len(rows)==1 and agreeing>=GROSS_OUTLIER_MIN_AGREEING and chains>=GROSS_OUTLIER_MIN_CHAINS
            and rows[0]['implied_scale_ratio']is not None and abs(rows[0]['implied_scale_ratio']-1)>GROSS_OUTLIER_SCALE_DEVIATION):
        rule='single_gross_outlier'
    else:return None
    questions=[f"Подпись размера {r['label_mm']:g} мм не согласуется с размерными цепочками листа"
        +(f" (по масштабу листа {r['fitted_measured_mm']:.0f} мм)"if r['fitted_measured_mm']is not None else'')
        +' — проверить документацию'for r in rows]
    return {'rule':rule,'agreeing_controls':agreeing,'agreeing_chains':chains,'outliers':rows,
        'documentation_questions':questions}


def tolerate_outliers(result):
    """Accept a result that failed only because of a few outlying labels; None when the rule does not apply."""
    if result.get('status')=='dimension_checks_passed' or not result.get('geometry_checks_passed'):return None
    duplicates=[q for q in result.get('unassociated_numeric_labels',[])if q.get('reason')==DUPLICATE_LABEL]
    controls=result.get('controls',[]);scale=result.get('mm_per_pdf_point_fitted')
    explained,outliers=explained_outliers(list(result.get('anchored_conflicts',[]))+duplicates,controls,scale)
    if explained and not outliers:
        tolerance={'rule':'explained_outliers_only','agreeing_controls':len(controls),
            'agreeing_chains':len({q['chain_id']for q in controls}),'outliers':[],'documentation_questions':[]}
    else:tolerance=outlier_tolerance(controls,outliers,scale)
    if tolerance is None:return None
    if explained:tolerance['explained_outliers']=explained
    existing=result.get('existing_cad_mm_per_pdf_point')
    return {**result,'status':'dimension_checks_passed','outlier_tolerance':tolerance,
        'existing_cad_scale_validated':bool(existing and all(q.get('existing_cad_within_tolerance')for q in result['controls']))}


def load_approved_exclusion(root, scope, source_sha256):
    path=(root/scope['path']).resolve()
    if not path.is_relative_to(root/'Отзывы_пользователя') or p.digest(path)!=scope['sha256']:
        raise ValueError('Scale exclusion must match the registered user decision')
    receipt=json.loads(path.read_bytes())
    if (receipt['schema']!='cad-approved-source-dimension-exclusion-v1'
            or receipt['source_sha256']!=source_sha256 or receipt['scope']!='scale_controls_only'
            or receipt['approved_label_mm']!=1200 or receipt['engineering_acceptance'] or receipt['quantity_release_allowed']):
        raise ValueError('Scale exclusion has the wrong source or authority')
    return {**receipt,'receipt_sha256':scope['sha256']}


def analyze_approved_exclusion(page,drawings,crop,spans,printed_scales,existing_scale,case,receipt_sha256):
    baseline=analyze(page,drawings,crop,spans,printed_scales,existing_scale)
    conflict=case['conflict']
    index=conflict['span_index']
    if (list(crop)!=case['crop_pdf_display_pt'] or page.number+1!=case['pdf_page']
            or baseline.get('anchored_conflicts')!=[conflict] or conflict['label_mm']!=1200
            or index>=len(spans) or spans[index]['bbox']!=conflict['label_bbox']
            or spans[index]['text']!=case['native_label_text'] or spans[index]['quad']!=case['native_label_quad']):
        baseline['authorized_exclusion_applied']=False
        baseline['authorized_exclusion_reason']='registered_source_label_or_ticks_do_not_match'
        return baseline
    filtered=list(spans)
    filtered[index]={**spans[index],'text':''}
    candidates,rejected=dimension_candidates(pdf_segments(page,drawings,crop),filtered,
        text_edge_fraction=case['text_edge_tolerance_fraction'])
    result=validate_candidates(candidates,printed_scales,existing_scale)
    bound={q['span_index']:q['endpoints_pt']for q in result['controls']}
    expected={q['span_index']:q['endpoints_pt']for q in case['original_controls']}
    if (result['status']!='dimension_checks_passed' or bound!=expected
            or any(q['reason']=='multiple_numeric_labels_for_one_tick_interval'for q in rejected)):
        baseline['authorized_exclusion_applied']=False
        baseline['authorized_exclusion_reason']='remaining_independent_chain_check_did_not_reproduce'
        return baseline
    result.update(unassociated_numeric_labels=rejected,authorized_exclusion_applied=True,
        association_variant='user_approved_exact_native_scale_control_exclusion',
        text_edge_tolerance_fraction=case['text_edge_tolerance_fraction'],
        authorized_excluded_dimension={'source_conflict':conflict,'decision_receipt_sha256':receipt_sha256,
            'fitted_interval_mm':conflict['length_pt']*result['mm_per_pdf_point_fitted'],
            'dimension_discrepancy_remains_open':True})
    return result


# Operator calibration: the human-set scale is the view scale; dimension chains only verify it.
CALIBRATION_REVIEW_TOLERANCE = 0.01
CALIBRATION_REJECT_TOLERANCE = 0.05
CALIBRATION_REJECTED_REASON = 'Калибровка расходится с размерами чертежа — проверьте калибровку'
CALIBRATION_UNCONFIRMED_REASON = 'Калибровка не подтверждена размерами'


def operator_calibration(operator_mm_per_pt, calibration_id, dimension_mm_per_pt=None):
    """Compare the operator scale with the dimension-chain scale; both are real mm per PDF point.

    Published status: passed | needs_review | failed (chain-only scale.json keeps dimension_checks_passed).
    Only failed withholds the DXF.
    """
    operator = float(operator_mm_per_pt)
    if not math.isfinite(operator) or operator <= 0:
        raise ValueError('Калибровка масштаба: mm_per_pt должен быть положительным числом.')
    dimension = dimension_mm_per_pt
    if dimension is not None:
        dimension = float(dimension)
        if not math.isfinite(dimension) or dimension <= 0:
            dimension = None
    deviation = abs(operator / dimension - 1) if dimension is not None else None
    if deviation is None:
        status, reason = 'needs_review', CALIBRATION_UNCONFIRMED_REASON
    elif deviation <= CALIBRATION_REVIEW_TOLERANCE:
        status, reason = 'passed', 'Калибровка подтверждена размерами чертежа'
    elif deviation <= CALIBRATION_REJECT_TOLERANCE:
        status = 'needs_review'
        reason = f'Калибровка отличается от размеров чертежа на {deviation * 100:.1f} % — проверьте калибровку'
    else:
        status, reason = 'failed', CALIBRATION_REJECTED_REASON
    return {'status': status, 'source': 'operator_calibration', 'operator_mm_per_pt': operator,
        'calibration_id': calibration_id, 'dimension_mm_per_pt': dimension, 'deviation': deviation,
        'tolerances': {'review': CALIBRATION_REVIEW_TOLERANCE, 'reject': CALIBRATION_REJECT_TOLERANCE},
        'reason': reason}
