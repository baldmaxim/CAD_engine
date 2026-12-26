"""Conservative source-vector prototype. No issue/page/source-ID selectors.

detect accepts native source polylines. Dimensions below are geometric evidence
limits, never product sizes. Original points are retained for all exports.
"""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
from shapely.geometry import LineString, Point, box, mapping
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree


def _key(row):
    return row['source_path'], row.get('part', 0)


def _fit(points):
    pts=np.asarray(points,dtype=float)
    if not 4<=len(pts)<=200:return None
    local=pts-pts.mean(axis=0)
    if np.linalg.matrix_rank(local)<2:return None
    c=np.linalg.lstsq(2*local,(local*local).sum(axis=1),rcond=None)[0]+pts.mean(axis=0)
    radii=np.linalg.norm(pts-c,axis=1);r=float(np.median(radii))
    residual=float(max(abs(radii-r)))
    angles=np.unwrap(np.arctan2(pts[:,1]-c[1],pts[:,0]-c[0]));delta=np.diff(angles)
    sweep=abs(float(np.degrees(angles[-1]-angles[0])))
    # Loose arcs alone can never produce a system: own leaf and parent required.
    if not 250<=r<=2000 or residual>6 or not 35<=sweep<=140:return None
    if np.any(delta*delta.sum() < -1e-5):return None
    return {'center_mm':c.tolist(),'radius_mm':r,'sweep_deg':sweep,'max_residual_mm':residual}


def _absorb(c,p):
    """Evidence of panel p goes to panel c; c keeps its own geometry."""
    c['keys']=c['keys']|p['keys']
    c['wickets']=c['wickets']+[w for w in p['wickets']if not any(w['arc_keys']&q['arc_keys']for q in c['wickets'])]
    for own,other in zip(c['supports'],p['supports']):
        for k,evidence in other.items():
            if k not in own or evidence['distance_to_parent_end_mm']<own[k]['distance_to_parent_end_mm']:own[k]=evidence
    c['supports']=[{k:v for k,v in own.items()if k not in c['keys']}for own in c['supports']]
    c['fire_labels']=c['fire_labels']+[t for t in p['fire_labels']if t not in c['fire_labels']]

def _merge_layers(accepted,lines,rows):
    """Layers of one leaf drawn as separate closed strips are one panel.

    Only accepted panels owning a common source part are considered: without
    merging they always end in 'Ambiguous source membership', so any other
    sheet keeps its result. Panels touching only by their ends stay separate.
    """
    panels=list(accepted);tol=.15
    def layers(c,p):
        if c['poly'] is None or p['poly'] is None:return None
        total=c['thickness']+p['thickness'];n=np.array([-c['u'][1],c['u'][0]]);offset=p['center']-c['center']
        if total>150+tol or abs(float(c['u']@p['u']))<.9999 or abs(c['length']-p['length'])>tol:return None
        if abs(float(offset@c['u']))>tol or abs(abs(float(offset@n))-total/2)>tol:return None
        shared=c['keys']&p['keys']
        if not any(abs(line.length-c['length'])<=tol for line,q in zip(lines,rows)if q['_key']in shared):return None
        merged=unary_union([c['poly'].buffer(.1,join_style=2),p['poly'].buffer(.1,join_style=2)]).buffer(-.1,join_style=2)
        return merged if merged.geom_type=='Polygon'else None
    def step():
        for i,c in enumerate(panels):
            for p in panels[i+1:]:
                if not c['keys']&p['keys']:continue
                merged=layers(c,p)
                if merged is None:continue
                c['layer_thicknesses']=c.get('layer_thicknesses',[c['thickness']])+p.get('layer_thicknesses',[p['thickness']])
                half=c['u']*c['length']/2;center=np.array(merged.centroid.coords[0])
                c.update(poly=merged,center=center,ends=[center-half,center+half],thickness=c['thickness']+p['thickness'],
                    junction_error_mm=max(c['junction_error_mm'],p['junction_error_mm']))
                _absorb(c,p);return p
        # The outer faces of the same leaf may also form a panel of their own.
        for c in panels:
            if 'layer_thicknesses'not in c:continue
            for p in panels:
                if p is c or not c['keys']&p['keys']:continue
                if p['keys']<=c['keys']or(p['poly']is not None and c['poly'].hausdorff_distance(p['poly'])<.25):
                    _absorb(c,p);return p
        return None
    while (gone:=step())is not None:panels=[p for p in panels if p is not gone]
    return panels

def detect(strokes, *, mm_per_unit=1.0, spans=()):
    """Return parent systems, source-only evidence and unique part ownership.

    IDs are opaque provenance keys only. Input ordering, absolute translation,
    page number and issue rectangles have no role in recognition. No geometry
    is completed. Shared native frame parts have a separate context owner.
    """
    rows=[{**q,'_key':_key(q),'_pts':np.array(q['points'],float)*mm_per_unit}for q in strokes if len(q['points'])>=2]
    if len({_key(q) for q in rows})!=len(rows):raise ValueError('Source part keys must be unique')
    bykey={q['_key']:q for q in rows}
    lines=[LineString(q['_pts']) for q in rows];tree=STRtree(lines)
    def near(g,d):return [int(i)for i in tree.query(g.buffer(d))if lines[int(i)].distance(g)<=d]
    def record(k):return {'source_path':k[0],'part':k[1]}
    def segment(q,i=0):return q['_pts'][i],q['_pts'][i+1]
    segments=[]
    for index,q in enumerate(rows):
        for j,(a,b) in enumerate(zip(q['_pts'],q['_pts'][1:])):
            v=b-a;l=float(np.linalg.norm(v))
            if l>0:segments.append((index,j,a,b,v/l,l))
    seglines=[LineString([s[2],s[3]])for s in segments];segtree=STRtree(seglines)
    def nearsegs(g,d):return [segments[int(i)]for i in segtree.query(g.buffer(d))if seglines[int(i)].distance(g)<=d]
    candidates=[]
    # 1. Genuine cycles within one native part; polygonize cannot add a chord.
    for i,q in enumerate(rows):
        if len(q['_pts'])<4:continue
        for poly in polygonize(unary_union(lines[i])):
            rect=poly.minimum_rotated_rectangle;coords=list(rect.exterior.coords)
            v,l=max(((np.array(b)-a,math.dist(a,b))for a,b in zip(coords,coords[1:])),key=lambda x:x[1])
            short=min(math.dist(a,b)for a,b in zip(coords,coords[1:]))
            if not 1850<=l<=15000 or not 15<=short<=120 or poly.area/rect.area<.985:continue
            u=v/l
            if u[0]<-1e-9 or(abs(u[0])<1e-9 and u[1]<0):u=-u
            candidates.append({'keys':{q['_key']},'poly':poly,'u':u,'center':np.array(poly.centroid.coords[0]),'length':l,'thickness':short,'closure':'closed_actual_single_part_cycle','junction_error_mm':0})
    # 2. Separate true long faces + actual short end lines (possibly absent).
    sides=[(i,q)for i,q in enumerate(rows)if len(q['_pts'])==2 and 1850<=lines[i].length<=15000]
    for ai,(ia,a) in enumerate(sides):
        ap=a['_pts'];u=(ap[-1]-ap[0])/lines[ia].length;n=np.array([-u[1],u[0]])
        for ib,b in sides[ai+1:]:
            bp=b['_pts'];v=(bp[-1]-bp[0])/lines[ib].length
            if abs(float(u@v))<.999999:continue
            along_a=sorted(ap@u);along_b=sorted(bp@u)
            if max(abs(x-y)for x,y in zip(along_a,along_b))>1:continue
            thickness=abs(float((ap.mean(axis=0)-bp.mean(axis=0))@n))
            if not 15<=thickness<=120:continue
            keys={a['_key'],b['_key']};caps=[];errors=[]
            for end in (0,1):
                pa=ap[np.argmin(ap@u) if end==0 else np.argmax(ap@u)]
                pb=bp[np.argmin(bp@u) if end==0 else np.argmax(bp@u)]
                found=[]
                for si,sj,x,y,sv,sl in nearsegs(LineString([pa,pb]),.15):
                    if rows[si]['_key'] in keys or abs(float(sv@u))>.01:continue
                    err=min(max(math.dist(x,pa),math.dist(y,pb)),max(math.dist(x,pb),math.dist(y,pa)))
                    if err<=.15:found.append((err,rows[si]['_key']))
                if found:
                    errors.append(min(x[0]for x in found));caps.extend(k for e,k in found)
            keys.update(caps)
            l=min(along_a[1],along_b[1])-max(along_a[0],along_b[0])
            poly_candidates=list(polygonize(unary_union([lines[next(i for i,q in enumerate(rows)if q['_key']==k)]for k in keys]))) if len(errors)==2 else []
            closed=any(abs(p.area-l*thickness)<=l*thickness*.005 for p in poly_candidates)
            poly=max(poly_candidates,key=lambda p:p.area)if closed else None
            center=(ap.mean(axis=0)+bp.mean(axis=0))/2
            if u[0]<-1e-9 or(abs(u[0])<1e-9 and u[1]<0):u=-u
            candidates.append({'keys':keys,'poly':poly,'u':u.copy(),'center':center,'length':l,'thickness':thickness,'closure':'closed_actual_multipart_cycle'if closed else 'partial_actual_lines','junction_error_mm':max(errors,default=None),'cap_count':len(errors)})
    # Remove duplicate candidate representations, without joining adjacent panels.
    unique=[]
    for c in sorted(candidates,key=lambda c:(len(c['keys']),c['length'])):
        same=next((p for p in unique if c['keys']<=p['keys'] or p['keys']<=c['keys'] or(c['poly']is not None and p['poly']is not None and c['poly'].hausdorff_distance(p['poly'])<.15 and abs(c['poly'].area-p['poly'].area)<max(c['poly'].area,p['poly'].area)*.001)),None)
        if same is not None:same['keys'].update(c['keys'])
        else:unique.append(c)
    candidates=unique
    # 3. Arc + independent radial source leaf. Partial arcs may use only real,
    # contiguous source segments lying on the same fitted circle.
    rawarcs=[]
    for i,q in enumerate(rows):
        if q.get('closed') or np.linalg.norm(q['_pts'][0]-q['_pts'][-1])<.001:continue
        fit=_fit(q['_pts'])
        if fit:rawarcs.append((i,fit))
    wickets=[]
    for ai,fit in rawarcs:
        arc=rows[ai];center=np.array(fit['center_mm']);r=fit['radius_mm'];leafs=[]
        for li in near(Point(center),r+100):
            q=rows[li]
            if len(q['_pts'])!=2 or li==ai:continue
            a,b=q['_pts'];length=float(np.linalg.norm(b-a))
            da,db=np.linalg.norm(a-center),np.linalg.norm(b-center)
            hinge,tip=(a,b)if da<=db else(b,a)
            if min(da,db)>35 or abs(length-r)>max(45,r*.065):continue
            if min(math.dist(tip,p)for p in (arc['_pts'][0],arc['_pts'][-1]))>20:continue
            leafs.append((min(da,db)+abs(length-r),li,hinge,tip))
        if not leafs:continue
        score,li,hinge,tip=min(leafs,key=lambda q:q[0]);q=rows[li]
        arc_keys={arc['_key']};chain=list(arc['_pts']);continuations=[]
        # Growth never makes vertices. Keep gaps and fit limitations explicit.
        for iteration in range(8):
            matches=[]
            for si in set(near(Point(chain[0]),.15)+near(Point(chain[-1]),.15)):
                s=rows[si]
                if s['_key'] in arc_keys or si==li or s.get('closed') or len(s['_pts'])>3:continue
                pts=s['_pts'];radii=np.linalg.norm(pts-center,axis=1)
                if max(abs(radii-r))>6 or lines[si].length>r*.5:continue
                for end in (0,-1):
                    for rev in (False,True):
                        p=pts[::-1]if rev else pts
                        err=math.dist(chain[end],p[0])
                        if err<=.15:matches.append((err,si,end,p))
            if not matches:break
            err,si,end,pts=min(matches,key=lambda q:q[0]);s=rows[si]
            proposed=chain+list(pts[1:])if end==-1 else list(pts[:0:-1])+chain
            combined=_fit(proposed)
            if not combined or combined['sweep_deg']>105:break
            chain=proposed;arc_keys.add(s['_key']);continuations.append({'source':record(s['_key']),'junction_distance_mm':err})
        combined=_fit(chain)or fit
        # Hinge and actual closed endpoint must both sit on the broad parent.
        for ci,c in enumerate(candidates):
            u=c['u'];n=np.array([-u[1],u[0]]);hc=hinge-c['center']
            if abs(float(hc@n))>c['thickness']/2+8 or abs(float(hc@u))>c['length']/2-100:continue
            closed_ends=[p for p in(chain[0],chain[-1])if abs(float((p-c['center'])@n))<=c['thickness']/2+8 and abs(float((p-c['center'])@u))<=c['length']/2+8]
            if not closed_ends:continue
            ld=(tip-hinge)/np.linalg.norm(tip-hinge)
            if abs(float(ld@u))>.2:continue
            wickets.append({'candidate':ci,'arc_keys':arc_keys,'leaf_key':q['_key'],'fit':fit,'combined_fit':combined,'continuations':continuations,'hinge_mm':hinge.tolist(),'closed_source_endpoints_mm':[p.tolist()for p in closed_ends],'source_leaf_is_single_line':True,'arc_completion_added':False})
    # 4. Independent transverse end supports. Partial parallel strips are only
    # accepted with a source-confirmed wicket, never as bare wall/guide pairs.
    accepted=[]
    for ci,c in enumerate(candidates):
        u=c['u'];n=np.array([-u[1],u[0]]);ends=[c['center']-u*c['length']/2,c['center']+u*c['length']/2]
        support=[]
        for p in ends:
            found={}
            for si,sj,a,b,v,l in nearsegs(Point(p),150):
                key=rows[si]['_key']
                if key in c['keys'] or not 100<=l<=1000 or abs(float(v@u))>.03:continue
                dist=LineString([a,b]).distance(Point(p))
                evidence={'distance_to_parent_end_mm':dist,'segment_index':sj,'segment_points_mm':[a.tolist(),b.tolist()],'transverse_length_mm':l,'absolute_axis_dot_product':abs(float(v@u)),'support_object_type_unconfirmed':True}
                if key not in found or dist<found[key]['distance_to_parent_end_mm']:found[key]=evidence
            support.append(found)
        ws=[w for w in wickets if w['candidate']==ci]
        texts=[]
        geom=c['poly'].boundary if c['poly'] is not None else LineString(ends)
        for span in spans:
            text=span.get('text','').strip().replace(' ','').upper()
            if text not in('EI60','EIS60'):continue
            b=np.array(span['bbox'])*mm_per_unit
            if Point((b[:2]+b[2:])/2).distance(geom)<=1500:texts.append(span)
        if not ws and not(all(support)and texts and c['poly'] is not None):continue
        c.update(wickets=ws,supports=support,fire_labels=texts,ends=ends)
        accepted.append(c)
    accepted=_merge_layers(accepted,lines,rows)
    systems=[];claims=defaultdict(lambda:defaultdict(set))
    for c in accepted:
        sid='PANEL_SYSTEM_'+str(len(systems)+1).zfill(3)
        keys=c['keys'];u=c['u'];n=np.array([-u[1],u[0]])
        def claim(k,role):claims[k][sid].add(role)
        for k in keys:claim(k,'parent_panel_source')
        for w in c['wickets']:
            for k in w['arc_keys']:claim(k,'embedded_wicket_actual_swing')
            claim(w['leaf_key'],'embedded_wicket_source_leaf')
        for sup in c['supports']:
            for k in sup:claim(k,'independent_end_support')
        # Actual parallel guide/frame evidence; semantic role stays unconfirmed.
        # Include dashed runs only when repeated collinear sources prove a run.
        frame=[];dash=[]
        parent_geom=LineString(c['ends'])
        for ri in near(parent_geom,400):
            q=rows[ri];k=q['_key']
            if k in keys or any(k in w['arc_keys']or k==w['leaf_key']for w in c['wickets']):continue
            pts=q['_pts'];along=(pts-c['center'])@u;across=(pts-c['center'])@n
            aligned=[]
            for a,b in zip(pts,pts[1:]):
                v=b-a;l=np.linalg.norm(v)
                if l<100:continue
                if abs(float(v@u))/l>.999:
                    pa=sorted((float((a-c['center'])@u),float((b-c['center'])@u)))
                    overlap=max(0,min(pa[1],c['length']/2)-max(pa[0],-c['length']/2))
                    offset=abs(float(((a+b)/2-c['center'])@n))
                    # A nearby annotation line is not frame evidence. Require
                    # an actual collinear face/guide continuation on the panel
                    # plane; dashed offset runs have their own stronger test.
                    if offset<=c['thickness']/2+5 and overlap>=max(200,c['length']*.05):aligned.append((overlap,offset))
            if aligned:
                frame.append({'source':record(k),'max_overlap_mm':max(x[0]for x in aligned),'min_offset_mm':min(x[1]for x in aligned),'role':'actual_parallel_frame_or_guide_context_unconfirmed'})
                claim(k,'actual_parallel_frame_or_guide_context_unconfirmed')
            elif len(pts)==2 and 150<=lines[ri].length<=500 and np.ptp(across)<.2 and 50<=abs(float(across.mean()))<=400:
                if along.max()>=-c['length']/2-2000 and along.min()<=c['length']/2+2000:dash.append((ri,float(across.mean())))
        # Extend seed dashes along their actual collinear repeat run, including
        # source portions outside the parent/issue rectangle. No gap is drawn.
        seed_offsets=[offset for ri,offset in dash]
        dash=[]
        for ri,q in enumerate(rows):
            pts=q['_pts']
            if len(pts)!=2 or not 150<=lines[ri].length<=500:continue
            across=(pts-c['center'])@n
            if np.ptp(across)>.2:continue
            offset=float(across.mean())
            if any(abs(offset-o)<=.5 for o in seed_offsets):dash.append((ri,offset))
        grouped=[]
        for ri,offset in sorted(dash,key=lambda x:x[1]):
            if not grouped or abs(offset-grouped[-1][0][1])>.5:grouped.append([])
            grouped[-1].append((ri,offset))
        dashruns=[]
        for group in grouped:
            parts=sorted(group,key=lambda item:float((rows[item[0]]['_pts']@u).min()))
            runs=[]
            for item in parts:
                ri,offset=item;along=rows[ri]['_pts']@u
                if not runs or float(along.min())-float((rows[runs[-1][-1][0]]['_pts']@u).max())>650:runs.append([])
                runs[-1].append(item)
            for run in runs:
                if len(run)<4:continue
                indices=[i for i,o in run];lengths=[lines[i].length for i in indices]
                if max(lengths)/min(lengths)>1.5:continue
                along=np.concatenate([rows[i]['_pts']@u for i in indices])-float(c['center']@u)
                if along.max()<-c['length']/2 or along.min()>c['length']/2:continue
                for i in indices:claim(rows[i]['_key'],'actual_dashed_parallel_guide_context_unconfirmed')
                # End returns are separately existing sources, never a closure
                # inferred from the dashed-run extent.
                returns=[]
                for value in (float(along.min()),float(along.max())):
                    point=c['center']+u*value+n*run[0][1]
                    for si,sj,a,b,v,l in nearsegs(Point(point),.15):
                        if 50<=l<=500 and abs(float(v@u))<.01:
                            key=rows[si]['_key'];claim(key,'actual_guide_run_end_return_unconfirmed');returns.append(record(key))
                dashruns.append({'sources':[record(rows[i]['_key'])for i in indices],'offset_mm':float(np.mean([o for i,o in run])),'observed_extent_along_parent_mm':[float(along.min()),float(along.max())],'end_return_sources':returns,'bridging_segments_added':False})
        systems.append({'id':sid,'classification':'source_panel_system_type_unconfirmed','product_type':None,'nominal_size_mm':None,
            'parent_panel':{'sources':[record(k)for k in sorted(keys)],'boundary_status':c['closure'],'actual_cycle_geometry_mm':mapping(c['poly'])if c['poly'] is not None else None,'observed_long_extent_mm':c['length'],'observed_thin_extent_mm':c['thickness'],'maximum_cap_junction_error_mm':c['junction_error_mm'],'invented_closing_edges':False}|({'merged_layer_thicknesses_mm':c['layer_thicknesses']}if 'layer_thicknesses'in c else{}),
            'embedded_wickets':[{k:v for k,v in w.items()if k not in('candidate','arc_keys','leaf_key')}|{'arc_sources':[record(k)for k in sorted(w['arc_keys'])],'leaf_sources':[record(w['leaf_key'])],'standalone_door_export':False,'swing_boundary_status':'source_chain_only','opening_status':'partial_source_line_support_only','unproved':['two physical wicket jambs','closed leaf material outline','construction opening polygon']}for w in c['wickets']],
            'end_support_evidence':[[{'source':record(k),**evidence}for k,evidence in sorted(sup.items())]for sup in c['supports']],
            'frame_or_guide_evidence':frame,'dashed_guide_evidence':dashruns,'opening':{'status':'partial'if any(c['supports'])or frame else'unknown','polygon':None,'reason':'Source panel/guide/support lines do not by themselves certify a complete construction opening.'},
            'source_label_evidence':c['fire_labels'],'review_status':'open'})
    # A context part crossing two distinct systems has one global context owner.
    contexts=[];registry=[]
    for k,owners in sorted(claims.items()):
        direct=[sid for sid,roles in owners.items()if any(r.startswith('parent_panel')or r.startswith('embedded_wicket')for r in roles)]
        if len(direct)>1:raise ValueError('Ambiguous source membership: '+repr(k))
        if direct:owner=direct[0]
        elif len(owners)==1:owner=next(iter(owners))
        else:
            owner='SHARED_SOURCE_CONTEXT_'+str(len(contexts)+1).zfill(3)
            contexts.append({'id':owner,'source':record(k),'system_references':sorted(owners),'not_a_join_between_panels':True})
        q=bykey[k]
        registry.append({**record(k),'owner':owner,'evidence_references':{s:sorted(r)for s,r in owners.items()},'points_original_units':q['points'],'closed_native_flag':q.get('closed',False),'export':'original_polyline_only','synthetic_geometry':False})
    return {'schema':'source-panel-system-prototype-v1','coordinate_system':'input axes retained; lengths and fit coordinates scaled to mm','systems':systems,'shared_source_context':contexts,'source_parts':registry,'suppress_standalone_door_parts':[record(k)for k,v in claims.items()if any(any(r.startswith('embedded_wicket')for r in roles)for roles in v.values())],
        'limits':{'generalized_production_detector':False,'fire_label_does_not_confirm_product':True,'opening_material_or_polygon_created':False,'all_source_parts_have_exactly_one_export_owner':True}}
