"""Isolated PDF-only transfer runs. Never overwrite the accepted pilot or register."""
from __future__ import annotations
import argparse
import contextlib
import datetime
import gzip
import html
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path
import os
from unittest.mock import patch
import pipeline as p
import plan_layers
import window_pilot as wp
import door_detector as dd
import architecture_pass as arch
import architecture_audit as audit
import full_plan_pass as fp
import scale_validation as sv
import axis_scale
import pdf_finish_engine
import convert_hints
from PIL import Image
from shapely.geometry import shape,Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely import get_parts
from architectural_geometry import source_strokes
from pdf_finish_engine import PDFContext
from topology_pass import apply_topology
from door_assemblies import add_cad_door_blocks,write_door_schedule
from catalog_review import fingerprint
import masonry_thickness as mt
from recognition_progress import report_to
from pdf_job_monitor.engine_version import engine_manifest as snapshot_engine

CODE=Path(__file__).resolve().parent
BASE=p.ROOT/'13_Контрольная_версия_архитектуры'
OUT=p.ROOT/'14_Проверка_других_планов'
STAGES=[('source','PDF и исходные данные'),('regions','Область плана'),('scale','Масштаб'),
        ('geometry','Стены и фасад'),('assemblies','Дверные блоки и помещения'),
        ('checks','Контроль геометрии'),('export','Слои CAD и отчёт')]
REFERENCE_COLOR=[0.32155999541282654,0.34900999069213867,0.36469998955726624]
GUARD={'active':False,'blocked':[]}
STATE_LABELS={'done':'Выполнено','running':'Выполняется','needs_review':'Нужна проверка','error':'Ошибка',
              'queued':'В очереди',
              'completed_requires_review':'Прогон завершён · требуется проверка','completed_with_errors':'Прогон завершён с ошибками',
              'dimension_checks_passed':'Проверка размерными цепями пройдена','unknown':'Недостаточно данных'}
TRANSFER_BASE_STYLES=dict(fp.STYLES)


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def recognition_audit(event,args):
    if not GUARD['active'] or event!='open' or not isinstance(args[0],(str,bytes)):return
    path=Path(args[0]).resolve()
    forbidden=path.suffix.lower()in('.dwg','.dxf')
    for name in ('Пилот_Лист_9','06_Справочник_элементов','08_PDF_проход_v2',
                 '09_Очередность_и_примыкания','10_Архитектура_пилот',
                 '11_Контроль_архитектуры','12_Проемы_и_границы_МОП'):
        if path.is_relative_to(p.ROOT/name):forbidden=True
    if forbidden:
        GUARD['blocked'].append(str(path))
        raise RuntimeError('Recognition attempted to read pilot results or native CAD: '+str(path))


sys.addaudithook(recognition_audit)


@contextlib.contextmanager
def recognition_only():
    GUARD['active']=True
    try:
        with patch.object(pdf_finish_engine,'recognize',side_effect=RuntimeError('Finishes are paused')):
            yield
    finally:GUARD['active']=False


def choose_scale(result,printed):
    fitted=result.get('mm_per_pdf_point_fitted')
    labels=result.get('fit_controls',0)+result.get('heldout_controls',0)
    chains=result.get('fit_chains',0)+result.get('heldout_chains',0)
    printed_consistent=bool(fitted and any(abs(fitted*72/25.4/q-1)<=.005 for q in printed if q>0))
    if fitted and math.isfinite(fitted) and fitted>0 and ((labels>=3 and chains>=2)or printed_consistent):
        return fitted,'dimension_chains',result['status']
    if len(set(printed))==1 and printed[0]>0:
        return printed[0]*25.4/72,'printed_scale_only','needs_review'
    return None,'unknown','needs_review'


def analysis_region(core,context_crop,scale):
    # Allow exterior profiles/insulation around the structural envelope. This
    # is a region candidate, not a claim that all detached structures fit it.
    margin=2200/scale
    return list((p.fitz.Rect(core)+(-margin,-margin,margin,margin))&p.fitz.Rect(context_crop))


def locate_regions(page,drawings,split=False):
    from view_regions import reference_regions,structural_fill_region
    annotations=CODE/'Принятые_области.json'
    if annotations.exists():
        entries=json.loads(annotations.read_text(encoding='utf-8'))['regions']
        if any(q['pdf_page']==page.number+1 for q in entries)and page.parent.name:
            matches=reference_regions(page.number+1,p.digest(Path(page.parent.name)),entries)
            if matches:
                for q in matches:
                    if p.digest(p.ROOT/q['calibration_certificate'])!=q['calibration_certificate_sha256']:
                        raise RuntimeError('Reference scale certificate changed')
                return matches
    if not split:
        region=structural_fill_region(page,drawings)
        return [region]if region else p.detect_regions(page,drawings)
    # Multiple plan captions define separate horizontal panels. The old
    # thick-stroke clustering also found explication tables; a table must
    # never be substituted for a floor view. No pilot coordinates are used.
    captions=[q for q in p.native_spans(page,page.rect)
              if q['text'].strip().startswith('План')and q['bbox'][1]<page.rect.height*.2]
    captions.sort(key=lambda q:q['bbox'][0])
    if len(captions)!=2:raise RuntimeError('Two independent plan captions required; review view regions')
    centers=[(q['bbox'][0]+q['bbox'][2])/2 for q in captions]
    if centers[1]-centers[0]<page.rect.width*.15:raise RuntimeError('Plan captions are not separate view panels')
    split_x=sum(centers)/2;output=[]
    from material_profiles import select_profile
    # Same structural grays as view_regions.structural_fill_region: monolith and shaft fills of the sheet's profile.
    profile,_=select_profile(drawings,page.get_text('words'),page,page.rect,None)
    structural_grays=[*profile['monolith_fill_gray'],*profile['shaft_fill_gray']]
    for caption,(lo,hi)in zip(captions,[(0,split_x),(split_x,page.rect.width)]):
        solids=[]
        for d in drawings:
            if d['type']not in('f','fs')or not any(p.isgray(d.get('fill'),gray)for gray in structural_grays):continue
            r=p.displayed_rect(page,d['rect'])
            if r.width*r.height>=1 and lo<r.x0 and r.x1<hi and caption['bbox'][3]<r.y0 and r.y1<page.rect.height*.87:
                solids.append(r)
        if len(solids)<8:raise RuntimeError('Caption panel has insufficient architectural fills; region requires review')
        core=p.fitz.Rect(min(r.x0 for r in solids),min(r.y0 for r in solids),max(r.x1 for r in solids),max(r.y1 for r in solids))
        crop=(core+(-64,-64,64,64))&p.fitz.Rect(lo,0,hi,page.rect.height)
        output.append({'crop':list(crop),'core':list(core),'scale_crop':[lo,0,hi,page.rect.height],'method':'source_plan_captions_and_structural_fill_panels',
                       'caption':caption['text'],'caption_bbox':caption['bbox'],'approved':False})
    return output


def engine_manifest():
    return snapshot_engine(CODE)


def protected_checks(baseline):
    failures=[q['path']for q in baseline['protected_artifacts']
              if not(p.ROOT/q['path']).is_file()or p.digest(p.ROOT/q['path'])!=q['sha256']]
    snapshots=[q['snapshot']for q in baseline['engine_files']
               if not(BASE/q['snapshot']).is_file()or p.digest(BASE/q['snapshot'])!=q['sha256']]
    if failures or snapshots:raise RuntimeError('Frozen baseline changed: '+str(failures+snapshots))
    return {'protected_artifacts_checked':len(baseline['protected_artifacts']),
            'frozen_engine_files_checked':len(baseline['engine_files']),'unchanged':True}


def grown_region(region,grid,page,drawings,scale,printed_scales):
    """The view region grown to the concrete structures inside the axis grid. Only with the concrete hatch of a legend in the
    profile; the scale and its report are not touched."""
    if region.get('analysis_crop')or region.get('method')!='structural_stroke_components':return region
    from material_profiles import select_profile
    from view_regions import extend_to_axis_grid,grid_for_extension
    profile,_=select_profile(drawings,page.get_text('words'),page,page.rect,None);signatures=profile.get('concrete_hatch_signatures')
    if not signatures:return region
    try:grid=grid_for_extension(region,grid,page,drawings,scale,printed_scales)
    except Exception as error:              # as the grid of the view: a failed reading must not fail the sheet
        return{**region,'axis_grid_extension_error':type(error).__name__}
    return extend_to_axis_grid(region,grid,page,drawings,scale,signatures)


def fresh_bays(page,drawings,core,crop,scale):
    # find_bays consumes displayed rectangles; rotation is applied once here.
    from material_profiles import select_profile
    # The same profile choice as plan_layers.analyze: monolith fill gray and door pen/stitching differ per sheet convention.
    profile,_=select_profile(drawings,page.get_text('words'),page,p.fitz.Rect(crop),scale)
    monolith_grays=profile['monolith_fill_gray']
    displayed=[{**d,'rect':p.displayed_rect(page,d['rect'])}for d in drawings]
    solids=[d for d in displayed if d['type']in('f','fs')and any(p.isgray(d.get('fill'),gray)for gray in monolith_grays)
            and p.fitz.Rect(core).contains(d['rect'])]
    if not solids:return [],['Нет опор монолита для текущего шаблона фасадных пролётов.']
    elements=dd.extract_elements(page,drawings,p.fitz.Rect(crop),scale,profile)
    bays=wp.detect(wp.find_bays(displayed,p.fitz.Rect(core),scale,monolith_grays),elements,scale)
    for bay in bays:
        if bay['status']=='lamella_screen_candidate':bay['parts']=wp.screen_parts(elements,bay,scale)
    return wp.normalize_physical_parts(bays),[]


def configure_transfer_styles(*, profile_connections=False):
    # Each view starts with the same material styles. QA-only layers from a
    # preceding view must not enter the construction/material ordering graph.
    fp.STYLES=dict(TRANSFER_BASE_STYLES)
    arch.configure_rendering()
    fp.STYLES['qa_rooms']=('Границы МОП: кандидаты для проверки',(0,110,190),'QA_ГРАНИЦЫ_МОП_НЕ_МАТЕРИАЛ',140)
    fp.STYLES['qa_portals']=('Лифтовые входы: топологические границы',(175,35,155),'QA_ЛИФТОВЫЕ_ВХОДЫ_НЕ_ДВЕРИ',200)
    fp.STYLES['gates']=('Ворота: единые блоки-кандидаты',(210,115,0),'03_ВОРОТА_БЛОКИ',30)
    fp.STYLES['closures']=('Ворота / шторы: тип системы не подтверждён',(195,90,0),'QA_ВОРОТА_ШТОРЫ_ТИП_НЕИЗВЕСТЕН',30)
    fp.STYLES['qa_glazing']=('Остекление фасада: исходные профили-кандидаты',(0,160,115),'QA_ОСТЕКЛЕНИЕ_ФАСАДА_ПРОФИЛИ',3)
    if profile_connections:
        from source_profile_connections import with_cad_style
        fp.STYLES=with_cad_style(fp.STYLES)


# A monolith-coloured fill that is not a wall of this level: an area (a hatched zone of a technical space) or a fill without
# the concrete hatch (an equipment base, a half-tone mark of a lower level). Its contour goes to its own QA layer and to
# Контроль_CAD.json, never to the monolith layer. data['monolith'] keeps the source fill (ownership checks).
MONOLITH_REVIEW_KEY='qa_monolith_review'
MONOLITH_REVIEW_STYLE=('Монолит: заливка без признаков стены — проверить',(235,90,0),'QA_МОНОЛИТ_НЕ_СТЕНА_ПРОВЕРИТЬ',30)


def unhatched_monolith_rows(rows,scale,sheet_hatch_length_mm,rule):
    """(rows, record): monolith-coloured source fills without the concrete hatch, on a sheet that does hatch its concrete.

    The density of a hatch in building millimetres depends on the sheet scale (its step is constant on paper), so a fill
    is compared with the median density of the large monolith fills of its own sheet (max_density_ratio of it). When the
    unhatched fills are not an exception (above max_share of the large fills by count or by area: columns drawn without
    the hatch beside hatched walls, a sheet that hatches only some of its concrete) it is the drawing convention, the
    rule is not applied and the record says so. Restored monolith (concrete hatch, column outlines) is not judged."""
    if not rule or sheet_hatch_length_mm<rule['min_sheet_hatch_length_mm']:return [],None
    large=[(row,shape(row['geometry']).area*scale*scale)for row in rows if row.get('concrete_hatch_density')is not None
           and not row.get('restored_from_concrete_hatch')and shape(row['geometry']).area*scale*scale>=rule['min_area_mm2']]
    if len(large)<rule['min_reference_fills']:return [],None
    densities=sorted(row['concrete_hatch_density']for row,_ in large);median=densities[len(densities)//2]
    found=[(row,area)for row,area in large if row['concrete_hatch_density']<rule['max_density_ratio']*median]
    if not found:return [],None
    record={'fills':len(found),'large_fills':len(large),'reference_density':median,
            'count_share':len(found)/len(large),'area_share':sum(a for _,a in found)/sum(a for _,a in large)}
    if max(record['count_share'],record['area_share'])>rule['max_share']:
        return [],{**record,'applied':False,'reason':'fills_without_hatch_are_the_drawing_convention_of_the_sheet'}
    return [row for row,_ in found],{**record,'applied':True}


def split_monolith_area_fills(polygons,scale,rule):
    """(walls, area_fills). An area fill is the part of a monolith polygon that survives a morphological opening by half of
    min_inscribed_square_mm (a square of that side fits) and is larger than min_area_mm2. Wall-like remainders of the
    same polygon stay monolith when they are at least min_wall_remainder_mm2; smaller scraps go with the area fill. The
    remainder is opened by half of min_remainder_width_mm first: the opening leaves needles of zero width along a slanted
    edge of the polygon (a nub at one corner joined to a nub at the other by an 8 m sliver); they go with the area fill."""
    if not rule:return list(polygons),[]
    walls=[];areas=[];radius=rule['min_inscribed_square_mm']/2/scale
    for polygon in polygons:
        core=mt.opening(polygon,radius)if polygon.area*scale*scale>rule['min_area_mm2']else None
        if core is None or core.is_empty or core.area*scale*scale<=rule['min_area_mm2']:
            walls.append(polygon);continue
        loose=polygon.difference(core);loose=mt.opening(loose,rule['min_remainder_width_mm']/2/scale).intersection(loose)
        rest=[part for part in fp.polygon_parts(loose)if part.area*scale*scale>=rule['min_wall_remainder_mm2']]
        walls+=rest
        areas+=fp.polygon_parts(polygon.difference(unary_union(rest))if rest else polygon)
    return walls,areas


def build_transfer_scene(data,delta):
    """Construct the actual configured pre-profile Scene used by export."""
    configure_transfer_styles()
    source_review_styles = {
        'technical_niche_review': ('Техническая ниша: исходные штрихи',(110,65,150),'QA_ТЕХНИЧЕСКАЯ_НИША',200),
        'source_wall_review': ('Стены: исходные штрихи для проверки',(0,115,120),'QA_СТЕНЫ_ИСХОДНЫЕ_ШТРИХИ',4),
    }
    fp.STYLES.update({key:style for key,style in source_review_styles.items() if data.get(key)})
    scene=arch.ArchitectureScene(data)
    from material_profiles import profile_for_data,acceptance_extras
    scale=(data.get('summary')or{}).get('mm_per_pdf_point')
    extras=acceptance_extras(profile_for_data(data))if scale else{};review=[]
    unhatched,unhatched_record=(unhatched_monolith_rows(data['monolith'],scale,data['summary'].get('concrete_hatch_length_mm',0.0),
                                                        extras.get('monolith_without_hatch'))if scale else([],None))
    if unhatched_record and not unhatched_record['applied']:data['summary']['monolith_without_hatch_not_applied']=unhatched_record
    polygons=scene.layers['monolith']['polygons']
    if unhatched:
        skip={id(row)for row in unhatched}
        polygons=fp.polygon_parts(unary_union([shape(row['geometry'])for row in data['monolith']if id(row)not in skip]))
        bare=unary_union([shape(row['geometry'])for row in unhatched]).difference(unary_union(polygons))
        review+=[('no_concrete_hatch',part)for part in fp.polygon_parts(bare)]
    walls,areas=split_monolith_area_fills(polygons,scale,extras.get('massive_monolith'))
    review+=[('area_fill',part)for part in areas]
    if review:
        parts=[part for _,part in review]
        fp.STYLES[MONOLITH_REVIEW_KEY]=MONOLITH_REVIEW_STYLE
        scene.layers['monolith'].update(polygons=walls,polygon_tree=STRtree(walls))
        scene.layers[MONOLITH_REVIEW_KEY]={'polygons':parts,'lines':[],'polygon_tree':STRtree(parts),'line_tree':STRtree([])}
        # The wall contours that outline only such a fill are not wall contours either; a contour shared with remaining
        # material (a wall beside the zone) stays.
        tolerance=.5/scale
        kept=unary_union([*walls,*scene.layers['masonry']['polygons'],*scene.layers['insulation']['polygons']]).boundary.buffer(tolerance)
        strip=unary_union([q.boundary for q in parts]).buffer(tolerance).difference(kept)
        lines=[g for line in scene.layers['walls']['lines']for g in get_parts(line.difference(strip))if g.geom_type=='LineString'and g.length>tolerance]
        scene.layers['walls'].update(lines=lines,line_tree=STRtree(lines))
        data['summary']['monolith_fills_for_review']=[{'reason':reason,'area_m2':round(q.area*scale*scale/1e6,3),
            'bounds_pdf_display_pt':[round(v,2)for v in q.bounds]}for reason,q in review]
    boundaries=[part for room in data['common_rooms']if room.get('topology_status')in('single_public_room_cell','source_supported_room_cell_requires_review')and room.get('geometry')
                for part in get_parts(shape(room['geometry']).boundary)if part.geom_type=='LineString']
    portals=[shape(q['geometry'])for q in delta['portals']['portals']]
    for key,lines in [('qa_rooms',boundaries),('qa_portals',portals)]:
        scene.layers[key]['lines']=scene.unique_lines(lines);scene.layers[key]['line_tree']=STRtree(scene.layers[key]['lines'])
    for key in source_review_styles:
        if key in scene.layers:
            lines=[__import__('shapely').geometry.LineString(q['points']) for q in data[key]]
            scene.layers[key]['lines']=lines;scene.layers[key]['line_tree']=STRtree(lines)
    lines=[__import__('shapely').geometry.LineString(q['points'])for key in('ground_floor_glazing_profiles','stepped_glazing_profiles','local_facade_glazing_profiles')for q in data.get(key,[])]
    scene.layers['qa_glazing']['lines']=scene.unique_lines(lines);scene.layers['qa_glazing']['line_tree']=STRtree(scene.layers['qa_glazing']['lines'])
    return scene


class EmptyCadGeometry(ValueError):
    pass


# Service shafts of a sheet whose material profile marks them by their own fill gray (data['shafts']): contours only,
# never a material. The layer is created only when the sheet has shafts. Label words go to XDATA.
SHAFT_LAYER='09_ШАХТЫ'
SHAFT_STYLE=('Шахты и каналы: контуры заливки',(120,125,140),SHAFT_LAYER,8)
SHAFT_LABEL_PREFIX='label='


def add_shaft_layer(doc,data,model,pdf_page):
    """Closed LWPOLYLINE per shaft fill part (holes as extra rings tagged `hole`) on SHAFT_LAYER; returns the number of shaft contours."""
    shafts=data.get('shafts')or[]
    if not shafts:return 0
    _,color,layer,aci=SHAFT_STYLE
    doc.layers.new(layer,dxfattribs={'color':aci,'true_color':(color[0]<<16)|(color[1]<<8)|color[2]})
    count=0
    for item in shafts:
        labels=[(1000,SHAFT_LABEL_PREFIX+word)for word in item.get('labels',[])]
        for polygon in fp.polygon_parts(shape(item['geometry'])):
            for role,ring in [('shafts',polygon.exterior),*[('hole',ring)for ring in polygon.interiors]]:
                entity=doc.modelspace().add_lwpolyline(fp.clean_cad_ring(model(ring.coords)),close=True,dxfattribs={'layer':layer})
                entity.set_xdata('AR_PLAN_PASS',[(1000,role),(1071,pdf_page),*labels]);count+=role=='shafts'
    return count


# Facade glazing bays found by window_pilot.find_bays (data['window_bays']): one closed rectangle per bay, bay length x thickness of the
# host wall, in the same mm frame as the walls. Bay id / length go to XDATA. A bay whose host thickness is unknown is not written.
WINDOW_LAYER='04_ОКНА'
WINDOW_STYLE=('Окна: пролёты остекления плана',(30,110,220),WINDOW_LAYER,5)
WINDOW_ROLE='window_bay'


def window_bay_rows(bays):
    """Serializable rows (pdf display pt) of the bays that can be written to the window layer, plus a warning per skipped bay."""
    rows=[];warnings=[]
    for bay in bays:
        thickness=bay.get('host_thickness_mm')
        if not thickness:
            warnings.append(f"Пролёт остекления {bay['id']}: толщина стены-хозяина не определена, окно в DXF не записано.")
            continue
        rows.append({'id':bay['id'],'side':bay['side'],'host_plane_pdf_pt':bay['host_plane_pdf_pt'],'length_mm':bay['length_mm'],
                     'host_thickness_mm':thickness,'interval_pdf_pt':[bay['support_before_pdf_pt'][1],bay['support_after_pdf_pt'][0]]})
    return rows,warnings


def window_rect_pdf_pt(row,scale):
    """Rectangle [x0,y0,x1,y1] (pdf display pt): along the facade between the supports, from the facade plane inward by the host thickness."""
    lo,hi=row['interval_pdf_pt'];plane=row['host_plane_pdf_pt'];depth=row['host_thickness_mm']/scale
    return {'left':[plane,lo,plane+depth,hi],'right':[plane-depth,lo,plane,hi],'top':[lo,plane,hi,plane+depth],'bottom':[lo,plane-depth,hi,plane]}[row['side']]


def add_window_layer(doc,data,model,pdf_page):
    """Closed LWPOLYLINE per glazing bay on WINDOW_LAYER; returns the number written. The layer is created only when there is one."""
    rows=data.get('window_bays')or[]
    if not rows:return 0
    scale=data['summary']['mm_per_pdf_point']
    _,color,layer,aci=WINDOW_STYLE
    doc.layers.new(layer,dxfattribs={'color':aci,'true_color':(color[0]<<16)|(color[1]<<8)|color[2]})
    for row in rows:
        x0,y0,x1,y1=window_rect_pdf_pt(row,scale)
        entity=doc.modelspace().add_lwpolyline(model([(x0,y0),(x1,y0),(x1,y1),(x0,y1)]),close=True,dxfattribs={'layer':layer})
        entity.set_xdata('AR_PLAN_PASS',[(1000,WINDOW_ROLE),(1071,pdf_page),(1000,'bay_id='+row['id']),(1000,f"length_mm={round(row['length_mm'])}")])
    return len(rows)


def marked_only_masonry(data,scale,is_marked,key='masonry'):
    """Part of the masonry made only of rows `is_marked` selects, minus everything else (PDF pt); None when there is none.

    The part touching or overlapping other masonry stays in the ordinary layers: a region merged into one white fill with a real
    wall cannot be told apart from it."""
    marked=[shape(row['geometry'])for row in data.get(key,[])if is_marked(row)]
    if not marked:return None
    plain=[shape(row['geometry'])for row in data.get(key,[])if not is_marked(row)]
    rest=unary_union(marked)
    if plain:rest=rest.difference(unary_union(plain).buffer(mt.AI_CLASS_JOIN_PT))
    parts=[part for part in fp.polygon_parts(rest)if part.area*scale*scale>=mt.AI_CLASS_MIN_AREA_MM2]
    return unary_union(parts)if parts else None


def class_only_masonry(data,scale):
    """Part of the masonry that only the operator's hatch class let in, minus everything else (PDF pt); None when there is none.

    Rows are marked `hint_class_only` by plan_layers."""
    return marked_only_masonry(data,scale,lambda row:bool(row.get('hint_class_only')))


def hint_wall_masonry(data,scale):
    """Part of the masonry that only the operator's missing_wall hint built (parallel source lines, no hatch); None when there is none.

    Rows carry `geometry_source == convert_hints.HINT_WALL_GEOMETRY_SOURCE`."""
    return marked_only_masonry(data,scale,lambda row:row.get('geometry_source')==convert_hints.HINT_WALL_GEOMETRY_SOURCE)


def class_insulation_only(data,scale):
    """Part of the insulation that the operator's `insulation` hatch class took (rows of plan_layers.CLASS_INSULATION_TEMPLATE_ID), minus
    the engine's own insulation (PDF pt); None when there is none. Goes to its own layer: only it may be re-read as masonry by the consumer."""
    return marked_only_masonry(data,scale,lambda row:row.get('template_id')==plan_layers.CLASS_INSULATION_TEMPLATE_ID,'insulation')


def write_marked_masonry(doc,geometry,model,pdf_page,style,role):
    """HATCH per polygon on the layer `style` (created only when there is one), XDATA role `role`; returns the number written."""
    _,color,layer,aci=style
    doc.layers.new(layer,dxfattribs={'color':aci,'true_color':(color[0]<<16)|(color[1]<<8)|color[2]})
    count=0
    for part in fp.polygon_parts(geometry):
        hatch=doc.modelspace().add_hatch(dxfattribs={'layer':layer})
        hatch.paths.add_polyline_path(fp.clean_cad_ring(model(part.exterior.coords)),is_closed=True,flags=1)
        for ring in part.interiors:hatch.paths.add_polyline_path(fp.clean_cad_ring(model(ring.coords)),is_closed=True,flags=0)
        hatch.set_xdata('AR_PLAN_PASS',[(1000,role),(1071,pdf_page)]);count+=1
    return count


def write_class_only_masonry(doc,geometry,model,pdf_page):
    """HATCH per polygon on the layer of class-only masonry (created only when there is one); returns the number written."""
    return write_marked_masonry(doc,geometry,model,pdf_page,mt.AI_CLASS_STYLE,'masonry_ai_class')


def write_class_insulation(doc,geometry,model,pdf_page):
    """HATCH per polygon on the insulation layer of the operator's class (created only when there is one); returns the number written."""
    return write_marked_masonry(doc,geometry,model,pdf_page,mt.INSULATION_CLASS_STYLE,'insulation_ai_class')


def write_class_glazing(doc,data,model,pdf_page):
    """HATCH per polygon on the glazing layer of the operator's class (created only when there is one); returns the number written."""
    rows=data.get('glazing_class')or[]
    if not rows:return 0
    geometry=unary_union([shape(row['geometry'])for row in rows])
    if geometry.is_empty:return 0
    return write_marked_masonry(doc,geometry,model,pdf_page,mt.GLAZING_CLASS_STYLE,'glazing_ai_class')


def cad_export(data,scene,folder,*,require_geometry=False):
    """A fresh semantic DXF; no native-CAD underlay is read."""
    doc=p.ezdxf.new('R2018');doc.units=4;doc.appids.new('AR_PLAN_PASS')
    summary=data['summary'];scale=summary['mm_per_pdf_point'];crop=summary['crop_pdf_display_pt']
    origin=summary.get('cad_origin_pdf_display_pt',[crop[0],crop[3]])
    model=lambda pts:[((x-origin[0])*scale,(origin[1]-y)*scale)for x,y in pts]
    counts={};masonry_report=None
    for _,color,layer,aci in mt.CLASS_STYLES.values():
        doc.layers.new(layer,dxfattribs={'color':aci,'true_color':(color[0]<<16)|(color[1]<<8)|color[2]})
    for key,(_,color,layer,aci)in fp.STYLES.items():
        if key=='masonry':_,color,layer,aci=mt.HATCH_STROKES_STYLE
        layer=mt.cad_layer_name(layer)
        doc.layers.new(layer,dxfattribs={'color':aci,'true_color':(color[0]<<16)|(color[1]<<8)|color[2]})
        if key in('doors','gates','closures'):
            blocks=data['door_assemblies']if key=='doors'else data.get('gate_assemblies'if key=='gates'else'closure_assemblies',[])
            counts[key]=len(add_cad_door_blocks(doc,blocks,layer,model));continue
        count=0
        polygons=scene.layers[key]['polygons'];lines=scene.layers[key]['lines'];insulation_only=None
        if key=='insulation':
            # The part the operator's class took goes to its own layer (with its hatch lines); the engine's own insulation stays here.
            insulation_only=class_insulation_only(data,scale)
            if insulation_only is not None:
                polygons=[part for geometry in polygons for part in fp.polygon_parts(geometry.difference(insulation_only))]
                zone=insulation_only.buffer(mt.AI_CLASS_JOIN_PT)
                class_lines=[line for line in lines if zone.covers(line)];lines=[line for line in lines if not zone.covers(line)]
        if key=='masonry':
            # Masonry polygons are merged: thickness is taken locally, classes go to their own layers.
            class_only=class_only_masonry(data,scale);hint_only=hint_wall_masonry(data,scale)
            separate=[geometry for geometry in(class_only,hint_only)if geometry is not None]
            if separate:
                cut=unary_union(separate)
                polygons=[part for geometry in polygons for part in fp.polygon_parts(geometry.difference(cut))]
            parts=[Polygon(model(part.exterior.coords),[model(ring.coords)for ring in part.interiors])
                   for geometry in polygons for part in fp.polygon_parts(geometry)]
            by_class,source_area=mt.split_masonry(parts)
            masonry_report=mt.thickness_report(by_class,source_area)
            for name in mt.CLASSES:
                class_layer=mt.CLASS_STYLES[name][2]
                for polygon in by_class[name]:
                    hatch=doc.modelspace().add_hatch(dxfattribs={'layer':class_layer})
                    hatch.paths.add_polyline_path(fp.clean_cad_ring(list(polygon.exterior.coords)),is_closed=True,flags=1)
                    for ring in polygon.interiors:hatch.paths.add_polyline_path(fp.clean_cad_ring(list(ring.coords)),is_closed=True,flags=0)
                    hatch.set_xdata('AR_PLAN_PASS',[(1000,key),(1071,summary['pdf_page'])]);count+=1
            if class_only is not None:counts['masonry_ai_class']=write_class_only_masonry(doc,class_only,model,summary['pdf_page'])
            if hint_only is not None:counts['masonry_hint_wall']=write_marked_masonry(doc,hint_only,model,summary['pdf_page'],mt.HINT_WALL_STYLE,'masonry_hint_wall')
            polygons=[]
        for geometry in polygons:
            for polygon in fp.polygon_parts(geometry):
                if key in('qa',MONOLITH_REVIEW_KEY):
                    rings=[polygon.exterior,*polygon.interiors]
                    for ring in rings:doc.modelspace().add_lwpolyline(model(ring.coords),close=True,dxfattribs={'layer':layer});count+=1
                    continue
                hatch=doc.modelspace().add_hatch(dxfattribs={'layer':layer})
                hatch.paths.add_polyline_path(fp.clean_cad_ring(model(polygon.exterior.coords)),is_closed=True,flags=1)
                for ring in polygon.interiors:hatch.paths.add_polyline_path(fp.clean_cad_ring(model(ring.coords)),is_closed=True,flags=0)
                hatch.set_xdata('AR_PLAN_PASS',[(1000,key),(1071,summary['pdf_page'])]);count+=1
        for line in lines:
            doc.modelspace().add_lwpolyline(model(line.coords),dxfattribs={'layer':layer});count+=1
        counts[key]=count
        if insulation_only is not None:
            counts['insulation_ai_class']=write_class_insulation(doc,insulation_only,model,summary['pdf_page'])
            for line in class_lines:doc.modelspace().add_lwpolyline(model(line.coords),dxfattribs={'layer':mt.INSULATION_CLASS_STYLE[2]})
    shafts=add_shaft_layer(doc,data,model,summary['pdf_page'])
    if shafts:counts['shafts']=shafts
    windows=add_window_layer(doc,data,model,summary['pdf_page'])
    if windows:counts['window_bays']=windows
    glazing=write_class_glazing(doc,data,model,summary['pdf_page'])
    if glazing:counts['glazing_ai_class']=glazing
    if require_geometry and not len(doc.modelspace()):
        raise EmptyCadGeometry('Не найдена геометрия для DXF')
    doc.ezdxf_metadata()['SOURCE_SHA256']=summary['source_sha256']
    doc.ezdxf_metadata()['DATASET_ID']=summary['dataset_id']
    doc.ezdxf_metadata()['STATUS']='TRANSFER VALIDATION; UNREVIEWED; NO QUANTITY RELEASE'
    if doc.audit().errors:raise RuntimeError('DXF audit failed')
    target=folder/'План_кандидаты.dxf';doc.saveas(target)
    reopened=p.ezdxf.readfile(target)
    inserts=list(reopened.modelspace().query('INSERT'))
    expected_doors={'AR_'+q['id']for q in data['door_assemblies']};expected_gates={'AR_'+q['id']for q in data.get('gate_assemblies',[])}
    expected_closures={'AR_'+q['id']for q in data.get('closure_assemblies',[])}
    expected=expected_doors|expected_gates|expected_closures
    if {q.dxf.name for q in inserts}!=expected or len(inserts)!=len(expected):raise RuntimeError('Door INSERT ownership changed')
    errors=len(reopened.audit().errors)
    if errors:raise RuntimeError('Reopened DXF audit failed')
    return {'file':target.name,'sha256':p.digest(target),'audit_errors':errors,'door_block_inserts':len(expected_doors),'gate_block_inserts':len(expected_gates),
            'source_closure_system_inserts':len(expected_closures),
            'one_insert_per_door_block':True,'units':'mm','origin_pdf_display_pt':origin,'layers':counts,'dwg_exported':False,'quantity_release_allowed':False,
            **({'masonry_by_thickness':masonry_report}if masonry_report else{}),
            **({'monolith_from_concrete_hatch':[{'source_hatch_paths':q['source_hatch_paths'],'area_m2':round(q['area_mm2']/1e6,3),
                'effective_width_mm':round(q['effective_width_mm'],1),'density_ratio':round(q['density_ratio'],2),
                'bbox_mm':[round(v,1)for v in(*model([q['bounds_pdf_display_pt'][0::3]])[0],*model([q['bounds_pdf_display_pt'][2:0:-1]])[0])]}
                for q in summary['monolith_from_concrete_hatch']]}if summary.get('monolith_from_concrete_hatch')else{}),
            **({'monolith_without_hatch_not_applied':summary['monolith_without_hatch_not_applied']}if summary.get('monolith_without_hatch_not_applied')else{}),
            **({'restored_split_columns':[{'source_path':q['source_path'],'sides_mm':q['sides_mm'],
                'bbox_mm':[round(v,1)for v in(*model([shape(q['geometry']).bounds[0::3]])[0],*model([shape(q['geometry']).bounds[2:0:-1]])[0])]}
                for q in summary['restored_split_columns']]}if summary.get('restored_split_columns')else{}),
            **({'monolith_fills_for_review':[{'reason':q['reason'],'area_m2':q['area_m2'],'layer':MONOLITH_REVIEW_STYLE[2],
                'bbox_mm':[round(v,1)for v in(*model([q['bounds_pdf_display_pt'][0::3]])[0],*model([q['bounds_pdf_display_pt'][2:0:-1]])[0])]}
                for q in summary['monolith_fills_for_review']]}if summary.get('monolith_fills_for_review')else{})}


CSS='''*{box-sizing:border-box}body{margin:0;background:#f0f4f7;color:#172d3c;font:16px/1.55 "Segoe UI",sans-serif}main{max-width:1160px;margin:32px auto;padding:0 22px}h1{font-size:32px;line-height:1.2}h2{font-size:22px}section,.card{background:white;border:1px solid #dbe4ea;border-radius:16px;padding:24px;margin:20px 0}a{color:#006e79;overflow-wrap:anywhere}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px 9px;border-bottom:1px solid #e1e8ed}small,.muted{color:#596d7c}.scroll{overflow:auto}img{display:block;width:100%;height:auto;margin-top:14px}details{margin:16px 0}summary{cursor:pointer;font-weight:600}.pill{display:inline-block;background:#fff1cf;color:#815500;border-radius:99px;padding:4px 12px}.steps{display:flex;gap:6px;flex-wrap:wrap}.steps span{padding:5px 10px;border-radius:6px;background:#e9f2f0}.error{color:#aa2733}code{overflow-wrap:anywhere}button{padding:9px 14px;border:1px solid #abc1c7;border-radius:7px;background:white;cursor:pointer}@media(max-width:620px){main{margin:18px auto;padding:0 12px}section,.card{padding:16px}h1{font-size:26px}td,th{padding:8px}}'''


def html_doc(title,body):
    return f'<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}[hidden]{{display:none!important}}main{{overflow-wrap:anywhere}}</style><main>{body}</main></html>'


def view_report(folder,job,data,checks,cad,viewer):
    s=data['summary'];e=html.escape
    counts=[('Монолит: заливки',len(data['monolith'])),('Кладка / перегородки: фрагменты',len(data['masonry'])),
            ('Утеплитель: участки',len(data['insulation'])),('Облицовка: кандидаты',len(data['cladding'])),
            ('Дверные блоки',len(data['door_assemblies'])),('Створки дверей',len(data['doors'])),
            ('Ворота: блоки-кандидаты',len(data.get('gate_assemblies',[]))),('Помещения МОП по тексту',len(data['common_rooms']))]
    if data.get('closure_assemblies'):
        counts.append(('Исходные системы ворот / штор: тип проверить',len(data['closure_assemblies'])))
    if data.get('ground_floor_glazing_assemblies'):
        counts +=[('Остекление: группы с наружной и внутренней стороной',sum(q['facade_context']=='facade_two_sided'for q in data['ground_floor_glazing_assemblies'])),
            ('Входные двери: кандидаты',len(data.get('entrance_review_candidates',[])))]
    rows=''.join(f'<tr><td>{label}</td><td>{value}</td></tr>'for label,value in counts)
    issues=''.join(f'<li>{e(q)}</li>'for q in job['issues'])
    events=''.join(f'<tr><td>{e(q["title"])}</td><td>{e(STATE_LABELS.get(q["status"],q["status"]))}</td><td>{q.get("elapsed_seconds",0):.1f} с</td></tr>'for q in job['stages'])
    legend=' · '.join(f'<span style="color:rgb{color}">{e(name)}</span>'for name,color,_,_ in fp.STYLES.values())
    body=f'''<p><a href="../Проверка_переноса.html">← Все планы прогона</a></p><h1>PDF {s['pdf_page']} · вид {job['view']}</h1><p>{e(job['title'])}</p><p class="pill">Черновик для проверки</p>
    <section><h2>Результат переноса</h2><p>Геометрия получена заново из этого PDF. Пилотные координаты, исправления и принятые узлы не переносились. Количество фрагментов не равно количеству строительных изделий.</p><table>{rows}</table><p><b>Масштаб:</b> {s['mm_per_pdf_point']:.8f} мм/точку PDF · {e(STATE_LABELS.get(job['scale_status'],job['scale_status']))}. Контролей подбора / независимой проверки: {job['scale_fit']} / {job['scale_holdout']}.</p><ul>{issues}</ul><p><a href="План_кандидаты.dxf">DXF со слоями</a> · <a href="Дверные_блоки.csv">Дверные блоки CSV</a> · <a href="Контроль.json">Протокол контроля</a> · <a href="Масштаб.json">Доказательства масштаба</a> · <a href="Геометрия.json.gz">Геометрия и происхождение</a></p></section>
    <section><h2>Порядок обработки этого вида</h2><div class="scroll"><table><tr><th>Этап</th><th>Статус</th><th>Время</th></tr>{events}</table></div><p>Техническое завершение прогона не является приёмкой геометрии. Материалы, высоты и марки дверей проверяются отдельно; отделка и ведомости объёмов приостановлены.</p></section>
    {viewer}
    <section><h2>Что проверено автоматически</h2><p>Пропуски заливок монолита: {len(checks['fills']['missing_monolith_source_paths'])}; нераспределённые штрихованные белые области: {len(checks['fills']['unassigned_hatched_white_fills'])}; незамкнутые проёмы: {checks['incomplete_opening_voids']}; ошибок DXF: {cad['audit_errors']}. Проверка полноты всех архитектурных систем ещё не завершена.</p><p class="muted">Набор {s['dataset_id']} · SHA PDF {s['source_sha256']}</p></section>
'''
    if data.get('gate_assemblies'):
        body=body.replace('<a href="Дверные_блоки.csv">Дверные блоки CSV</a>', '<a href="Дверные_блоки.csv">Дверные блоки CSV</a> · <a href="Ворота.csv">Ворота CSV</a>')
        body=body.replace('<h2>Что проверено автоматически</h2>',f'<h2>Что проверено автоматически</h2><p>Ворота выделены отдельным слоем; каждый блок объединяет две исходные створки. Полных контуров строительного проёма: {sum(q["opening"]["geometry"]is not None for q in data["gate_assemblies"])} из {len(data["gate_assemblies"])}. Неподтверждённые коробки и проёмы не достраивались.</p>')
    if checks.get('frame_aperture_contours_only'):
        body=body.replace('<h2>Что проверено автоматически</h2>',f'<h2>Что проверено автоматически</h2><p>Контуров по граням стены: {checks.get("structural_opening_contours",0)}; контуров только между исходными профилями коробки: {checks["frame_aperture_contours_only"]}. Для второй группы ширина строительного проёма и толщина стены остаются неподтверждёнными.</p>')
    (folder/'Проверка.html').write_text(html_doc('Проверка переноса архитектуры',body),encoding='utf-8')


def save_run(run,root):
    if '_worker_page'in run:
        p.write_json(root/f'Состояние_PDF_{run["_worker_page"]:03}.json',{'pdf_page':run['_worker_page'],'jobs':run['jobs'],'updated_at':now()})
        return
    p.write_json(root/'Прогон.json',run)
    from review_navigation import review_target
    display_jobs=[]
    rows=''
    for q in run['jobs']:
        ready=review_target(p.ROOT,root,q,run['run_id'])
        display_jobs.append({**q,'review_target':ready})
        if ready:
            target=Path(os.path.relpath(p.ROOT/ready['project_relative_path'],root)).as_posix()
            note=('Предыдущий завершённый · 'if ready['previous_completed']else'Результат · ')+ready['review_run_id']+' · dataset '+ready['dataset_id']
            link=f'<a href="{html.escape(target)}">Открыть</a><small> · {html.escape(note)}</small>'
        else:link=html.escape(q.get('current_stage','Ожидает завершённый результат'))
        rows+=f'<tr><td>PDF {q["pdf_page"]} · {q["view"]}</td><td>{html.escape(q["title"])}</td><td>{html.escape(STATE_LABELS.get(q["status"],q["status"]))}</td><td>{q.get("door_blocks","—")}</td><td>{q.get("gate_blocks",0)}</td><td>{link}</td></tr>'
    body=f'''<p><a href="../../Пайплайн_проекта.html">← Пайплайн проекта</a></p><h1>Проверка переноса архитектуры</h1><p>Прогон {run['run_id']} · {html.escape(STATE_LABELS.get(run['status'],run['status']))}</p><p>Выборочная проверка на других планах. Каждый вид заново прочитан из PDF; ранее принятые узлы пилота не означают приёмку этих результатов.</p><section><div class="scroll"><table><tr><th>Вид</th><th>План</th><th>Статус</th><th>Блоки дверей</th><th>Результат</th></tr>{rows}</table></div><p><a href="Прогон.json">Журнал этапов и статусов JSON</a></p></section><p>Статусы в журнале обновляются при выполнении этапов. Для просмотра изменений обновите страницу. Отделка и выпуск объёмов приостановлены.</p>'''
    if run.get('full_corpus_run'):
        body=body.replace('<th>Блоки дверей</th><th>Результат</th>','<th>Блоки дверей</th><th>Ворота</th><th>Результат</th>')
        body=body.replace('Выборочная проверка на других планах.',f'Контрольный прогон всех {len(run["pdf_pages"])} выбранных листов планов.')
    if run.get('computed_pdf_pages'):
        body=body.replace(f'Контрольный прогон всех {len(run["pdf_pages"])} выбранных листов планов.',
            f'Повторная обработка {len(run["computed_pdf_pages"])} листов после {html.escape(run.get("retry_reason_label","подтверждения масштаба по размерам PDF"))}. Остальные результаты сохранены без пересчёта.')
    (root/'Проверка_переноса.html').write_text(html_doc('Проверка других планов',body),encoding='utf-8')
    latest={'run_id':run['run_id'],'status':run['status'],'report':str((root/'Проверка_переноса.html').relative_to(p.ROOT).as_posix()),
            'pdf_pages':run['pdf_pages'],'jobs':display_jobs,'updated_at':now(),
            'started_at':run.get('started_at'),'completed_at':run.get('completed_at'),
            'scope_label':run.get('scope_label'),
            'full_corpus_run':run.get('full_corpus_run',False),'progress':run.get('progress')}
    for key in('summary_report','scale_confirmation_report','quality_report','publication_status','blocking_checks'):
        if run.get(key):latest[key]=run[key]
    target=p.ROOT/run.get('latest_folder',OUT.name);target.mkdir(exist_ok=True)
    p.write_json(target/'Последний_прогон.json',latest)
    live=p.ROOT/'Данные_пайплайна.js'
    try:p.atomic_text(live,'window.PROJECT_RUN='+json.dumps(latest,ensure_ascii=False).replace('</','<\\/')+';')
    except PermissionError:
        # A browser's temporary Windows file lock must not abort recognition
        # or keep the parent waiting on the whole worker pool after an UI error.
        p.write_json(root/'Предупреждение_обновления_статуса.json',{'at':now(),'retry_on_next_event':True,
            'reason':'Live JS file is temporarily locked by a reader; worker event files remain authoritative.'})


def run_view(page,drawings,record,region,view,run,root):
    fixed=run.get('source_view_inputs',{}).get(f'{record["pdf_page"]}:{view}')
    if fixed and fixed['source_sha256']!=run['source_sha256']:raise RuntimeError('Fixed view inputs belong to another source PDF')
    folder=root/f'PDF_{record["pdf_page"]:03}_Вид_{view:02}';folder.mkdir()
    job={'pdf_page':record['pdf_page'],'view':view,'title':record['title'],'folder':folder.name,
         'status':'running','final_report_ready':False,'stages':[],'issues':['Область плана выделена автоматически и требует проверки полноты.','Материалы, марки и высоты дверей не подтверждены; объёмы не выпускаются.']}
    run['jobs'].append(job)
    progress_clock=[0]
    def subprogress(title,completed,total):
        tick=time.monotonic()
        if tick-progress_clock[0]<1 and completed!=total:return
        progress_clock[0]=tick
        job['current_stage']=f'{title}: {completed} / {total}'
        if job['stages']:job['stages'][-1].update(detail=job['current_stage'],completed_items=completed,total_items=total)
        save_run(run,root)
    @contextlib.contextmanager
    def stage(key):
        label=dict(STAGES)[key];started=time.monotonic()
        q={'key':key,'title':label,'status':'running','started_at':now()};job['stages'].append(q)
        job['current_stage']=label;save_run(run,root);print(f'PDF {job["pdf_page"]}/{view}: {label}',flush=True)
        try:yield q
        except Exception:
            q.update(status='error',elapsed_seconds=round(time.monotonic()-started,3),ended_at=now());raise
        else:
            q.update(status=q['status']if q['status']!='running'else'done',elapsed_seconds=round(time.monotonic()-started,3),ended_at=now())
            save_run(run,root)
    try:
        with stage('source'):
            if run['source_sha256']!=p.digest(p.source()):raise RuntimeError('PDF changed during run')
            review_scope=run.get('upload_review_scopes',{}).get(f'{job["pdf_page"]}:{view}')
            if review_scope:
                from upload_source_review import load_feedback
                feedback_path=(p.ROOT/review_scope['path']).resolve()
                if not feedback_path.is_relative_to(p.ROOT/'Отзывы_пользователя'):
                    raise ValueError('Invalid upload review path')
                job['initial_review']=load_feedback(feedback_path,review_scope['sha256'],run,job['pdf_page'],view)
        with stage('regions')as q:
            q['status']='done'if region.get('input_fixed_to_baseline')else'needs_review';job['source_region']=region
            if region.get('input_fixed_to_baseline'):job['issues'][0]='Воспроизведена область контрольной версии, привязанная к SHA этого PDF.'
        with stage('scale')as q:
            context_crop=p.fitz.Rect(region['crop'])
            scale_crop=p.fitz.Rect(region.get('scale_crop',region['crop']))
            scale_spans=sv.native_spans(page,scale_crop)
            scale_hint=fixed['mm_per_pdf_point']if fixed else region.get('validated_scale')
            approval=run.get('upload_scale_exclusion',{})
            exception=approval.get('views',{}).get(f'{job["pdf_page"]}:{view}')
            if exception:
                report=sv.analyze_approved_exclusion(page,drawings,scale_crop,scale_spans,record['scale_labels'],
                    scale_hint,exception,approval['receipt_sha256'])
            else:
                report=sv.analyze(page,drawings,scale_crop,scale_spans,record['scale_labels'],scale_hint,full_sheet='scale_crop' not in region)
            report['source_context_crop_pdf_display_pt']=list(scale_crop)
            report.update(source_sha256=run['source_sha256'],pdf_page=record['pdf_page'],view=view,
                          scale_rules_sha256=p.digest(CODE/'scale_validation.py'),
                          coordinate_source='native_pdf_vector_strokes_and_native_text_quads')
            scale,basis,status=choose_scale(report,record['scale_labels'])
            if not exception:
                # Scale cascade (ADR-0057): the dimension chains stay first; the axis grid is the second source.
                try:grid=axis_scale.read_axis_grid(page,drawings,scale_crop,record['scale_labels'],panel='scale_crop' in region)
                except Exception as error:
                    grid={'rules_revision':axis_scale.AXIS_RULES_REVISION,'source':'axis_grid','accepted':False,
                        'reason':f'axis_grid_error: {type(error).__name__}','mm_per_pdf_point':None}
                grid['rules_sha256']=p.digest(CODE/'axis_scale.py')
                # Only the plain automatic branch takes the grid as a source; with an operator calibration, a fixed source
                # view or a baseline view the block is information.
                merge=not(fixed or region.get('input_fixed_to_baseline')or run.get('operator_scales',{}).get(record['pdf_page']))
                scale,basis,status=axis_scale.apply_to_report(report,grid,(scale,basis,status),merge)
            if not run.get('operator_scales',{}).get(record['pdf_page']):report['source']='axis_grid'if basis=='axis_grid'else'dimension_chains'
            p.write_json(folder/'Масштаб.json',report)
            if region.get('input_fixed_to_baseline')and report.get('existing_cad_scale_validated'):
                scale=region['validated_scale'];basis='reference_source_scale_revalidated_by_dimensions';status='dimension_checks_passed'
            if fixed:
                # A recognition-template retry must not silently rescale the
                # source view or move its region. Unresolved original scale
                # checks remain visible; a previous certificate is not approval.
                scale=fixed['mm_per_pdf_point'];status='dimension_checks_passed'if report.get('existing_cad_scale_validated')else'needs_review'
                basis='same_source_view_scale_revalidated'if status=='dimension_checks_passed'else'same_source_view_scale_retained_requires_review'
                report.update(scale_used_for_geometry=scale,fixed_source_scale_certificate_sha256=fixed['scale_certificate_sha256'],
                    fixed_source_view_scale_status=status)
                p.write_json(folder/'Масштаб.json',report)
            if run.get('require_dimension_verified_scale')and report['status']!='dimension_checks_passed':
                scale=None;basis='independent_pdf_dimension_confirmation_required';status='needs_review'
            operator=run.get('operator_scales',{}).get(record['pdf_page'])
            if operator:
                # The human-set scale is the view scale; dimension chains (computed above, unchanged) only verify it.
                chain_scale=report.get('mm_per_pdf_point_fitted')if basis=='dimension_chains'else None
                calibration=sv.operator_calibration(operator['mm_per_pt'],operator['calibration_id'],chain_scale)
                report.update(dimension_status=report['status'],scale_used_for_geometry=operator['mm_per_pt'],
                    operator_scale_denominator=operator['mm_per_pt']*72/25.4,**calibration)
                p.write_json(folder/'Масштаб.json',report)
                status='dimension_checks_passed'if calibration['status']=='passed'else calibration['status'];basis='operator_calibration'
                scale=None if status=='failed'else operator['mm_per_pt']
                job.update(scale_source='operator_calibration',scale_reason=calibration['reason'])
            job.update(scale_status=status,scale_basis=basis,scale_fit=report.get('fit_controls',0),scale_holdout=report.get('heldout_controls',0))
            q['status']='done'if status=='dimension_checks_passed'else'needs_review'
            if scale is None:
                rejected=status=='failed'
                job.update(status='needs_review',current_stage=job['scale_reason']if rejected else'Требуется масштаб',diagnostic_report=True)
                job['issues'].append(job['scale_reason']+' Распознавание в миллиметрах не запускалось.'if rejected else'Масштаб не определён. Распознавание в миллиметрах не запускалось.')
                source,_=fp.source_image(page,p.fitz.Rect(region['crop']),1200);source.save(folder/'Исходник.png')
                message=html.escape(job['scale_reason'])+' Метрическое распознавание и CAD не выполнялись.'if rejected else'Движок пока не подтвердил масштаб по независимым размерным привязкам. Метрическое распознавание и CAD не выполнялись; масштаб другого плана не подставлялся.'
                (folder/'Проверка.html').write_text(html_doc('Нужен масштаб',f'<p><a href="../Проверка_переноса.html">← Прогон</a></p><h1>PDF {job["pdf_page"]} · вид {view}</h1><p>{message}</p><p><a href="Масштаб.json">Проверки масштаба</a></p><img loading="eager" src="Исходник.png" alt="Исходный вид для проверки масштаба">'),encoding='utf-8')
                return job
            if status!='dimension_checks_passed':job['issues'].append('Масштаб требует проверки; размеры в DXF предварительные. Основание: '+basis+'.')
        # With fixed inputs too: their crop stays the main one, but the core and the context are those of the first run.
        region=grown_region(region,report.get('axis_grid'),page,drawings,scale,record['scale_labels'])
        job['source_region']=region;context_crop=p.fitz.Rect(region['crop'])
        crop=fixed['analysis_crop']if fixed else region.get('analysis_crop')or analysis_region(region['core'],region['crop'],scale)
        context={'pdf_page':record['pdf_page'],'printed_sheet':record.get('printed_sheet'),'crop_pdf_display_pt':crop,
                 'calibration':{'mm_per_pdf_point':scale,'status':status},'cladding_reference_color':REFERENCE_COLOR,'plan_title':record['title']}
        hint_state=None
        if run.get('operator_convert_hints',{}).get('page')==record['pdf_page']:
            import convert_hints
            hint_state=convert_hints.new_state(run['operator_convert_hints'],crop)
            context.update(convert_hints=run['operator_convert_hints'],convert_hints_state=hint_state)
        with stage('geometry'),recognition_only(),report_to(subprogress):
            from source_profile_connections import prepare_from_pdf,review_enabled
            profile_connections=prepare_from_pdf(page,crop,scale=scale,scale_status=status,
                source_sha256=run['source_sha256'],source_view=view,
                enabled=review_enabled(run.get('source_profile_connection_review',False),
                    (fixed if fixed is not None else region).get('source_profile_connection_review',False)))
            bays,warnings=fresh_bays(page,drawings,region['core'],context_crop,scale);job['issues']+=warnings
            data=plan_layers.analyze(False,view_context=context,window_bays=bays,persist=False)
        # Статистика оформления страницы (подписи штриховок и заливок) — отдельный файл, раньше сцены и DXF.
        hatch_statistics=context.pop('hatch_signatures',None)
        if hatch_statistics is not None:p.write_json(folder/'hatch_signatures.json',{**hatch_statistics,'view':view})
        with gzip.open(folder/'Промежуточная_геометрия.json.gz','wt',encoding='utf-8')as stream:json.dump(data,stream,ensure_ascii=False,separators=(',',':'))
        raster_check=None
        if data['summary'].get('source_fill_clip_corrections'):
            from source_render_validation import monolith_mask_metrics
            raster_check=monolith_mask_metrics(page,data)
            if raster_check['large_unprinted_material_regions_detected']:
                raise RuntimeError('Material geometry covers large white regions in the source PDF render')
        strokes=source_strokes(page,crop)
        from parking_review import write_preview
        data['summary'].update(engine_manifest_sha256=run['engine_manifest_sha256'],source_view=view)
        write_preview(folder,data,job,page,strokes)
        from review_annotations import attach as attach_error_review
        attach_error_review(folder,job,data['summary'])
        job.update(recognized_door_leaves=len(data['doors']),preview_report=folder.name+'/Предварительно.html')
        save_run(run,root)
        with stage('assemblies'),recognition_only(),report_to(subprogress):
            spans=p.native_spans(page,page.rect)
            data=arch.recognize_architecture(data,strokes,spans,bays)
            data.setdefault('facade_review_candidates',[])
            if 1 in record.get('floors',[]):
                from ground_floor_glazing import enrich as enrich_ground_glazing
                data=enrich_ground_glazing(data,strokes)
            from ground_floor_glazing import enrich_stepped
            data=enrich_stepped(data,strokes)
            pdf_context=PDFContext(strokes,spans,scale);data,delta=apply_topology(data,pdf_context)
            # Rebuild blocks after topology updates so their opening geometry
            # is exactly the geometry in the exported frame table.
            from door_assemblies import build_door_assemblies
            data['door_assemblies']=build_door_assemblies(data)
            from source_native_swing import enrich_from_page
            native_swing_enabled=run.get('view_capabilities',{}).get(f"{record['pdf_page']}:{view}",{}).get('whole_native_swing_review',False)
            data=enrich_from_page(data,page,drawings,record['title'],data['summary']['source_sha256'],view,enabled=native_swing_enabled)
        with stage('checks'),recognition_only():
            from material_profiles import profile_for_data
            fills,hatches,errors=audit.source_inventory(page,drawings,p.fitz.Rect(crop),scale,profile_for_data(data))
            fill_check=audit.fill_coverage(data,fills,hatches)
            arc_check=audit.door_arc_coverage(page,drawings,data)
            parts=[(q['source_path'],q['part'])for q in data['door_lines']]
            checks={'fills':fill_check,'doors':arc_check,'source_fill_errors':errors,
                'door_source_parts_unique':len(parts)==len(set(parts)),
                'incomplete_opening_voids':sum(q['opening']['geometry']is None for q in data['door_assemblies']),
                'region_approved':False,'material_assignments_reviewed':False,
                'native_cad_read_during_recognition':False,'pilot_geometry_read_during_recognition':False,
                'finish_detector_called':False,'quantity_release_allowed':False}
            checks['structural_opening_contours']=sum(q['opening']['status']=='two_pdf_jamb_faces'for q in data['door_assemblies'])
            checks['frame_aperture_contours_only']=sum(q['opening']['status']=='two_source_frame_faces_without_structural_jamb_confirmation'for q in data['door_assemblies'])
            checks['source_winding_reconstructed_fill_paths']=data['summary'].get('source_winding_reconstructed_fill_paths',[])
            checks['native_pdf_clipping_applied']=data['summary'].get('native_pdf_clipping_applied',False)
            checks['unfilled_partition_strips']=data['summary'].get('source_wall_cell_variant',{}).get('unfilled_partition_strips')
            checks['source_fill_clip_corrections']=data['summary'].get('source_fill_clip_corrections',[])
            if checks['source_fill_clip_corrections']:
                checks['source_render_material_mask']=raster_check
            degenerate=data['summary'].get('degenerate_source_geometry',[]);checks['degenerate_source_geometry']=degenerate
            if degenerate:
                skipped=sum(q['action'].endswith('_no_area')for q in degenerate)
                job['issues'].append(f'Вырожденная исходная геометрия (линии и точки нулевой площади после обрезки и вычитания): {len(degenerate)}, '
                    f'из них без площади и пропущено: {skipped}. Площади не достраивались; перечень — в checks.json.')
            from room_schedule import diagnostics as room_schedule_diagnostics
            checks['rooms']=room_schedule_diagnostics(data,spans)
            if checks['rooms']['missing_plan_labels']:
                job['issues'].append(f"Строк МОП без марки в области плана: {checks['rooms']['missing_plan_labels']}. Положение не выдумывалось.")
            if checks['rooms']['boundaries_requiring_review']:
                job['issues'].append(f"Строк МОП без подтверждённой отдельной границы и сверки площади: {checks['rooms']['boundaries_requiring_review']}.")
            if data['summary'].get('thin_face_pen_without_samples'):
                checks['thin_face_pen_without_samples']=data['summary']['thin_face_pen_without_samples']
                job['issues'].append('В профиле оформления есть перо тонких граней (masonry_face_min_pen_pt), но нет образцов рисунка кладки '
                    '(masonry_hatch_samples): стены с тонкими гранями не прочитаны, они на проверке. Снимите профиль заново.')
            if not data['masonry']:
                job['issues'].append('Текущий шаблон кладки не дал совпадений. Это не подтверждает отсутствие стен: графические обозначения этого вида требуют отдельного разбора.')
            if not data['door_assemblies']:
                job['issues'].append('Текущие шаблоны дверей не дали блоков. Наличие и графику дверей этого вида нужно проверить отдельно.')
            if not data['common_rooms']:
                job['issues'].append('Помещения МОП не связаны с экспликацией текущим шаблоном идентификаторов; границы не подтверждены.')
            if errors:
                job['issues'].append(f'Некорректные исходные контуры PDF: {len(errors)}. Они сохранены в протоколе и не превращены в выдуманные поверхности.')
                checks['all_source_fills_valid']=False
            else:checks['all_source_fills_valid']=True
            if not checks['door_source_parts_unique']or fill_check['missing_monolith_source_paths']:
                raise RuntimeError('Source ownership/fill checks failed')
            if checks['incomplete_opening_voids']:job['issues'].append(f"Незамкнутые пустоты проёмов: {checks['incomplete_opening_voids']}.")
            if fill_check['unassigned_hatched_white_fills']:job['issues'].append(f"Нераспределённые штрихованные белые области: {len(fill_check['unassigned_hatched_white_fills'])}.")
            if arc_check['unassigned_arc_candidates']:job['issues'].append(f"Дуги без подтверждённого полотна: {len(arc_check['unassigned_arc_candidates'])}. Они не включены в дверные блоки.")
            if review_scope:
                from upload_source_review import enrich as enrich_upload_review
                enrich_upload_review(data,fills,strokes,spans,job['initial_review'])
                checks['upload_source_review']=data['summary']['upload_source_review']
        with stage('export'):
            data['window_bays'],window_warnings=window_bay_rows(bays);job['issues']+=window_warnings
            data['summary'].update(geometry_region_approved=False,transfer_validation=True,
                engine_manifest_sha256=run['engine_manifest_sha256'],source_view=view,
                scale_basis=basis,quantity_release_allowed=False,baseline_version=run['baseline_version'])
            data['summary']['scale_confirmed_by_pdf_dimensions']=status=='dimension_checks_passed'
            if region.get('cad_origin_pdf_display_pt'):data['summary']['cad_origin_pdf_display_pt']=region['cad_origin_pdf_display_pt']
            data['summary']['reference_region_reused']=region.get('input_fixed_to_baseline',False)
            data['summary']['dataset_id']=fingerprint({'source':run['source_sha256'],'page':job['pdf_page'],
                'view':view,'crop':crop,'scale':scale,'engine':run['engine_manifest_sha256']})[:24]
            # Retain completed recognition even if a later renderer/exporter
            # fails. This checkpoint is still unreviewed and source-bound.
            with gzip.open(folder/'Геометрия.json.gz','wt',encoding='utf-8')as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'))
            p.write_json(folder/'Контроль.json',checks);p.write_json(folder/'Топология.json',delta)
            scene=build_transfer_scene(data,delta)
            if data['summary'].get('restored_split_columns'):
                job['issues'].append(f"Колонны, заливку которых разрезает стена, обведены по полному габариту: {len(data['summary']['restored_split_columns'])}. "
                    'Кладка внутри габарита исключена — проверьте по КР.')
            if data['summary'].get('monolith_from_concrete_hatch'):
                job['issues'].append(f"Монолит по штриховке бетона между жирными контурами без серой заливки: {len(data['summary']['monolith_from_concrete_hatch'])} участков. "
                    'Добавлен в монолит — проверьте.')
            if data['summary'].get('monolith_fills_for_review'):
                # Геометрия.json.gz was written before the scene: it gets the list too.
                with gzip.open(folder/'Геометрия.json.gz','wt',encoding='utf-8')as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'))
                job['issues'].append(f"Заливки цвета монолита без признаков стены (площадная зона либо нет штриховки бетона): {len(data['summary']['monolith_fills_for_review'])}. "
                    f'Вынесены в слой {MONOLITH_REVIEW_STYLE[2]}, в монолит не включены — проверьте.')
            from source_profile_connections import attach_to_data,install_review_scene
            data=attach_to_data(data,profile_connections,scene=scene)
            fp.STYLES=install_review_scene(scene,data,fp.STYLES)
            # Persist the source-bound routing before raster or CAD writers.
            if profile_connections is not None:
                with gzip.open(folder/'Геометрия.json.gz','wt',encoding='utf-8')as f:json.dump(data,f,ensure_ascii=False,separators=(',',':'))
            render_crop=p.fitz.Rect(crop);source,factor=fp.source_image(page,render_crop,1500)
            source.save(folder/'Исходник.png')
            Image.alpha_composite(source.convert('RGBA'),scene.overlays(render_crop,source.size,factor)).convert('RGB').save(folder/'Распознано.png')
            cad=cad_export(data,scene,folder,require_geometry=run.get('require_nonempty_dxf',False))
            if hint_state is not None:
                checks['hints_applied']=convert_hints.finalize(hint_state,data,scene);p.write_json(folder/'Контроль.json',checks)
            p.write_json(folder/'Контроль_CAD.json',cad)
            write_door_schedule(folder/'Дверные_блоки.csv',data['door_assemblies'])
            if data.get('gate_assemblies'):write_door_schedule(folder/'Ворота.csv',data['gate_assemblies'])
            if data.get('closure_assemblies'):p.write_json(folder/'Ворота_шторы_исходные_системы.json',data['closure_assemblies'])
            job.update(door_blocks=len(data['door_assemblies']),gate_blocks=len(data.get('gate_assemblies',[])),counts={k:len(data[k])for k in('monolith','masonry','insulation','cladding','doors','common_rooms')},
                       dataset_id=data['summary']['dataset_id'],status='needs_review',current_stage='Распознано · требуется проверка')
        from parking_review import write as write_vector_review
        viewer=write_vector_review(folder,data,job,page,strokes)
        view_report(folder,job,data,checks,cad,viewer)
        from review_annotations import attach as attach_error_review
        attach_error_review(folder,job,data['summary'])
        job['final_report_ready']=True
        job['error_review_report']=folder.name+'/Проверка_ошибок.html'
    except Exception as error:
        job.update(status='error',current_stage=str(error)if isinstance(error,EmptyCadGeometry)else'Ошибка',error=str(error))
        (folder/'Ошибка.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print(traceback.format_exc(),flush=True)
    finally:
        job['completed_at']=now();save_run(run,root)
    return job


def main(pages=None):
    config=json.loads((CODE/'Пилот.json').read_text(encoding='utf-8'))
    policy=config['transfer_validation'];pages=pages or policy['pdf_pages']
    if not policy.get('enabled'):raise RuntimeError('Transfer validation is disabled')
    if not pages or set(pages)-set(policy['pdf_pages']):raise ValueError('Page is outside the configured validation cohort')
    baseline=json.loads((BASE/'Контрольная_версия.json').read_text(encoding='utf-8'))
    before=protected_checks(baseline)
    run_id=datetime.datetime.now().strftime('%Y%m%d_%H%M%S');root=OUT/run_id;root.mkdir(parents=True)
    engine=engine_manifest();p.write_json(root/'Версия_движка.json',engine)
    for relative in engine:
        dest=root/'Движок_прогона'/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(CODE/relative,dest)
    run={'schema':'ar-transfer-run-v1','run_id':run_id,'started_at':now(),'status':'running','pdf_pages':pages,
         'source_sha256':p.digest(p.source()),'baseline_version':baseline['version'],'engine_manifest_sha256':fingerprint(engine),
         'engine_snapshot':'Движок_прогона',
         'jobs':[],'quantity_release_allowed':False,'full_corpus_run':False,'baseline_check_before':before}
    if run['source_sha256']!=baseline['source_sha256']:raise RuntimeError('Source differs from baseline')
    records={q['pdf_page']:q for q in json.loads(p.REGISTER.read_text(encoding='utf-8'))}
    save_run(run,root)
    try:
        with p.fitz.open(p.source())as pdf:
            for n in pages:
                record=records[n];page=pdf[n-1];drawings=page.get_drawings()
                try:
                    regions=locate_regions(page,drawings,split='антресоли'in record['title'].lower())
                    for view,region in enumerate(regions,1):run_view(page,drawings,record,region,view,run,root)
                except Exception as error:
                    run['jobs'].append({'pdf_page':n,'view':0,'title':record['title'],'folder':'','status':'error',
                                        'current_stage':'Выделение области','error':str(error),'issues':[str(error)],'stages':[]})
                    print(traceback.format_exc(),flush=True)
        run['baseline_check_after']=protected_checks(baseline)
        if engine_manifest()!=engine:raise RuntimeError('Engine changed during run')
        if any(p.digest(root/'Движок_прогона'/name)!=sha for name,sha in engine.items()):raise RuntimeError('Run engine snapshot changed')
        run['status']='completed_with_errors'if any(q['status']=='error'for q in run['jobs'])else'completed_requires_review'
    except Exception:
        run['status']='error';raise
    finally:
        run['completed_at']=now();save_run(run,root)
    print(json.dumps({'report':str(root/'Проверка_переноса.html'),'status':run['status'],
                      'jobs':[{k:q.get(k)for k in('pdf_page','view','status','door_blocks','error')}for q in run['jobs']]},ensure_ascii=False),flush=True)
    return run


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pages',nargs='+',type=int);parser.add_argument('--all-plans',action='store_true');parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.all_plans:
        from full_corpus import main as full_main
        full_main(workers=args.workers)
    else:main(args.pages)
