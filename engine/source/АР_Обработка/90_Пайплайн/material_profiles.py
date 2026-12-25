"""Drawing-convention profiles for plan materials (fill and hatch grays), chosen from the sheet itself.

The profiles are data (templates/material-profiles-v1.json); this module loads them and selects one from
source evidence. Selection is conservative: a non-default profile is chosen only when every rule of its
`selection` block holds, otherwise the default (historical) profile is used.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
import pymupdf as fitz
import hatch_pattern
import masonry_speckle

TEMPLATE=Path(__file__).resolve().parent/'templates'/'material-profiles-v1.json'
GRAY_FIELDS=('monolith_fill_gray','shaft_fill_gray','masonry_hatch_gray','concrete_hatch_gray','alternate_boundary_gray')
ACCEPTANCE_FIELDS=('min_area_mm2','min_effective_width_mm','min_hatch_lines','min_hatch_density','min_boundary_fraction','max_effective_width_mm')
EXTRA_FIELDS={'thin_faces':('min_face_width_pt','min_density_ratio','min_effective_width_mm','max_effective_width_mm','max_minor_direction_share','max_halftone_boundary_fraction','min_diagonal_fraction'),
              'sparse_hatch':('min_area_mm2','max_density_ratio','max_share'),
              'hatch_density_reference':('min_underlays',),
              'massive_monolith':('min_area_mm2','min_inscribed_square_mm','min_wall_remainder_mm2','min_remainder_width_mm'),
              'monolith_without_hatch':('min_area_mm2','max_density_ratio','max_share','min_reference_fills','min_sheet_hatch_length_mm'),
              'concrete_hatch_monolith':('min_contour_width_pt','cluster_radius_mm','min_area_mm2','max_area_mm2','max_effective_width_mm','min_density_ratio','min_reference_fills'),
              'split_columns':('min_side_mm','max_side_mm','max_fill_ratio','min_masonry_share_of_rest','min_outline_support','min_masonry_left_mm2')}


HATCH_SIGNATURE_KEYS={'color','pen','angle_deg','pitch_pt'}
HATCH_SIGNATURES_MAX=8


def _is_number(value):
    return not isinstance(value,bool)and isinstance(value,(int,float))and math.isfinite(value)


def check_hatch_signatures(profile,name):
    """concrete_hatch_signatures: up to 8 objects {color:[r,g,b], pen, angle_deg, pitch_pt}; ValueError (Russian) names the profile."""
    values=profile.get('concrete_hatch_signatures')
    if not isinstance(values,list):raise ValueError(f'{name}: concrete_hatch_signatures — должен быть список')
    if len(values)>HATCH_SIGNATURES_MAX:raise ValueError(f'{name}: concrete_hatch_signatures — не больше {HATCH_SIGNATURES_MAX} подписей')
    for number,item in enumerate(values):
        where=f'{name}: concrete_hatch_signatures[{number}]'
        if not isinstance(item,dict):raise ValueError(f'{where} — должен быть объект')
        if set(item)!=HATCH_SIGNATURE_KEYS:
            raise ValueError(f'{where} — ровно поля color, pen, angle_deg, pitch_pt')
        color=item['color']
        if not isinstance(color,list)or len(color)!=3 or any(not _is_number(c)or not 0<=c<=1 for c in color):
            raise ValueError(f'{where}: color — три числа [r, g, b] от 0 до 1')
        if not _is_number(item['pen'])or item['pen']<=0:raise ValueError(f'{where}: pen — положительное число')
        if not _is_number(item['angle_deg'])or not 0<=item['angle_deg']<180:
            raise ValueError(f'{where}: angle_deg — число от 0 до 180 (не включая 180)')
        if not _is_number(item['pitch_pt'])or item['pitch_pt']<=0:raise ValueError(f'{where}: pitch_pt — положительное число')


def check_profile_fields(profile,name):
    """Shared field checks for built-in and operator profiles; ValueError names the profile and the field."""
    for field in GRAY_FIELDS:
        values=profile.get(field)
        if not isinstance(values,list)or any(isinstance(v,bool)or not isinstance(v,(int,float))or not 0<=v<=1 for v in values):
            raise ValueError(f'{name}: {field} must be a list of grays in [0, 1]')
    check_hatch_signatures(profile,name)
    pen=profile.get('door_pen_max_width')
    if isinstance(pen,bool)or not isinstance(pen,(int,float))or pen<=0:raise ValueError(f'{name}: door_pen_max_width must be a positive number')
    for flag in('door_stitch_segments','door_grid_tolerance'):
        if not isinstance(profile.get(flag),bool):raise ValueError(f'{name}: {flag} must be a boolean')
    acceptance=profile.get('masonry_acceptance')or{}
    if set(acceptance)!=set(ACCEPTANCE_FIELDS):raise ValueError(f'{name}: masonry_acceptance fields')
    labels=profile.get('shaft_labels')
    if not isinstance(labels,list)or any(not isinstance(v,str)for v in labels):raise ValueError(f'{name}: shaft_labels must be a list of strings')


def load_template(path=TEMPLATE):
    template=json.loads(Path(path).read_text(encoding='utf-8'))
    profiles=template.get('profiles')
    if not profiles:raise ValueError('Material profile template has no profiles')
    ids=[profile['id']for profile in profiles]
    if len(set(ids))!=len(ids):raise ValueError('Material profile ids must be unique')
    if template.get('default_profile')not in ids:raise ValueError('Default material profile is not defined')
    for profile in profiles:check_profile_fields(profile,f'Material profile {profile["id"]}')
    extras=template.get('acceptance_extras')or{}
    if not isinstance(extras,dict)or set(extras)-set(ids):raise ValueError('acceptance_extras must be keyed by defined profile ids')
    for name,block in extras.items():
        for key,fields in EXTRA_FIELDS.items():
            rule=block.get(key)
            if rule is None:continue
            missing=[f for f in fields if isinstance(rule.get(f),bool)or not isinstance(rule.get(f),(int,float))]
            if missing:raise ValueError(f'acceptance_extras {name}: {key} needs numbers: {", ".join(missing)}')
    return template


STYLE_SCHEMA='cad_engine.style_profile.v1'
OPERATOR_FIELDS=GRAY_FIELDS+('concrete_hatch_signatures','door_pen_max_width','door_stitch_segments','door_grid_tolerance','masonry_acceptance','shaft_labels')
# Необязательные поля: самое тонкое перо граней стен тома, пт (без него гранью считается перо от WALL_FACE_PEN_PT) и подписи
# точечного крапа кладки (masonry_speckle, без них крап не ищется) и рисунок штриховки образцов кладки (hatch_pattern).
OPTIONAL_FIELDS=('masonry_face_min_pen_pt',masonry_speckle.FIELD,hatch_pattern.FIELD)
WALL_FACE_PEN_PT=.27
# Приёмка стены с тонкими гранями по полю профиля: ширина стены и доля серого полутонового контура (как у правила thin_faces).
SAMPLE_FACE_RULE={'min_effective_width_mm':60,'max_effective_width_mm':300,'max_halftone_boundary_fraction':.2}
# Необязательное поле: в рисунке бетона есть мелкие метки (треугольники, точки) другого цвета; в доле штрихов подписи они не
# считаются (plan_layers.HatchSignatureIndex). Без поля считается каждый штрих региона.
OPTIONAL_FIELDS+=('concrete_hatch_pattern_marks',)
_OPERATOR_ID=re.compile(r'[A-Za-z0-9._-]{1,64}')
_operator_active=None


def operator_profile_hash(style):
    canonical=json.dumps(style,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def validate_operator_profile(style):
    """Check an operator style profile {schema,id,version,profile}; returns the internal profile (id operator:<id>@v<version>)."""
    if not isinstance(style,dict)or set(style)!={'schema','id','version','profile'}:
        raise ValueError('Профиль оформления: нужен объект с полями schema, id, version, profile.')
    if style['schema']!=STYLE_SCHEMA:raise ValueError(f'Профиль оформления: schema должна быть {STYLE_SCHEMA}.')
    ident=style['id']
    if not isinstance(ident,str)or not _OPERATOR_ID.fullmatch(ident):
        raise ValueError('Профиль оформления: id — строка 1..64 из символов A-Z, a-z, 0-9, точки, подчёркивания и дефиса.')
    version=style['version']
    if isinstance(version,bool)or not isinstance(version,int)or version<1:raise ValueError('Профиль оформления: version — целое число от 1.')
    body=style['profile']
    if not isinstance(body,dict):raise ValueError('Профиль оформления: profile должен быть объектом.')
    extra=set(body)-set(OPERATOR_FIELDS)-set(OPTIONAL_FIELDS)-{'title'}
    if extra:raise ValueError(f'Профиль оформления: лишние поля профиля: {", ".join(sorted(extra))}.')
    missing=[field for field in OPERATOR_FIELDS if field not in body]
    if missing:raise ValueError(f'Профиль оформления: не заданы поля: {", ".join(missing)}.')
    pen=body.get('masonry_face_min_pen_pt')
    if pen is not None and(not _is_number(pen)or not 0<pen<=1):
        raise ValueError('Профиль оформления: masonry_face_min_pen_pt — число больше 0 и не больше 1.')
    if masonry_speckle.FIELD in body:masonry_speckle.check_signatures(body[masonry_speckle.FIELD],'Профиль оформления')
    if hatch_pattern.FIELD in body:hatch_pattern.check_samples(body[hatch_pattern.FIELD],'Профиль оформления')
    title=body.get('title')
    if title is not None and not isinstance(title,str):raise ValueError('Профиль оформления: title должен быть строкой.')
    if not isinstance(body.get('concrete_hatch_pattern_marks',False),bool):
        raise ValueError('Профиль оформления: concrete_hatch_pattern_marks — true или false.')
    internal_id=f'operator:{ident}@v{version}'
    check_profile_fields(body,f'Профиль оформления {internal_id}')
    return {**body,'id':internal_id,'title':title or internal_id,'selection':None}


def operator_profile_info(style):
    return {'id':style['id'],'version':style['version'],'sha256':operator_profile_hash(style)}


def set_operator_profile(style):
    """Make the validated operator profile the active one until clear_operator_profile."""
    global _operator_active
    profile=validate_operator_profile(style)
    _operator_active=(profile,operator_profile_info(style))
    return profile


def clear_operator_profile():
    global _operator_active
    _operator_active=None


def active_operator_profile():
    return _operator_active[0]if _operator_active else None


def acceptance_extras(profile,template=None):
    """Extra masonry acceptance rules of a built-in profile (template `acceptance_extras`, keyed by profile id), or {}.

    They are measured for one drawing convention, so an operator profile and a profile without an entry get none:
    their acceptance stays exactly the `masonry_acceptance` block."""
    template=template or load_template()
    return(template.get('acceptance_extras')or{}).get(profile.get('id'),{})


def thin_faces_rule(profile,extras):
    """Rule for walls whose faces are drawn with a pen thinner than WALL_FACE_PEN_PT, or None.

    A built-in profile has it in its extras. A profile with `masonry_face_min_pen_pt` (measured on the walls of the volume)
    gets the sample rule: a thin wall is taken only when its hatch has the pattern of a masonry sample of the profile
    (hatch_pattern), so tongue-and-groove slabs with a pattern of several directions are read and insulation of the same
    gray is not. The pen alone, without any sample of the volume, names nothing: no rule."""
    if extras.get('thin_faces'):return extras['thin_faces']
    pen=profile.get('masonry_face_min_pen_pt')
    if pen is None or pen>=WALL_FACE_PEN_PT or not(profile.get(hatch_pattern.FIELD)or profile.get(masonry_speckle.FIELD)):return None
    return {**SAMPLE_FACE_RULE,'min_face_width_pt':pen,'from_sample':True}


def default_profile(template=None):
    template=template or load_template()
    return profile_by_id(template['default_profile'],template)


def door_settings(profile=None):
    """(max source pen width, stitch arc fragments, widen door tolerances by the source vertex grid) for door strokes;
    no profile means the default one."""
    profile=profile or default_profile()
    return float(profile['door_pen_max_width']),bool(profile['door_stitch_segments']),bool(profile['door_grid_tolerance'])


def profile_by_id(profile_id,template=None):
    template=template or load_template()
    for profile in template['profiles']:
        if profile['id']==profile_id:return profile
    raise KeyError(f'Unknown material profile: {profile_id}')


def is_gray_in(color,values,tolerance=.018):
    """Same test as pipeline.isgray, against any gray of the list."""
    return color is not None and any(max(abs(x-value)for x in color)<tolerance for value in values)


def label_tokens(text):
    return [token for token in re.split(r'[\s/,;:()]+',text.strip().casefold())if token]


def _displayed(page,rect):
    return fitz.Rect(rect)*page.rotation_matrix


def _overlaps(a,b):
    return a.x0<=b.x1 and a.x1>=b.x0 and a.y0<=b.y1 and a.y1>=b.y0


def evaluate_selection(profile,drawings,words,page,crop,scale,tolerance=.018):
    """Counters and failed rules for one profile's `selection` block; drawings and words in source (unrotated) space."""
    rule=profile['selection'];crop=fitz.Rect(crop)
    shafts=[];monolith=0;forbidden=0
    for drawing in drawings:
        kind=drawing['type']
        if kind in('f','fs')and drawing.get('fill')is not None:
            fill=drawing['fill']
            is_shaft=is_gray_in(fill,profile['shaft_fill_gray'],tolerance)
            is_monolith=is_gray_in(fill,profile['monolith_fill_gray'],tolerance)
            if is_shaft or is_monolith:
                rect=_displayed(page,drawing['rect'])
                if _overlaps(crop,rect):
                    if is_shaft:shafts.append(rect)
                    if is_monolith:monolith+=1
        if kind in('s','fs')and is_gray_in(drawing.get('color'),rule['forbidden_masonry_hatch_gray'],tolerance):
            if _overlaps(crop,_displayed(page,drawing['rect'])):forbidden+=1
    size_checked=scale is not None
    limit=rule['shaft_small_side_mm']
    small=[r for r in shafts if not size_checked or(r.width*scale<=limit and r.height*scale<=limit)]
    labels={token.casefold()for token in profile['shaft_labels']}
    label_rects=[]
    for word in words:
        if any(token in labels for token in label_tokens(word[4])):label_rects.append(_displayed(page,word[:4]))
    margin=rule['label_touch_tolerance_pt']
    labeled=sum(any(_overlaps(rect+(-margin,-margin,margin,margin),label)for label in label_rects)for rect in small)
    small_fraction=len(small)/len(shafts)if shafts else 0.0
    label_fraction=labeled/len(small)if small else 0.0
    failed=[]
    if small_fraction<rule['shaft_small_fraction']:failed.append('shaft_small_fraction')
    if label_fraction<rule['shaft_label_fraction']:failed.append('shaft_label_fraction')
    if monolith<rule['min_monolith_fills']:failed.append('min_monolith_fills')
    if forbidden:failed.append('forbidden_masonry_hatch_gray')
    return {'shaft_fills':len(shafts),'shaft_small_fills':len(small),'shaft_small_fraction':round(small_fraction,4),
            'shaft_labeled_fills':labeled,'shaft_label_fraction':round(label_fraction,4),
            'monolith_fills':monolith,'forbidden_hatch_strokes':forbidden,
            'size_checked':size_checked,'failed_rules':failed}


def select_profile(drawings,words,page,crop,scale=None,template=None):
    """(profile, evidence). `scale` is mm per PDF point; None skips the shaft size rule (region search, scale unknown)."""
    if _operator_active:
        profile,info=_operator_active
        return profile,{'selected':profile['id'],'default':False,'source':'operator','operator_profile':dict(info),'candidates':{}}
    template=template or load_template();tolerance=template.get('gray_tolerance',.018)
    candidates={}
    for profile in template['profiles']:
        if not profile.get('selection'):continue
        evidence=evaluate_selection(profile,drawings,words,page,crop,scale,tolerance)
        candidates[profile['id']]=evidence
        if not evidence['failed_rules']:
            return profile,{'selected':profile['id'],'default':False,'candidates':candidates}
    chosen=default_profile(template)
    return chosen,{'selected':chosen['id'],'default':True,'candidates':candidates}


def shaft_labels(bounds,words,page,profile,tolerance=None):
    """Service-mark words (profile `shaft_labels`) touching a shaft fill; bounds are displayed PDF points (x0,y0,x1,y1)."""
    labels={token.casefold()for token in profile['shaft_labels']}
    if not labels:return []
    margin=(profile.get('selection')or{}).get('label_touch_tolerance_pt',3)if tolerance is None else tolerance
    rect=fitz.Rect(*bounds)+(-margin,-margin,margin,margin);found=set()
    for word in words:
        if any(token in labels for token in label_tokens(word[4]))and _overlaps(rect,_displayed(page,word[:4])):found.add(word[4])
    return sorted(found)


def profile_for_data(data,template=None):
    """Profile recorded by plan_layers.analyze in the data summary; data without one predate profiles (default)."""
    template=template or load_template()
    recorded=(data.get('summary')or{}).get('material_profile')
    if recorded and _operator_active and recorded['id']==_operator_active[0]['id']:return _operator_active[0]
    return profile_by_id(recorded['id'],template)if recorded else default_profile(template)
