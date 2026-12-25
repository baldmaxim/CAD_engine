import sys
import math
import statistics
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from scale_validation import (dimension_candidates,validate_candidates,analyze,native_spans,tolerate_outliers,
    baseline_band_spans,length_weighted_median)
from unittest.mock import patch


def drawing(angle=0,mirror=1,factor=1,fragmented=False,text_shift=0,interval_counts=None,missing_ticks=(),labels=None,
        slash_kink=0,tick_drift=0,baseline=None):
    theta=math.radians(angle)
    rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    transform=lambda q:(rotation@np.array([q[0]*mirror,q[1]])*factor+np.array([900,800])).tolist()
    segments=[];spans=[];scale=100*25.4/72
    def stroke(a,b,width):
        segments.append({'a':transform(a),'b':transform(b),'width':width*factor,
            'source_path':len(segments),'item':0,'dashes':None})
    for axis in (0,1):
        for chain in range(len(interval_counts[axis])if interval_counts else 4):
            offset=100+chain*65
            def xy(x,y):return (x+100,y+offset)if axis==0 else(y+650+chain*65,x+100)
            values=(1050,900)if chain==0 else(4000+chain*100,6000+chain*100)
            if interval_counts:values=[1000+chain*100]*interval_counts[axis][chain]
            # A label differing from its interval: (axis, chain, interval) -> printed value.
            texts=[(labels or {}).get((axis,chain,k),value)for k,value in enumerate(values)]
            positions=[0]
            for value in values:positions.append(positions[-1]+value/scale)
            if fragmented:
                mid=positions[-1]*.43
                stroke(xy(-4.25,0),xy(mid,0),.24);stroke(xy(mid,0),xy(positions[-1]+4.25,0),.24)
            else:stroke(xy(-4.25,0),xy(positions[-1]+4.25,0),.24)
            for k,x in enumerate(positions):
                if (axis,chain,k)in missing_ticks:continue
                # slash_kink bends the second half of every slash (quantised coordinates); tick_drift moves the slash
                # centre off the dimension line (a line that is not parallel to a page axis).
                phi=math.radians(slash_kink)
                stroke(xy(x,tick_drift),xy(x-2.1,2.1+tick_drift),.51)
                stroke(xy(x,tick_drift),xy(x+2.1*math.cos(phi)+2.1*math.sin(phi),tick_drift+2.1*math.sin(phi)-2.1*math.cos(phi)),.51)
                stroke(xy(x,-4.25),xy(x,4.25),.24)
            for lo,hi,value in zip(positions,positions[1:],texts):
                center=(lo+hi)/2
                direction=np.array(transform(xy(1,0)))-transform(xy(0,0))
                theta=math.atan2(-direction[1],direction[0])
                if baseline:
                    # Label above the line along the reading-up direction; the native quad is on the wrong side of the
                    # baseline ('mirrored'), reaches under it by a descender ('descender'), or the baseline is on the line.
                    up=np.array([-math.sin(theta),-math.cos(theta)]);reading=np.array([math.cos(theta),-math.sin(theta)])
                    point=np.array(transform(xy(center,0)))
                    above,low,high={'mirrored':(1.5,-4.2,.3),'descender':(1.67,-2.7,4.2),'on_line':(0,-1.2,4.2)}[baseline]
                    quad=[(point+reading*a+up*(above+b)).tolist()for a,b in ((-5,low),(5,low),(5,high),(-5,high))]
                    spans.append({'text':str(value),'size':6*factor,'quad':quad,'angle':math.degrees(theta),
                        'bbox':[min(q[0]for q in quad),min(q[1]for q in quad),max(q[0]for q in quad),max(q[1]for q in quad)],
                        'origin':(point+up*above).tolist(),'ascender':.7})
                    continue
                quad=[transform(xy(center+x,y+text_shift))for x,y in ((-5,-7),(5,-7),(5,-3),(-5,-3))]
                spans.append({'text':str(value),'size':6*factor,'quad':quad,
                    'bbox':[min(q[0]for q in quad),min(q[1]for q in quad),max(q[0]for q in quad),max(q[1]for q in quad)],
                    'angle':math.degrees(math.atan2(-direction[1],direction[0]))})
    return segments,spans,scale/factor


class ScaleValidationTests(unittest.TestCase):
    def test_apartment_duplicate_requires_same_block_and_overlaid_baseline(self):
        fitz=pipeline.fitz
        def line(text,bbox):
            span={'text':text,'bbox':bbox,'origin':(bbox[0],bbox[3]),'size':6}
            return {'dir':(1,0),'bbox':bbox,'spans':[span]}
        label=line('6033',(24,40,38,46))
        tag=line('Кв. 6033',(18,40,38,46))
        other_line=line('6033',(24,47,38,53))
        blocks=[{'lines':[tag,label,other_line]},{'lines':[label]}]
        page=SimpleNamespace(get_text=lambda kind:{'blocks':blocks},rotation_matrix=fitz.Matrix(90))
        with patch.object(fitz,'recover_quad',side_effect=lambda direction,span:fitz.Rect(span['bbox']).quad):
            rows=native_spans(page,fitz.Rect(-100,-100,100,100))
        self.assertEqual([i for i,row in enumerate(rows) if 'apartment_label_context' in row],[1])
        self.assertEqual(rows[1]['apartment_label_context'],{'text':'Кв. 6033','block_index':0,'line_index':0})

    def test_apartment_number_does_not_compete_with_genuine_dimension(self):
        segments,spans,_=drawing()
        number={**spans[0],'text':'6033'}
        with patch('scale_validation.pdf_segments',return_value=segments):
            before=analyze(None,None,None,spans+[number])
            number['apartment_label_context']={'text':'Кв 6033','block_index':0,'line_index':0}
            after=analyze(None,None,None,spans+[number])
        # The number sits on an interval confirmed by its own label: an explained stray label, not a question.
        self.assertEqual(before['status'],'dimension_checks_passed')
        self.assertEqual(before['outlier_tolerance']['rule'],'explained_outliers_only')
        self.assertEqual(before['outlier_tolerance']['documentation_questions'],[])
        self.assertEqual([(q['reason'],q['labels_mm'])for q in before['outlier_tolerance']['explained_outliers']],
            [('extra_label_on_a_confirmed_tick_interval',[6033])])
        self.assertEqual(after['status'],'dimension_checks_passed')
        self.assertNotIn('outlier_tolerance',after)
        self.assertEqual(before['controls'],after['controls'])
        self.assertEqual([r['reason'] for r in after['unassociated_numeric_labels']],['native_apartment_number'])

    def test_unequal_chain_lengths_get_independent_balanced_holdout(self):
        segments,spans,expected=drawing(interval_counts=((6,1),(2,1)))
        controls,_=dimension_candidates(segments,spans)
        self.assertEqual(len(controls),10)
        result=validate_candidates(controls)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertGreaterEqual(result['heldout_controls'],3)
        self.assertGreaterEqual(result['fit_controls'],3)
        fit={q['chain_id']for q in result['controls']if q['role']=='fit'}
        held={q['chain_id']for q in result['controls']if q['role']=='held_out'}
        self.assertFalse(fit&held)
        self.assertFalse(result['partition_uses_numeric_values_or_residuals'])
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)

    def test_font_edge_overhang_recovers_dimensions_without_moving_ticks(self):
        segments,spans,expected=drawing(text_shift=3.1)
        strict,_=dimension_candidates(segments,spans);self.assertEqual(strict,[])
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)
        self.assertEqual(result['text_edge_tolerance_fraction'],.03)
        self.assertTrue(all(q['measured_between']=='source_dimension_ticks'for q in result['controls']))

    def test_line_through_text_interior_is_rejected_even_with_edge_fallback(self):
        segments,spans,_=drawing(text_shift=6)
        controls,_=dimension_candidates(segments,spans,text_edge_fraction=.03)
        self.assertEqual(controls,[])

    def test_tick_chain_survives_rotation_mirror_scale_and_fragmentation(self):
        for angle,mirror,factor in ((0,1,1),(37,-1,.5),(112,1,2),(173,-1,2)):
            segments,spans,expected=drawing(angle,mirror,factor,fragmented=True)
            controls,rejected=dimension_candidates(segments,spans)
            self.assertEqual(len(controls),16,(angle,mirror,factor,rejected))
            result=validate_candidates(controls,existing_scale=expected)
            self.assertEqual(result['status'],'dimension_checks_passed',(angle,mirror,factor,result))
            self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)
            self.assertTrue(result['existing_cad_scale_validated'])
            self.assertFalse(result['release_allowed'])
            fit={q['chain_id']for q in result['controls']if q['role']=='fit'}
            heldout={q['chain_id']for q in result['controls']if q['role']=='held_out'}
            self.assertFalse(fit&heldout)
            self.assertTrue(all(q['dimension_tick_parts']and q['extension_line_parts']for q in controls))

    def test_nearby_wall_without_ticks_is_not_a_dimension(self):
        segments,spans,_=drawing()
        segments=[q for q in segments if q['width']<.5]
        controls,_=dimension_candidates(segments,spans)
        self.assertEqual(controls,[])

    def test_wrong_printed_scale_and_wrong_existing_cad_do_not_pass(self):
        segments,spans,expected=drawing()
        controls,_=dimension_candidates(segments,spans)
        self.assertEqual(validate_candidates(controls,[200])['status'],'needs_review')
        self.assertFalse(validate_candidates(controls,existing_scale=expected*1.02)['existing_cad_scale_validated'])

    def test_anchored_conflict_cannot_be_discarded_to_make_scale_pass(self):
        segments,spans,_=drawing()
        controls,_=dimension_candidates(segments,spans)
        controls[0]['length_pt']/=1.02
        controls[0]['scale_mm_per_pt']*=1.02
        result=validate_candidates(controls)
        self.assertEqual(result['status'],'needs_review')
        self.assertEqual(len(result['anchored_conflicts']),1)

    def test_short_anchored_dimension_within_absolute_tolerance_stays_in_control(self):
        segments,spans,factor=drawing()
        controls,_=dimension_candidates(segments,spans)
        changed=next(row for row in controls if row['label_mm']==900)
        changed['length_pt']+=5/factor
        changed['scale_mm_per_pt']=changed['label_mm']/changed['length_pt']
        result=validate_candidates(controls,existing_scale=factor)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertTrue(result['fit_and_holdout_chains_disjoint'])
        self.assertEqual(len(result['controls']),len(controls))
        row=next(row for row in result['controls'] if row['span_index']==changed['span_index'])
        self.assertAlmostEqual(row['residual_mm'],5)
        self.assertFalse(result['anchored_conflicts'])

    @staticmethod
    def _perturbed(indices,ratio,interval_counts=None):
        segments,spans,_=drawing(interval_counts=interval_counts)
        controls,_=dimension_candidates(segments,spans)
        for i in indices:
            controls[i]['length_pt']/=ratio
            controls[i]['scale_mm_per_pt']*=ratio
        return controls

    def test_one_outlier_among_many_agreeing_dimensions_is_tolerated_as_a_question(self):
        many=((6,6,6,6),(6,6,6,6))
        result=validate_candidates(self._perturbed([0],1.02,many))
        self.assertEqual(result['status'],'needs_review')
        self.assertTrue(result['geometry_checks_passed'])
        tolerated=tolerate_outliers(result)
        self.assertEqual(tolerated['status'],'dimension_checks_passed')
        self.assertEqual(tolerated['outlier_tolerance']['rule'],'few_outliers_among_many_agreeing')
        self.assertEqual(len(tolerated['outlier_tolerance']['documentation_questions']),1)
        self.assertEqual(len(tolerated['anchored_conflicts']),1)
        self.assertEqual(tolerated['mm_per_pdf_point_fitted'],result['mm_per_pdf_point_fitted'])

    def test_too_many_outliers_still_block(self):
        many=((6,6,6,6),(6,6,6,6))
        result=validate_candidates(self._perturbed([0,7,14,21,28],1.02,many))
        self.assertGreaterEqual(len(result['anchored_conflicts']),5)
        self.assertIsNone(tolerate_outliers(result))

    def test_outliers_agreeing_with_each_other_are_a_second_scale_not_a_typo(self):
        many=((6,6,6,6),(6,6,6,6))
        result=validate_candidates(self._perturbed([0,7],2,many))
        self.assertTrue(result['geometry_checks_passed'])
        self.assertEqual(len(result['anchored_conflicts']),2)
        self.assertIsNone(tolerate_outliers(result))
        apart=validate_candidates(self._perturbed([0],2,many))
        self.assertIsNotNone(tolerate_outliers(apart))

    def test_copies_of_one_outlying_dimension_are_not_a_second_scale(self):
        # Object 346, building 7: «1205» on a 1444 mm interval, repeated in the mirrored section of the plan.
        many=((6,6,6,6),(6,6,6,6))
        rows=self._perturbed([0,1],2,many)
        self.assertEqual(rows[0]['label_mm'],rows[1]['label_mm'])
        self.assertAlmostEqual(rows[0]['length_pt'],rows[1]['length_pt'],places=6)
        result=validate_candidates(rows)
        self.assertEqual(len(result['anchored_conflicts']),2)
        tolerated=tolerate_outliers(result)
        self.assertEqual(tolerated['status'],'dimension_checks_passed')
        self.assertEqual(tolerated['outlier_tolerance']['rule'],'few_outliers_among_many_agreeing')
        self.assertEqual(len(tolerated['outlier_tolerance']['documentation_questions']),2)

    def test_single_outlier_needs_many_agreeing_unless_it_is_gross(self):
        slight=validate_candidates(self._perturbed([0],1.02))
        self.assertLess(len(slight['controls']),20)
        self.assertIsNone(tolerate_outliers(slight))
        gross=tolerate_outliers(validate_candidates(self._perturbed([0],3)))
        self.assertEqual(gross['status'],'dimension_checks_passed')
        self.assertEqual(gross['outlier_tolerance']['rule'],'single_gross_outlier')

    def test_labels_adding_up_to_an_interval_with_a_missing_tick_agree_with_the_sheet(self):
        # Object 346: the middle tick of a chain is not found, «4200» and «6200» land on one 10400 mm interval.
        segments,spans,expected=drawing(missing_ticks={(0,2,1)})
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=7)
        tolerance=result['outlier_tolerance']
        self.assertEqual(tolerance['rule'],'explained_outliers_only')
        self.assertEqual(tolerance['documentation_questions'],[])
        self.assertEqual([(q['reason'],q['labels_mm'])for q in tolerance['explained_outliers']],
            [('labels_of_one_tick_interval_add_up_to_its_length',[4200,6200])])
        self.assertAlmostEqual(tolerance['explained_outliers'][0]['interval_mm'],10400,places=3)

    def test_labels_not_adding_up_to_their_interval_stay_outliers(self):
        segments,spans,_=drawing(missing_ticks={(0,2,1)},labels={(0,2,1):6500})
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans)
        self.assertEqual(result['status'],'needs_review')
        self.assertNotIn('outlier_tolerance',result)

    def test_extra_number_on_an_interval_confirmed_by_its_label_is_explained(self):
        # Object 346: «14580» matches its interval, a stray «1000» sits on the same dimension line.
        segments,spans,_=drawing()
        row=next(q for q in spans if q['text']=='6200')
        stray={**row,'text':'1000','quad':[(x+12,y)for x,y in row['quad']],'bbox':[row['bbox'][0]+12,row['bbox'][1],
            row['bbox'][2]+12,row['bbox'][3]]}
        with patch('scale_validation.pdf_segments',return_value=segments):result=analyze(None,None,None,spans+[stray])
        self.assertEqual(result['status'],'dimension_checks_passed')
        explained=result['outlier_tolerance']['explained_outliers']
        self.assertEqual([(q['reason'],q['labels_mm'])for q in explained],[('extra_label_on_a_confirmed_tick_interval',[1000])])

    def test_outlier_tolerance_never_overrides_failed_geometry_or_printed_scale(self):
        segments,spans,_=drawing()
        controls,_=dimension_candidates(segments,spans)
        controls[0]['length_pt']/=3;controls[0]['scale_mm_per_pt']*=3
        wrong_print=validate_candidates(controls,[200])
        self.assertFalse(wrong_print['geometry_checks_passed'])
        self.assertIsNone(tolerate_outliers(wrong_print))
        one_axis=validate_candidates([q for q in controls if round(q['axis_angle_deg'])%180==round(controls[0]['axis_angle_deg'])%180])
        self.assertIsNone(tolerate_outliers(one_axis))


class RelaxedDetectionTests(unittest.TestCase):
    """Last-resort attempts (object 346, tech/roof sheets): quantised ticks and baseline-derived label boxes."""

    @staticmethod
    def _analyze(segments,spans,printed=()):
        with patch('scale_validation.pdf_segments',return_value=segments):return analyze(None,None,None,spans,printed)

    def test_bent_slash_halves_do_not_pair_by_default_but_the_last_resort_pairs_them(self):
        segments,spans,expected=drawing(slash_kink=3.2)
        self.assertEqual(dimension_candidates(segments,spans)[0],[])
        result=self._analyze(segments,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertEqual(result['association_variant'],'quantised_tick_geometry')
        record=result['relaxed_detection']
        self.assertEqual((record['search_area'],record['text_box']),('scale_crop','native_quad'))
        self.assertEqual(record['slash_pairing_cosine'],-.99)
        self.assertEqual(record['default_slash_pairing_cosine'],-.999)
        self.assertEqual(record['default_attempt']['status'],'unknown')
        # Controls are still real tick intervals and the fit is the sheet scale.
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)
        self.assertTrue(all(q['measured_between']=='source_dimension_ticks'for q in result['controls']))

    def test_slash_halves_far_from_collinear_are_not_a_tick_even_in_the_last_resort(self):
        segments,spans,_=drawing(slash_kink=20)
        result=self._analyze(segments,spans)
        self.assertEqual(result['status'],'unknown')
        self.assertEqual(len(result['relaxed_detection_attempts']),2)

    def test_slash_centre_off_the_dimension_line_is_found_only_by_the_last_resort(self):
        segments,spans,expected=drawing(tick_drift=.08)
        self.assertEqual(dimension_candidates(segments,spans)[0],[])
        self.assertEqual(len(dimension_candidates(segments,spans,tick_offset=.15)[0]),16)
        result=self._analyze(segments,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertEqual(result['relaxed_detection']['tick_centre_offset_pt'],.15)
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)
        far,far_spans,_=drawing(tick_drift=.4)
        self.assertEqual(self._analyze(far,far_spans)['status'],'unknown')

    def test_native_quad_on_the_wrong_side_of_the_baseline_is_rebuilt_from_the_origin(self):
        for angle,mirror in ((0,1),(90,1),(37,1),(173,1)):
            segments,spans,expected=drawing(angle,mirror,baseline='mirrored')
            self.assertEqual(dimension_candidates(segments,spans)[0],[],angle)
            result=self._analyze(segments,spans)
            self.assertEqual(result['status'],'dimension_checks_passed',angle)
            self.assertEqual(result['association_variant'],'quantised_tick_geometry_with_baseline_text_box')
            self.assertEqual(result['relaxed_detection']['text_box'],'baseline_origin_digit_band')
            self.assertEqual(len(result['relaxed_detection']['earlier_relaxed_attempts']),1)
            self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)
            # Reported label boxes stay the native ones; the rebuilt band is kept beside them.
            row=result['controls'][0]
            self.assertEqual(row['label_bbox'],spans[row['span_index']]['bbox'])
            self.assertNotEqual(row['label_band_bbox'],row['label_bbox'])

    def test_descender_band_under_digits_does_not_block_a_clear_line(self):
        segments,spans,expected=drawing(baseline='descender')
        self.assertEqual(dimension_candidates(segments,spans)[0],[])
        result=self._analyze(segments,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertEqual(result['association_variant'],'quantised_tick_geometry_with_baseline_text_box')

    def test_line_through_the_digit_band_is_rejected_in_the_last_resort_too(self):
        segments,spans,_=drawing(baseline='on_line')
        result=self._analyze(segments,spans)
        self.assertEqual(result['status'],'unknown')
        self.assertNotIn('relaxed_detection',result)
        self.assertEqual(dimension_candidates(segments,baseline_band_spans(spans),slash_cosine=-.99,tick_offset=.15)[0],[])

    def test_baseline_band_geometry_and_rows_without_a_baseline(self):
        row={'text':'1234','size':10,'angle':90.0,'origin':[100.0,200.0],'ascender':.8,
            'quad':[[90,190],[91,170],[110,190],[111,170]],'bbox':[90,170,111,190]}
        plain={'text':'5678','size':10,'angle':0.0,'quad':[[0,0],[1,0],[1,1],[0,1]],'bbox':[0,0,1,1]}
        rebuilt,untouched=baseline_band_spans([row,plain])
        self.assertIs(untouched,plain)
        # Reading upwards: up is -x. The band runs from .5 pt under the baseline to the ascent over the quad's extent.
        x0,y0,x1,y1=rebuilt['bbox']
        self.assertAlmostEqual(x0,100-8);self.assertAlmostEqual(x1,100+.5)
        self.assertAlmostEqual(y0,170);self.assertAlmostEqual(y1,190)
        self.assertEqual(rebuilt['native_bbox'],[90,170,111,190])

    def test_native_spans_keep_baseline_origin_and_ascent(self):
        fitz=pipeline.fitz
        span={'text':'4200','bbox':(24,40,38,46),'origin':(24,45),'size':6,'ascender':.7}
        blocks=[{'lines':[{'dir':(1,0),'bbox':span['bbox'],'spans':[span]}]}]
        page=SimpleNamespace(get_text=lambda kind:{'blocks':blocks},rotation_matrix=fitz.Matrix(90))
        with patch.object(fitz,'recover_quad',side_effect=lambda direction,s:fitz.Rect(s['bbox']).quad):
            row=native_spans(page,fitz.Rect(-100,-100,100,100))[0]
        expected=fitz.Point(24,45)*page.rotation_matrix
        self.assertAlmostEqual(row['origin'][0],expected.x);self.assertAlmostEqual(row['origin'][1],expected.y)
        self.assertEqual(row['ascender'],.7)

    def test_last_resort_is_not_entered_when_an_earlier_path_confirms_the_scale(self):
        guard=patch('scale_validation._relaxed_detection',side_effect=AssertionError('relaxed attempt entered'))
        segments,spans,_=drawing()
        with guard:self.assertEqual(self._analyze(segments,spans)['status'],'dimension_checks_passed')
        padded,padded_spans,_=drawing(text_shift=3.1)
        with guard:self.assertEqual(self._analyze(padded,padded_spans)['status'],'dimension_checks_passed')
        # A sheet confirmed by the outlier tolerance is not sent through the relaxed attempts either.
        gap,gap_spans,_=drawing(missing_ticks={(0,2,1)})
        with guard:
            result=self._analyze(gap,gap_spans)
        self.assertEqual(result['outlier_tolerance']['rule'],'explained_outliers_only')
        self.assertNotIn('relaxed_detection',result)

    def test_single_axis_evidence_stays_on_review_even_with_a_printed_scale(self):
        segments,spans,_=drawing(slash_kink=3.2,interval_counts=((6,6,6,6),()))
        result=self._analyze(segments,spans,printed=(100,))
        self.assertNotEqual(result['status'],'dimension_checks_passed')
        self.assertNotIn('relaxed_detection',result)
        self.assertTrue(all(not a['independent_axes']for a in result['relaxed_detection_attempts']))

    def test_last_resort_cannot_confirm_a_scale_that_contradicts_the_printed_one(self):
        segments,spans,_=drawing(slash_kink=3.2)
        result=self._analyze(segments,spans,printed=(200,))
        self.assertNotEqual(result['status'],'dimension_checks_passed')
        self.assertNotIn('relaxed_detection',result)
        self.assertEqual([a['status']for a in result['relaxed_detection_attempts']],['needs_review','needs_review'])

    def test_last_resort_keeps_anchored_conflicts_blocking(self):
        segments,spans,_=drawing(slash_kink=3.2,labels={(0,1,0):4400})
        result=self._analyze(segments,spans)
        self.assertNotEqual(result['status'],'dimension_checks_passed')
        self.assertNotIn('relaxed_detection',result)
        self.assertTrue(any(a['anchored_conflicts']for a in result['relaxed_detection_attempts']))

    @staticmethod
    def _sheet(view_crop,*,view=((),()),other_scale_view=False):
        """A sheet whose chains lie outside the view crop. Returns (page, crop, area -> segments, spans of the sheet)."""
        fitz=pipeline.fitz
        segments,spans,expected=drawing()
        page=SimpleNamespace(rect=fitz.Rect(0,0,3000,3000))
        view_segments=view_spans=[]
        if other_scale_view:
            # The view itself is dimensioned at another scale (half): one control inside its crop (label 2000 on 1000).
            small,small_spans,_=drawing(interval_counts=((1,),()),labels={(0,0,0):2000})
            def moved(row,dy=1500):
                if 'a'in row:return {**row,'a':[row['a'][0],row['a'][1]+dy],'b':[row['b'][0],row['b'][1]+dy]}
                quad=[[x,y+dy]for x,y in row['quad']]
                return {**row,'quad':quad,'bbox':[min(q[0]for q in quad),min(q[1]for q in quad),max(q[0]for q in quad),max(q[1]for q in quad)]}
            view_segments=[moved(q)for q in small];view_spans=[moved(q)for q in small_spans]
        crop=fitz.Rect(*view_crop)
        def area_segments(_page,_drawings,area,gray_max=None):
            return segments+view_segments if tuple(area)==tuple(page.rect)else(view_segments if other_scale_view else[])
        return page,crop,area_segments,spans+view_spans,view_spans,expected

    def test_chains_outside_the_view_crop_are_found_on_the_full_sheet_and_recorded(self):
        # Object 346: the plan crop of a roof sheet is narrower than the area of its dimension chains.
        page,crop,area_segments,sheet_spans,_,expected=self._sheet((500,500,2500,2500))
        with patch('scale_validation.pdf_segments',side_effect=area_segments),\
                patch('scale_validation.native_spans',return_value=sheet_spans):
            result=analyze(page,None,crop,[],full_sheet=True)
            covered=analyze(page,None,page.rect,[],full_sheet=True)
            panel=analyze(page,None,crop,[])
        self.assertEqual(result['status'],'dimension_checks_passed')
        record=result['relaxed_detection']
        self.assertEqual(record['search_area'],'full_sheet')
        self.assertEqual(record['search_area_pdf_display_pt'],[0,0,3000,3000])
        self.assertEqual(record['view_crop_pdf_display_pt'],[500,500,2500,2500])
        self.assertGreaterEqual(record['controls_inside_view_crop'],3)
        self.assertEqual([(a['search_area'],a['status'])for a in record['earlier_relaxed_attempts']],
            [('scale_crop','unknown'),('scale_crop','unknown')])
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)
        # A crop that already covers the sheet gets no second area; an explicit panel crop is never widened.
        self.assertEqual(covered['status'],'unknown')
        self.assertEqual({a['search_area']for a in covered['relaxed_detection_attempts']},{'scale_crop'})
        self.assertEqual(panel['status'],'unknown')
        self.assertEqual({a['search_area']for a in panel['relaxed_detection_attempts']},{'scale_crop'})

    def test_view_without_controls_of_its_own_is_not_confirmed_by_chains_elsewhere_on_the_sheet(self):
        page,crop,area_segments,sheet_spans,_,_=self._sheet((0,0,300,300))
        with patch('scale_validation.pdf_segments',side_effect=area_segments),\
                patch('scale_validation.native_spans',return_value=sheet_spans):
            result=analyze(page,None,crop,[],full_sheet=True)
        self.assertNotEqual(result['status'],'dimension_checks_passed')
        self.assertNotIn('relaxed_detection',result)
        sheet=[a for a in result['relaxed_detection_attempts']if a['search_area']=='full_sheet']
        self.assertEqual({a['status']for a in sheet},{'rejected_too_few_controls_inside_the_view_crop'})
        self.assertTrue(all(a['view_controls']==0 for a in sheet))

    def test_plan_at_another_scale_is_not_confirmed_by_the_other_plan_of_the_sheet(self):
        # The view (small crop, one dimension at half scale) must not take the scale of the plan beside it: the lone
        # disagreeing control would be tolerated as a gross outlier, so only the own-controls requirement blocks it.
        page,crop,area_segments,sheet_spans,view_spans,_=self._sheet((900,2300,1200,2500),other_scale_view=True)
        def run():
            with patch('scale_validation.pdf_segments',side_effect=area_segments),\
                    patch('scale_validation.native_spans',return_value=sheet_spans):
                return analyze(page,None,crop,view_spans,full_sheet=True)
        blocked=run()
        self.assertNotEqual(blocked['status'],'dimension_checks_passed')
        self.assertNotIn('relaxed_detection',blocked)
        self.assertIn('rejected_too_few_controls_inside_the_view_crop',[a['status']for a in blocked['relaxed_detection_attempts']])
        with patch('scale_validation.FULL_SHEET_MIN_VIEW_CONTROLS',0):
            unguarded=run()
        self.assertEqual(unguarded['status'],'dimension_checks_passed')
        self.assertEqual(unguarded['outlier_tolerance']['rule'],'single_gross_outlier')

    def test_length_weighted_median_follows_long_intervals(self):
        rows=[{'scale_mm_per_pt':35.0,'length_pt':30},{'scale_mm_per_pt':35.4,'length_pt':30},{'scale_mm_per_pt':35.3,'length_pt':30},
            {'scale_mm_per_pt':35.2778,'length_pt':1500}]
        self.assertAlmostEqual(statistics.median(q['scale_mm_per_pt']for q in rows),35.2889)
        self.assertEqual(length_weighted_median(rows),35.2778)

    def test_length_weighted_fit_keeps_whole_chain_holdout_and_tolerances(self):
        segments,spans,expected=drawing()
        controls,_=dimension_candidates(segments,spans)
        for row in controls:
            if row['label_mm']<1500:row['scale_mm_per_pt']*=1.004;row['length_pt']/=1.004
        plain=validate_candidates(controls)
        weighted=validate_candidates(controls,fit_estimator='length_weighted_median')
        self.assertEqual(weighted['status'],'dimension_checks_passed')
        self.assertLessEqual(abs(weighted['mm_per_pdf_point_fitted']/expected-1),abs(plain['mm_per_pdf_point_fitted']/expected-1))
        self.assertTrue(weighted['fit_and_holdout_chains_disjoint'])
        self.assertEqual(weighted['holdout_partition'],plain['holdout_partition'])


class GrayStrokeTests(unittest.TestCase):
    """Dimension graphics drawn neutral grey (object 341, АР2) are read by a fallback pass after the black paths failed."""

    @staticmethod
    def _analyze(segments,spans,tone,printed=()):
        tagged=[{**q,'tone':tone(q)}for q in segments]
        def fake(page,drawings,crop,gray_max=None):
            return [q for q in tagged if q['tone']==0 or gray_max is not None and q['tone']<=gray_max]
        with patch('scale_validation.pdf_segments',side_effect=fake):return analyze(None,None,None,spans,printed)

    def test_black_strokes_confirm_by_the_default_path_without_the_grey_mark(self):
        segments,spans,expected=drawing()
        result=self._analyze(segments,spans,lambda q:0)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertNotIn('gray_dimension_strokes',result)
        self.assertNotEqual(result.get('association_variant'),'gray_dimension_strokes')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)

    def test_grey_strokes_are_confirmed_only_by_the_fallback_and_marked(self):
        segments,spans,expected=drawing()
        result=self._analyze(segments,spans,lambda q:.44)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertEqual(result['association_variant'],'gray_dimension_strokes')
        record=result['gray_dimension_strokes']
        self.assertEqual((record['gray_max'],record['black_segments']),(.7,0))
        self.assertEqual(record['default_attempt']['status'],'unknown')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)
        self.assertTrue(all(q['measured_between']=='source_dimension_ticks'for q in result['controls']))
        self.assertTrue(result['independent_axes'])

    def test_strokes_lighter_than_the_limit_are_not_read(self):
        segments,spans,_=drawing()
        self.assertNotEqual(self._analyze(segments,spans,lambda q:.85)['status'],'dimension_checks_passed')

    def test_grey_lines_without_ticks_give_no_scale(self):
        segments,spans,_=drawing()
        lines=[q for q in segments if math.dist(q['a'],q['b'])>20]
        self.assertLess(len(lines),len(segments))
        result=self._analyze(lines,spans,lambda q:.44)
        self.assertNotEqual(result['status'],'dimension_checks_passed')
        self.assertNotIn('gray_dimension_strokes',result)

    def test_grey_path_keeps_the_printed_scale_and_conflict_rules(self):
        segments,spans,_=drawing()
        self.assertNotEqual(self._analyze(segments,spans,lambda q:.44,printed=(200,))['status'],'dimension_checks_passed')

    def test_grey_pass_is_skipped_when_the_page_has_no_extra_grey_strokes(self):
        segments,spans,_=drawing(slash_kink=30)
        import scale_validation
        def count(patched):
            with patch('scale_validation.pdf_segments',return_value=segments),patch(
                    'scale_validation._attempt',wraps=scale_validation._attempt)as attempt:
                if patched:
                    with patch('scale_validation._gray_stroke_detection',return_value=None):analyze(None,None,None,spans)
                else:analyze(None,None,None,spans)
            return attempt.call_count
        self.assertEqual(count(False),count(True))


    def test_neutral_grey_colour_filter(self):
        from scale_validation import _stroke_colour_accepted as ok
        self.assertTrue(ok((0,0,0),None) and ok((.01,.01,.01),None))
        self.assertFalse(ok((.5,.5,.5),None) or ok(None,.7))
        self.assertTrue(ok((.435,.435,.435),.7) and ok((0,0,0),.7) and ok((.667,.667,.667),.7))
        self.assertFalse(ok((.8,.8,.8),.7) or ok((.6,.3,.3),.7) or ok((.6,.6,.64),.7))


class EqualPenTickTests(unittest.TestCase):
    """The whole dimension is drawn with one pen: the very last attempt tells a slash by its geometry, the acceptance is strict."""

    @staticmethod
    def _one_pen(**kwargs):
        segments,spans,expected=drawing(**kwargs)
        return [{**q,'width':.24}for q in segments],spans,expected

    @staticmethod
    def _analyze(segments,spans,printed=()):
        with patch('scale_validation.pdf_segments',return_value=segments):return analyze(None,None,None,spans,printed)

    def _refused(self,segments,spans,printed=()):
        """The sheet stays unconfirmed and its report is the one of the earlier paths; the attempts are only listed."""
        result=self._analyze(segments,spans,printed)
        with patch('scale_validation._equal_pen_detection',return_value=None):before=self._analyze(segments,spans,printed)
        self.assertNotEqual(result['status'],'dimension_checks_passed')
        attempts=result.pop('equal_pen_attempts')
        self.assertEqual(result,before)
        return attempts

    def test_slashes_of_the_line_pen_are_read_only_by_the_last_attempt(self):
        segments,spans,expected=self._one_pen()
        self.assertEqual(dimension_candidates(segments,spans)[0],[])
        result=self._analyze(segments,spans)
        self.assertEqual(result['status'],'dimension_checks_passed')
        self.assertEqual(result['association_variant'],'equal_pen_ticks')
        self.assertEqual(result['equal_pen_ticks']['default_attempt']['status'],'unknown')
        self.assertAlmostEqual(result['mm_per_pdf_point_fitted'],expected,places=3)
        self.assertTrue(result['fit_and_holdout_chains_disjoint'] and result['independent_axes'])

    def test_a_sheet_confirmed_earlier_does_not_enter_the_attempt(self):
        with patch('scale_validation._equal_pen_detection',side_effect=AssertionError('equal pen attempt entered')):
            for kwargs in({},{'text_shift':3.1},{'slash_kink':3.2}):
                segments,spans,_=drawing(**kwargs)
                self.assertEqual(self._analyze(segments,spans)['status'],'dimension_checks_passed')

    def test_contradicting_dimensions_stay_unconfirmed(self):
        # One contradicting label among 23: the outlier tolerance of the other paths would accept it, this attempt does not.
        counts=((3,3,3,3),(3,3,3,3))
        segments,spans,_=self._one_pen(interval_counts=counts,labels={(0,1,0):1300})
        with_pen,pen_spans,_=drawing(interval_counts=counts,labels={(0,1,0):1300})
        self.assertIn('outlier_tolerance',self._analyze(with_pen,pen_spans))
        self.assertTrue(all(a['anchored_conflicts']for a in self._refused(segments,spans)))
        # The two directions of the plan at different scales.
        halved={(1,chain,k):2*(1000+chain*100)for chain in range(4)for k in range(3)}
        segments,spans,_=self._one_pen(interval_counts=counts,labels=halved)
        self._refused(segments,spans)

    def test_printed_scale_and_one_direction_still_block(self):
        segments,spans,_=self._one_pen()
        self._refused(segments,spans,printed=(200,))
        segments,spans,_=self._one_pen(interval_counts=((6,6,6,6),()))
        self._refused(segments,spans,printed=(100,))

    def test_hatch_strokes_on_a_line_without_extension_lines_are_not_ticks(self):
        segments,spans,_=self._one_pen()
        self._refused([q for q in segments if abs(math.dist(q['a'],q['b'])-8.5)>.1],spans)


if __name__=='__main__':unittest.main()
