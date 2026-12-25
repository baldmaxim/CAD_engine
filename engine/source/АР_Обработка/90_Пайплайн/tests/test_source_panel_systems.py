"""Synthetic adversarial checks plus raw-source provenance/invariance checks."""
import sys,math,json,gzip,copy,random,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pipeline
import numpy as np
from shapely.geometry import shape,LineString
from shapely.ops import unary_union
from source_panel_systems import detect
OUT=Path(__file__).parent

def source(points,key,closed=False):return {'source_path':key,'part':0,'points':points,'closed':closed}
def fixture(caps=2,wicket=True):
    rows=[source([[0,0],[3000,0]],1),source([[3000,50],[0,50]],2)]
    if caps>=1:rows.append(source([[0,50],[0,0]],3))
    if caps>=2:rows.append(source([[3000,0],[3000,50]],4))
    if wicket:
        pts=[[2000-900*math.cos(t),25-900*math.sin(t)]for t in np.linspace(0,math.pi/2,8)]
        rows.extend([source(pts,5),source([[2000,25],[2000,-875]],6)])
    return rows
def support(rows,one=False):
    result=copy.deepcopy(rows)+[source([[0,-150],[0,0]],91)]
    if not one:result.append(source([[3000,-150],[3000,0]],92))
    return result
LABEL=[{'text':'EI60','bbox':[1300,100,1400,200]}]

class Synthetic(unittest.TestCase):
    def test_closed_multipart_parent(self):
        d=detect(fixture());self.assertEqual(len(d['systems']),1)
        self.assertEqual(d['systems'][0]['parent_panel']['boundary_status'],'closed_actual_multipart_cycle')
        self.assertEqual(len(d['systems'][0]['embedded_wickets']),1)
    def test_no_parent_no_system(self):self.assertEqual(detect(fixture()[4:])['systems'],[])
    def test_bare_parallel_rails_rejected(self):self.assertEqual(detect(fixture(0,False),spans=LABEL)['systems'],[])
    def test_bare_closed_strip_rejected(self):self.assertEqual(detect(fixture(wicket=False),spans=LABEL)['systems'],[])
    def test_one_independent_support_rejected(self):self.assertEqual(detect(support(fixture(wicket=False),True),spans=LABEL)['systems'],[])
    def test_no_source_label_rejected_without_wicket(self):self.assertEqual(detect(support(fixture(wicket=False)))['systems'],[])
    def test_supported_labelled_strip(self):self.assertEqual(len(detect(support(fixture(wicket=False)),spans=LABEL)['systems']),1)
    def test_missing_leaf_rejected(self):self.assertEqual(detect(fixture()[:-1])['systems'],[])
    def test_unrelated_leaf_rejected(self):
        rows=fixture();rows[-1]['points']=[[2500,25],[2500,-875]];self.assertEqual(detect(rows)['systems'],[])
    def test_no_caps_stays_partial(self):
        d=detect(fixture(0));self.assertEqual(len(d['systems']),1)
        panel=d['systems'][0]['parent_panel'];self.assertEqual(panel['boundary_status'],'partial_actual_lines')
        self.assertIsNone(panel['actual_cycle_geometry_mm']);self.assertFalse(panel['invented_closing_edges'])
    def test_one_cap_stays_partial(self):
        d=detect(fixture(1));self.assertEqual(d['systems'][0]['parent_panel']['boundary_status'],'partial_actual_lines')
    def test_truncated_arc_does_not_get_closed_endpoint(self):
        rows=fixture();rows[-2]['points']=rows[-2]['points'][2:];self.assertEqual(detect(rows)['systems'],[])
    def test_spurious_radial_stub_not_grown(self):
        rows=fixture()+[source([[1100,25],[1300,25]],110)]
        d=detect(rows);self.assertNotIn(110,[p['source_path']for w in d['systems'][0]['embedded_wickets']for p in w['arc_sources']])
    def test_nearby_parallel_annotation_not_frame(self):
        rows=fixture()+[source([[0,350],[3000,350]],111)]
        d=detect(rows);self.assertNotIn(111,[f['source']['source_path']for f in d['systems'][0]['frame_or_guide_evidence']])
    def test_partial_parent_no_leaf_no_system(self):
        self.assertEqual(detect(support(fixture(1,False)),spans=LABEL)['systems'],[])
    def test_nearby_wicket_off_parent_plane_rejected(self):
        rows=fixture()
        for row in rows[-2:]:row['points']=(np.array(row['points'])+[0,60]).tolist()
        self.assertEqual(detect(rows)['systems'],[])
    def test_adjacent_panels_remain_distinct_with_shared_pier(self):
        rows=fixture();second=copy.deepcopy(rows)
        for row in second:
            row['source_path']+=100;row['points']=(np.array(row['points'])+[3300,0]).tolist()
        rows+=second+[source([[3000,-150],[3300,-150],[3300,50],[3000,50],[3000,-150]],700,True)]
        d=detect(rows);self.assertEqual(len(d['systems']),2)
        self.assertEqual(sum(len(s['embedded_wickets'])for s in d['systems']),2)
        self.assertEqual(sum(p['source_path']==700 for p in d['source_parts']),1)
        self.assertTrue(any(c['source']['source_path']==700 for c in d['shared_source_context']))
    def test_layers_of_one_leaf_coalesce(self):
        # Two closed layers (20 + 30 mm) of one leaf share a full long line.
        def layers(offset=0):
            return [source([[0,offset],[3000,offset]],1),source([[0,20+offset],[3000,20+offset]],2),source([[0,50+offset],[3000,50+offset]],3),
                source([[0,offset],[0,20+offset]],4),source([[3000,offset],[3000,20+offset]],5),
                source([[0,20+offset],[0,50+offset]],6),source([[3000,20+offset],[3000,50+offset]],7)]
        d=detect(support(layers()),spans=LABEL)
        self.assertEqual(len(d['systems']),1)
        panel=d['systems'][0]['parent_panel']
        self.assertAlmostEqual(panel['observed_thin_extent_mm'],50,places=3)
        owned=[p['source_path']for p in d['source_parts']]
        self.assertEqual(len(owned),len(set(owned)));self.assertLessEqual(set(range(1,8)),set(owned))
    def test_panels_sharing_only_an_end_are_not_merged(self):
        rows=[source([[0,0],[3000,0]],1),source([[0,50],[3000,50]],2),source([[3000,0],[6000,0]],3),source([[3000,50],[6000,50]],4),
            source([[0,0],[0,50]],5),source([[3000,0],[3000,50]],6),source([[6000,0],[6000,50]],7)]
        with self.assertRaisesRegex(ValueError,'Ambiguous source membership'):
            detect(rows+[source([[0,-150],[0,0]],91),source([[3000,-150],[3000,0]],92),source([[6000,-150],[6000,0]],93)],
                spans=LABEL+[{'text':'EI60','bbox':[4300,100,4400,200]}])
    def test_parallel_panels_with_gap_stay_separate(self):
        rows=fixture();second=copy.deepcopy(rows)
        for row in second:
            row['source_path']+=100;row['points']=(np.array(row['points'])+[0,2000]).tolist()
        self.assertEqual(len(detect(rows+second)['systems']),2)
    def test_duplicate_parent_representation_coalesces(self):
        rows=fixture()+[source([[0,0],[3000,0],[3000,50],[0,50],[0,0]],500,True)]
        d=detect(rows);self.assertEqual(len(d['systems']),1)
        self.assertEqual(len(d['systems'][0]['embedded_wickets']),1)
        self.assertEqual(len(d['systems'][0]['parent_panel']['sources']),5)


if __name__=='__main__':unittest.main()
