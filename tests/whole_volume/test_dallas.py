"""Entirely synthetic visit, workbook, laterality and rejection checks."""
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from cortex.study import dallas_fetch as src,dallas_tables as tables,dallas_score as score


def path(w,r=1):
    return f'sub-S/ses-wave{w}/anat/sub-S_ses-wave{w}_acq-MPRAGE_run-{r}_T1w.nii.gz'


class DallasChecks(unittest.TestCase):
    def test_exact_visit_crosswalk(self):
        person=dict(participant_id='sub-S',AgeMRI_W1='71',AgeMRI_W2='n/a',AgeMRI_W3='80')
        _,pairs=src.select([person],[path(3),path(1),path(1,2)])
        self.assertEqual([a[0][1] for a in pairs],[1,3])
        for invalid in ([path(1),path(3),path(3)],[path(1),path(2),path(3)],[path(3)]):
            with self.assertRaises(ValueError):
                src.select([person],invalid)
        with self.assertRaises(ValueError):
            src.select([person,person],[path(1),path(3)])

    def test_visit_guard_uses_published_lag(self):
        row={'S#':1,'Amyloid':1,'Wave':1,'MRItoAmyloid':-.2,'GlobalSUVR':1.25}
        who={1:dict(AgeMRI_W1='72',AgePETAmy_W1='71')}
        kept=tables.select(1,[row],'amyloid',who)
        self.assertEqual(kept[1],dict(years=.2,value=1.25))
        for change in ({'Wave':2},{'Amyloid':3},{'MRItoAmyloid':4},
                       {'GlobalSUVR':0},{'GlobalSUVR':float('nan')},{'S#':2}):
            with self.assertRaises(ValueError):
                tables.select(1,[{**row,**change}],'amyloid',who)
        with self.assertRaises(ValueError):
            tables.select(1,[row,row],'amyloid',who)

    def test_temporal_field_not_cortical_global(self):
        r={'S#':1,'Tau':1,'Wave':2,'MRItoTau':.6,'GlobalSUVR':2,'TemporalMetaSUVR':1.2}
        who={1:dict(AgeMRI_W2='68',AgePETTau_W2='68')}
        self.assertEqual(tables.select(2,[r],'tau',who)[1]['value'],1.2)

    def test_distinct_roi_labels_and_voxel_sizes(self):
        raw=np.array([17,17,53,4,4,43,5,0],dtype='uint8').reshape((2,2,2))
        self.assertEqual(set(tables.TARGETS),set(score.REGIONS))
        v=score.physical(raw,np.diag([1.,1.5,-1.,1.]))
        self.assertEqual(v['Hippocampus'],[3.,1.5])
        self.assertEqual(v['LatVent'],[3.,1.5])
        self.assertEqual(v['InfLatVent'],[1.5,0.])
        self.assertEqual(v['Amygdala'],[0.,0.])

    def test_unresolved_axes_never_scored(self):
        with patch.object(score.harmony_prepare,'volume') as loader:
            r=score.process(Path('unused'),{'axes':False},None)
        loader.assert_not_called()
        self.assertFalse(r['accepted'])
        r.update(digest='a',proof='b')
        score.verify_case(r,{'digest':'a'},'b')
        for change in ({'digest':'z'},{'proof':'c'},{'p':.6}):
            with self.assertRaises(ValueError):
                score.verify_case({**r,**change},{'digest':'a'},'b')

    def test_missing_plane_blocks_cached_case(self):
        r=dict(digest='a',proof='c',p=.4,parity=0.,accepted=True,
               coverage={'acquired':100,'covered':90,'brain':90})
        src=dict(digest='a',planes=100)
        score.verify_case(r,src,'c')
        for change in ({'acquired':99},{'covered':89}):
            invalid={**r,'coverage':{**r['coverage'],**change}}
            with self.assertRaises(ValueError):
                score.verify_case(invalid,src,'c')


if __name__=='__main__':
    unittest.main()
