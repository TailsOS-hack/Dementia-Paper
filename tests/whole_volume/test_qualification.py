"""Synthetic custody tests. No provider access, imaging or outcome files."""
import unittest
import hashlib
from cortex.study.qualification import preflight,disclosure,REVIEWS


def scan(key='person',day=0,site='one',role='development',series='alpha',**extra):
    return dict(person=key,site=site,institution=site,role=role,day=day,series=series,
                source='original',local_key=key,linkage_verified=True,permission_verified=True,
                blind_quality=2,complete_t1=True,structural_3d=True,
                pixel_digest=hashlib.sha256((key+series).encode()).hexdigest(),**extra)


def visit(day,status='normal',cause='none',key='person'):
    return dict(person=key,day=day,cognitive_status=status,etiology=cause,
                mci_defined=status=='MCI',verified_reference=True)


def assess(scans,visits,**overrides):
    opts=dict(aliases={'original':'new-cohort'},blocked_people=set(),blocked_pixels=set(),
              reviews={k:hashlib.sha256(k.encode()).hexdigest() for k in REVIEWS})
    return preflight(scans,visits,**{**opts,**overrides})


class CustodyTests(unittest.TestCase):
    def test_protect_earliest_mci(self):
        scans=[scan(),scan(day=200,series='later')]
        visits=[visit(200,'dementia','AD'),visit(-6,'MCI','uncertain'),visit(6)]
        r=assess(scans,visits)
        self.assertEqual(len(r['primary_private']),1)
        self.assertEqual(r['primary_private'][0]['group'],'MCI')
        self.assertEqual(r['same_index_90'],1)
        self.assertEqual(r['unique_people'],1)
        self.assertFalse(r['minimum_institutions'])

    def test_no_future_substitution(self):
        scans=[scan(),scan(day=200,series='later')]
        visits=[visit(0,'dementia','mixed'),visit(40),visit(200,'dementia','AD')]
        self.assertEqual(assess(scans,visits)['excluded']['outside_endpoint'],1)
        a=assess(scans,[visit(-120),visit(200)])
        self.assertEqual(a['same_index_90'],0)
        self.assertEqual(a['primary_private'][0]['series'],'alpha')
        self.assertEqual(assess(scans,[visit(0),visit(0,'dementia','AD')])['excluded']
                         ['conflicting_same_day_reference'],1)

    def test_blind_tie_break(self):
        scans=[scan(),dict(scan(series='beta'),blind_quality=3)]
        self.assertEqual(assess(scans,[visit(180)])['primary_private'][0]['series'],'beta')
        self.assertEqual(assess(scans,[visit(181)])['excluded']['outside_window'],1)
        self.assertEqual(assess(scans,[])['excluded']['no_assessment'],1)

    def test_overlap_and_permissions(self):
        for root in ('doi:10.7910/DVN/29352','Besga','Harvard 29352','ds007561','ds004712','ds003592'):
            v=assess([scan()],[visit(0)],aliases={'original':root})
            self.assertEqual(len(v['primary_private']),0)
        for options in [dict(blocked_people={'person'}),dict(blocked_pixels={scan()['pixel_digest']})]:
            self.assertFalse(assess([scan()],[visit(0)],**options)['primary_private'])
        with self.assertRaises(ValueError):
            assess([scan()],[visit(0)],reviews={})
        with self.assertRaises(ValueError):
            assess([dict(scan(),permission_verified=False)],[visit(0)])
        with self.assertRaises(ValueError):
            assess([scan(),dict(scan('other',series='beta'),pixel_digest=scan()['pixel_digest'])],[])
        cross=assess([scan(),scan(site='two',series='new',role='external')],[visit(0)])
        self.assertEqual(cross['excluded']['multiple_partitions'],1)

    def test_all_pilot_and_technical_releases(self):
        for label in ('007857','004173','004332','004856','004711','005123','004718','003592','004712','007561'):
            path='https://doi.org/10.18112/openneuro.ds'+label+'.v2.1.0'
            self.assertFalse(assess([scan()],[visit(0)],aliases={'original':path})['primary_private'])
        for label in ('MR-ART','Le Petit Prince Hong Kong','dcm_qa_ge','dfsp-spirit/sub-01',
                      'dcm_qa_philips_enh','Dallas Lifespan Brain Study','MNI-152',
                      'CoBrALab/atlases','Winterburn atlas','5-atlas-subcortical',
                      'doi:10.1038/sdata.2018.107','doi:10.1016/j.neuroimage.2013.02.003',
                      '10.25452/figshare.plus.26075713.v1','10.1038/s41597-025-04586-9',
                      'ＢＭＣＢＲ','Beijing MRI Center for Brain Research',
                      'A paired dataset of multi-modal MRI at 3 Tesla and 7 Tesla'):
            s=dict(scan(),source=label)
            r=assess([s,scan(series='later')],[visit(0)],aliases={label:'unknown','original':'fresh'})
            self.assertEqual(r['excluded']['historical_or_pretraining_overlap'],1)
        self.assertEqual(len(assess([scan()],[visit(0)],aliases={'original':'研究中心'})['primary_private']),1)
        self.assertFalse(assess([scan()],[visit(0)],aliases={'original':'ＤＳ００７８５７'})['primary_private'])
        with self.assertRaises(ValueError):
            assess([scan()],[visit(0)],aliases={'original':'---'})

    def test_equivalent_provider_aliases_share_a_crosswalk(self):
        first=scan()
        later=dict(scan(key='other',series='second'),local_key='person',source='second_source')
        with self.assertRaises(ValueError):
            assess([first,later],[],aliases={'original':'New Cohort','second_source':'new-Cohort'})

    def test_no_automatic_release(self):
        scans=[]
        visits=[]
        for site in range(4):
            for case in [True,False]:
                key=str((site,case))
                scans.append(scan(key,site=str(site),series=key,role='development' if site<2 else 'external'))
                visits.append(visit(0,'dementia' if case else 'normal','AD' if case else 'none',key))
        r=assess(scans,visits)
        self.assertTrue(r['minimum_institutions'])
        self.assertTrue(disclosure(r,5)['requires_suppression'])
        self.assertFalse(disclosure(r,5)['external_release_allowed'])
        self.assertFalse(r['authorized_to_train'])
        self.assertFalse(disclosure(r,1)['incomplete_site_strata'])
        extra=scan('third',site='extra',series='third',role='external')
        check=assess(scans+[extra],visits+[visit(0,key='third')])
        self.assertTrue(check['minimum_institutions'])
        self.assertTrue(disclosure(check,1)['incomplete_site_strata'])
        self.assertFalse(check['external_release_allowed'])
        scans[5]['institution']='0'
        with self.assertRaises(ValueError):
            assess(scans,visits)


if __name__=='__main__':
    unittest.main()
