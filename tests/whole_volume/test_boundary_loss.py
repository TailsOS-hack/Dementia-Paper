"""Controlled cuts on synthetic fixed labels. No MRI or model results."""
import itertools
import math
import unittest
from copy import deepcopy

import numpy as np

from cortex.study import boundary_loss as loss


def example():
    labels = np.zeros((24,30,29),np.uint8)
    labels[3:20,7:25,3:23] = 2
    labels[5:22,11:23,7:20] = 8
    labels[2,12:18,7:17] = 18
    labels[9:11,14:22,2:26] = 17
    labels[12:15,9:21,11:21] = 24
    mat = np.diag([1.3,1.1,.87,1.])
    mat[:3,3] = [6,-10,3]
    return labels,mat


def reorient(labels,frame,order,signs):
    # Map a transformed coordinate to the original, including the translated origin.
    matrix = np.zeros((4,4))
    matrix[3,3] = 1
    for j,k in enumerate(order):
        matrix[k,j] = signs[j]
        if signs[j]<0:
            matrix[k,3] = labels.shape[k]-1
    field = labels.transpose(order)[tuple(slice(None,None,s) for s in signs)]
    return field,np.einsum('ij,jk->ik',frame,matrix,optimize=False)


class Boundary(unittest.TestCase):
    def test_geometry(self):
        x,a = example()
        q = loss.measure(x,a,True)
        self.assertEqual(q['total'],int((x>0).sum()))
        self.assertEqual(q['flagged'],[])
        for k,f in q['faces'].items():
            self.assertEqual(f['original']['voxels'],0)
            self.assertEqual(f['original']['dominant'],'none')
            for c in f['crops']:
                t = c['permille']
                axis = f['axis']
                moved = x.swapaxes(0,axis)
                if f['side']==1:
                    moved = moved[::-1]
                d = 0
                while np.count_nonzero(moved[:d])*1000<t*q['total']:
                    d += 1
                self.assertEqual(d,c['depth'])
                self.assertEqual(c['lost'],np.count_nonzero(moved[:d]))
                self.assertEqual(c['remaining'],np.count_nonzero(moved[d:]))
                self.assertEqual(c['face']['voxels'],np.count_nonzero(moved[d]))
                self.assertGreaterEqual(c['fraction'],t/1000)
                self.assertAlmostEqual(c['depth_mm'],d*a[axis,axis])
                area = math.prod(a[i,i] for i in range(3) if i!=axis)
                self.assertAlmostEqual(c['face']['mm2'],area*np.count_nonzero(moved[d]))

    def test_permutations(self):
        field,frame = example()
        for cut in (False,True):
            x = field.copy()
            if cut:
                x[-1,1:26,3:16] = 16
            ref = loss.measure(x,frame,not cut)
            for swap in itertools.permutations(range(3)):
                for signs in itertools.product([-1,1],repeat=3):
                    v,a = reorient(x,frame,swap,signs)
                    q = loss.measure(v,a,not cut)
                    self.assertEqual(q['flagged'],ref['flagged'])
                    self.assertEqual(q['direction'],ref['direction'])
                    for key,d in q['faces'].items():
                        oracle = ref['faces'][key]
                        self.assertEqual(d['original']['histogram'],oracle['original']['histogram'])
                        self.assertAlmostEqual(d['original']['mm2'],oracle['original']['mm2'])
                        for u,w in zip(d['crops'],oracle['crops'],strict=True):
                            self.assertEqual(u['depth'],w['depth'])
                            self.assertEqual(u['face']['histogram'],w['face']['histogram'])
                            self.assertAlmostEqual(u['face']['mm2'],w['face']['mm2'])
                            self.assertEqual(u['face']['flagged'],w['face']['flagged'])

    def test_threshold_and_ties(self):
        x,a = example()
        x[0,3:13,4:22] = 16
        x[-1,3:13,4:22] = 3
        x[-1,3:8,4:22] = 7
        q = loss.measure(x,np.eye(4),False)
        self.assertEqual(q['peak'],180.)
        self.assertEqual(q['flagged'],['inferior','superior'])
        self.assertEqual(q['direction'],'tie')
        self.assertEqual(q['faces']['superior']['original']['dominant'],'tie')
        self.assertEqual(q['faces']['inferior']['original']['dominant'],'brainstem')
        self.assertFalse(q['faces']['left']['crops'])
        with self.assertRaises(ValueError):
            loss.measure(x,np.eye(4),True)
        x[0,3,4] = 0
        x[-1,3,4] = 0
        self.assertEqual(loss.measure(x,np.eye(4),True)['peak'],179.)

    def test_oblique_field(self):
        x,a = example()
        x[:,0,:] = 7
        angle = math.radians(27.)
        oblique = np.array([[math.cos(angle),0.,math.sin(angle),0.],[0.,1.,0.,0.],
                            [-math.sin(angle),0.,math.cos(angle),0.],[0.,0.,0.,1.]])
        q = loss.measure(x,np.einsum('ij,jk->ik',oblique,a),False)
        self.assertAlmostEqual(q['faces']['right']['geometry']['angle'],27)
        self.assertEqual(q['direction'],'posterior')
        self.assertAlmostEqual(q['peak'],24*29*1.3*.87)
        self.assertEqual(q['dominant'],'cerebellum')

    def test_aggregate(self):
        x,a = example()
        good = loss.measure(x,a,True)
        x[:,0,:] = 3
        bad = loss.measure(x,a,False)
        r = loss.summarize([good,bad,good])
        self.assertEqual((r['failed'],r['accepted'],r['number_of_faces']),(1,2,18))
        self.assertEqual(r['maximum_region'],{'cerebral':1})
        self.assertEqual(r['original_flags'],1)
        self.assertAlmostEqual(r['eight_region_fraction']['mean'],1.)
        for u in r['challenges']:
            self.assertEqual(u['crops'],12)
            self.assertEqual(sum(u['warning_counts']),2)
            self.assertEqual(sum(n*k for k,n in enumerate(u['warning_counts'])),u['warnings'])
            self.assertAlmostEqual(sum(v['warnings'] for v in u['axes'].values())/12,u['fraction'])
        self.assertFalse(loss.summarize([bad])['challenges'])
        self.assertIsNone(loss.summarize([]))

    def test_failures(self):
        x,a = example()
        for image in (np.zeros_like(x),x.astype(float),np.full_like(x,99),x[0]):
            with self.assertRaises(ValueError):
                loss.measure(image,a,True)
        with self.assertRaises(ValueError):
            loss.measure(x,np.zeros((4,4)),True)
        with self.assertRaises(ValueError):
            loss.measure(x,a,False)
        with self.assertRaises(ValueError):
            loss.measure(x,a,1)
        with self.assertRaises(ValueError):
            loss.cropping(x,np.count_nonzero(x,axis=(1,2)),int(np.count_nonzero(x)),{},0)

    def test_misordered_records(self):
        x,a = example()
        q = loss.measure(x,a,True)
        other = deepcopy(q)
        other['faces']['inferior']['crops'].reverse()
        with self.assertRaises(ValueError):
            loss.challenge([q,other])

    def test_removing_surface_may_not_trigger(self):
        x = np.zeros((38,38,38),np.uint8)
        x[2:36,17:21,17:21] = 2
        q = loss.measure(x,np.eye(4),True)
        for c in q['faces']['superior']['crops']:
            self.assertGreater(c['lost'],0)
            self.assertFalse(c['face']['flagged'])


class Recalculation(unittest.TestCase):
    def specimen(self):
        from cortex.study import boundary_study as runner
        data = []
        for g in runner.prep.GROUPS:
            for t in ('accepted','accepted','margin','intake','other','accepted'):
                hit = t=='accepted'
                entry = dict(i=len(data),origin=dict(center=g,y=int(len(data)%2==0)),accepted=hit)
                if not hit:
                    entry['stage'] = 'intake' if t=='intake' else 'anatomy'
                    entry['failure'] = runner.REASON if t=='margin' else 'artificial'
                data.append(entry)
        return data

    def test_altered_boundary(self):
        from cortex.study import boundary_check as check
        field = loss.measure(*example(),True)
        self.assertEqual(check.record(field),24)
        for field_name,target in [('remaining',0),('depth',0),('fraction',1.0),('preceding_loss',10**8)]:
            with self.subTest(name=field_name):
                v = deepcopy(field)
                v['faces']['inferior']['crops'][0][field_name] = target
                with self.assertRaises(ValueError):
                    check.record(v)
        for name,value in [('histogram',{'24':5}),('mm2',-1),('dominant','test'),('flagged',True)]:
            with self.subTest(name=name):
                v = deepcopy(field)
                v['faces']['anterior']['original'][name] = value
                with self.assertRaises(ValueError):
                    check.record(v)

    def test_altered_summary(self):
        from cortex.study import boundary_check as check, boundary_study as runner
        rows = self.specimen()
        x,a = example()
        ok = loss.measure(x,a,True)
        x[0,1:29,:] = 24
        no = loss.measure(x,a,False)
        records = {r['i']:ok if r['accepted'] else no for r in rows if runner.reason(r) in runner.STAGES}
        v = runner.report(rows,records)
        out = check.check(rows,records,v)
        self.assertEqual(out['controlled_cuts'],162)
        self.assertEqual(out['original_faces'],72)
        for k in ('margin','other','accepted','n','intake','attainable','after_intake'):
            u = deepcopy(v)
            u['COB']['flow']['AD'][k] = -1
            with self.assertRaises(ValueError):
                check.check(rows,records,u)
        for key in ('fraction','warnings','crops','people','permille'):
            u = deepcopy(v)
            u['all']['measures']['challenges'][1][key] = -1
            with self.assertRaises(ValueError):
                check.check(rows,records,u)

    def test_private_roundtrip(self):
        from contextlib import ExitStack
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from cortex.study import boundary_study as runner,boundary_check as check
        from cortex.study.cache import write_json
        from cortex.study.overlap import read
        rows = self.specimen()
        records = [object() if r['accepted'] else None for r in rows]
        source,affine = example()
        bad = source.copy()
        bad[-1,2:22,:] = 8
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root = Path(tmp)
            stack.enter_context(patch.object(runner,'source',return_value=(rows,records)))
            stack.enter_context(patch.object(runner,'method',return_value={'synthetic':True}))
            margin = stack.enter_context(patch.object(runner,'observe',return_value=(bad,affine)))
            good = stack.enter_context(patch.object(runner.archive,'load',return_value=(source,affine,None,None)))
            for _ in range(2):
                for k in runner.STAGES:
                    runner.stage(root,k)
                runner.finalize(root)
                check.run(root)
            self.assertEqual((good.call_count,margin.call_count),(9,3))
            path = root/runner.FOLDER/'accepted/000.json'
            entry = read(path)
            entry['summary']['eligible'] = False
            write_json(path,entry)
            with self.assertRaises(ValueError):
                check.run(root)

    def test_rejection_must_repeat(self):
        from contextlib import ExitStack
        from pathlib import Path
        from types import SimpleNamespace
        import tempfile
        from unittest.mock import patch
        from cortex.study import boundary_study as runner
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root = Path(tmp)
            f = root/'bl-development/images/0007.nii'
            f.parent.mkdir(parents=True)
            f.write_bytes(b'artificial')
            row = dict(accepted=False,stage='anatomy',failure=runner.REASON,
                       origin=dict(index=7,digest=runner.digest(f),center='COB',issues=[]))
            x,a = example()
            stack.enter_context(patch.object(runner.brainlat_audit,'verify_header',return_value=x.transpose()))
            stack.enter_context(patch.object(runner.harmony_prepare,'volume',return_value=(x,a)))
            stack.enter_context(patch.object(runner.scan,'isolate',return_value=SimpleNamespace(original_labels=x)))
            for reason in [None,ValueError('different reason'),ValueError(runner.REASON)]:
                with patch.object(runner.geometry,'prepare',side_effect=reason):
                    if reason and str(reason)==runner.REASON:
                        self.assertIs(runner.observe(root,row)[0],x)
                    else:
                        with self.assertRaises(ValueError):
                            runner.observe(root,row)
            row['origin']['issues'].append('exclude')
            with self.assertRaises(ValueError):
                runner.observe(root,row)
