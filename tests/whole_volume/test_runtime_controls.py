"""Execution policy tests using tiny stand-ins. No atlas weights or scans."""
from copy import deepcopy
import hashlib
from itertools import product
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cortex import anatomy
from cortex.study import runtime_controls as ctl, runtime_equivalence as trial


class Echo:
    calls = []
    change = False
    error = False

    def __init__(self,path,sess_options,providers):
        self.pooled=sess_options.enable_cpu_mem_arena
        self.providers=providers
        self.calls.append(self.pooled)

    def get_providers(self):
        return self.providers

    def run(self,names,inputs):
        if self.error:
            raise ValueError('simulated runtime failure')
        out=np.repeat(inputs['image'],len(anatomy.LABELS),axis=4)
        if self.pooled and self.change:
            out[0,0,0,0,0]=np.nextafter(out[0,0,0,0,0],np.float32(2))
        return [out]


class RuntimeCheck(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        Echo.calls=[]
        Echo.change=Echo.error=False
        self.x=np.ones((1,5,6,7,1),dtype='f')
        self.owner=ctl.Monitor(self.folder,Echo)

    def create(self,owner=None):
        return (owner or self.owner)(str(anatomy.MODEL),sess_options=trial.initial(),
                                     providers=['CPUExecutionProvider'])

    def test_all_layouts(self):
        expected=set()
        for sizes in product(range(128,353,32),repeat=3):
            if math.prod(sizes)<=160*160*128:
                expected.add(sizes)
        self.assertEqual(len(expected),10)
        self.assertEqual(set(trial.SHAPES),expected)
        for sizes in trial.SHAPES:
            self.assertEqual(anatomy._layout(sizes)[0],sizes)
        with self.assertRaises(RuntimeError):
            trial.tag((128,160,192))

    def test_policy(self):
        original=trial.initial()
        alt=trial.allocation(trial.initial())
        self.assertTrue(alt.enable_cpu_mem_arena)
        self.assertFalse(original.enable_cpu_mem_arena)
        self.assertEqual(alt.get_session_config_entry('session.intra_op.allow_spinning'),'0')
        for name in ('graph_optimization_level','execution_mode','enable_mem_pattern',
                     'intra_op_num_threads','inter_op_num_threads'):
            self.assertEqual(getattr(original,name),getattr(alt,name))
        with self.assertRaises(RuntimeError):
            trial.allocation(alt)
        original.intra_op_num_threads=3
        with self.assertRaises(RuntimeError):
            trial.allocation(original)

    def test_restoration(self):
        with self.assertRaisesRegex(RuntimeError,'already active'):
            with ctl.isolated(self.owner):
                with ctl.isolated(self.owner):
                    self.fail()
        self.assertIs(ctl.ort.InferenceSession,ctl.ORIGINAL)

    @patch.object(trial,'SHAPES',((5,6,7),))
    def test_check_before_use(self):
        s=self.create()
        a=s.run(None,{'image':self.x})
        b=s.run(None,{'image':self.x+1})
        self.assertEqual(Echo.calls,[False,True])
        self.assertTrue((a[0]==1).all() and (b[0]==2).all())
        self.assertEqual(set(ctl.checked_trials(self.folder)),{'5x6x7'})
        self.assertEqual(self.owner.encountered,{'5x6x7'})
        self.assertEqual(ctl.checked_trials(self.folder),self.owner.verified)
        another=ctl.Monitor(self.folder,Echo)
        self.create(another).run(None,{'image':self.x})
        self.assertEqual(Echo.calls,[False,True,True])

    @patch.object(trial,'SHAPES',((5,6,7),))
    def test_reject_last_bit(self):
        Echo.change=True
        with self.assertRaisesRegex(RuntimeError,'tile differs'):
            self.create().run(None,{'image':self.x})
        self.assertEqual(list(self.folder.iterdir()),[])

    @patch.object(trial,'SHAPES',((5,6,7),))
    def test_software_failure(self):
        Echo.error=True
        with self.assertRaisesRegex(RuntimeError,'image failure'):
            self.create().run(None,{'image':self.x})
        self.assertFalse(self.owner.verified)

    def test_dispatch(self):
        with self.assertRaises(RuntimeError):
            self.owner('other',sess_options=trial.initial(),providers=['CPUExecutionProvider'])
        with self.assertRaises(RuntimeError):
            self.owner(str(anatomy.MODEL),sess_options=trial.initial(),providers=['CoreMLExecutionProvider'])
        for k in ('dallas','center','clinical','transfer','app'):
            with self.assertRaises(RuntimeError):
                ctl.placement(self.folder,k)
        for k in ctl.ACTIVE:
            self.assertTrue(ctl.placement(self.folder,k)[0].is_relative_to(self.folder))

    def test_reject_bad_tensor(self):
        with self.assertRaisesRegex(RuntimeError,'size'):
            self.create().run(None,{'image':self.x})
        for a in (self.x.astype('d'),self.x[:,:,:1],self.x.ravel(),self.x[:,::-1]):
            with self.assertRaises(RuntimeError):
                ctl.input_key(a)
        q=np.ones((1,5,6,7,len(anatomy.LABELS)),dtype='f')
        q[0,0,0,0,-1]=np.nan
        with self.assertRaisesRegex(RuntimeError,'Nonfinite'):
            trial.tensor_hash([q],(5,6,7))

    def test_proof_integrity(self):
        key=hashlib.sha256(b'echo').hexdigest()
        v=dict(input=key,output=key,elapsed=1.,cpu=2.)
        shape=(128,128,160)
        r=dict(shape=list(shape),original=v,pooled=deepcopy(v))
        trial.validate_pair(r,shape)
        p=self.folder/'receipt.json'
        trial.store(p,r)
        trial.store(p,r)
        r['pooled']['output']='a'*64
        with self.assertRaises(RuntimeError):
            trial.validate_pair(r,shape)
        with self.assertRaises(RuntimeError):
            trial.store(p,r)
        with self.assertRaises(RuntimeError):
            ctl.checked_trials(self.folder)

    def test_missing_method(self):
        with self.assertRaisesRegex(RuntimeError,'has not been preserved'):
            ctl.method(self.folder,'motion')
        self.assertFalse((self.folder/trial.FOLDER).exists())

    @patch.object(trial,'SHAPES',((5,6,7),))
    def test_reject_changed_receipt(self):
        q='a'*64
        trial.store(self.folder/'5x6x7.json',dict(input=q,reference=q,observed='b'*64))
        with self.assertRaisesRegex(RuntimeError,'Invalid equivalence'):
            ctl.Monitor(self.folder,Echo)

    def test_forbid_reuse_before_start(self):
        root=self.folder
        (root/'motion-scores').mkdir()
        (root/'motion-scores'/'index.json').write_text('{}')
        with patch.object(ctl,'method',return_value={'stage':'motion'}):
            with self.assertRaisesRegex(RuntimeError,'predate'):
                ctl.run(root,'motion')

    @patch.object(trial,'SHAPES',((5,6,7),))
    def test_whole_stage_and_resume(self):
        root=self.folder
        folder=root/'motion-scores'
        folder.mkdir()
        def invoke(r,stage,encoder):
            self.assertEqual((r,stage,encoder),(root,'motion',None))
            ctl.ort.InferenceSession.constructor=Echo
            a=ctl.ort.InferenceSession(str(anatomy.MODEL),sess_options=trial.initial(),
                                       providers=['CPUExecutionProvider'])
            a.run(None,{'image':self.x})
            trial.store(folder/'index.json',dict(done=True))
        with patch.object(ctl,'method',return_value={'stage':'motion'}),patch.object(ctl,'invoke',new=invoke):
            ctl.run(root,'motion')
            self.assertEqual(ctl.verify(root,'motion'),1)
            ctl.run(root,'motion')
            (folder/'index.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'receipt'):
                ctl.verify(root,'motion')
            self.assertIs(ctl.ort.InferenceSession,ctl.ORIGINAL)
