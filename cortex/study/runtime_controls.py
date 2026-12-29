"""Verified CPU allocator and worker policy for serial technical comparisons.

Run this module only in an isolated study process. Scientific entry points and
their own receipts are unchanged. Private runtime checks are stored separately.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cortex import anatomy
from cortex.study import runtime_equivalence as trial
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest


guard = trial.guard
ORIGINAL = ort.InferenceSession
SPEC = Path(__file__).resolve().parents[2]/'docs'/'whole-volume'/'cpu-runtime.md'
ACTIVE = ('motion','temple','hongkong','stress')


def placement(root, stage):
    guard(stage in ACTIVE, 'Study not permitted for a runtime change')
    if stage=='motion':
        return root/'motion-scores','index.json'
    if stage=='stress':
        return root/'transfer'/stage,'index.json'
    return root/'g1'/stage,None


def input_key(image):
    guard(isinstance(image,np.ndarray) and image.ndim==5 and image.shape[0]==image.shape[-1]==1
          and image.dtype==np.float32 and image.flags.c_contiguous and
          image.shape[1:4] in trial.SHAPES, 'Unexpected segmentation tile')
    return hashlib.sha256(image).hexdigest()


def checked_outputs(outputs, inputs, shape, original):
    before = input_key(inputs['image'])
    result = original().run(None, inputs)
    reference = trial.tensor_hash(result, shape)
    guard(input_key(inputs['image'])==before,'Original session changed the tile')
    del result
    gc.collect()
    out = outputs()
    observed = trial.tensor_hash(out, shape)
    guard(input_key(inputs['image'])==before and observed==reference,
          'First real tile differs between CPU settings')
    return out, dict(input=before,reference=reference,observed=observed)


def checked_trials(folder):
    found={}
    for p in sorted(folder.glob('*.json')):
        name = p.stem
        guard(name in {trial.tag(s) for s in trial.SHAPES} and name not in found and
              not p.is_symlink(), 'Unexpected check record')
        x=read(p)
        guard(set(x)=={'input','reference','observed'} and x['reference']==x['observed'] and
              all(isinstance(v,str) and len(v)==64 and set(v)<=set('0123456789abcdef')
                  for v in x.values()),'Invalid equivalence receipt')
        found[name]=digest(p)
    return found


class CheckedSession:
    def __init__(self, owner, path, options, providers):
        self.owner=owner
        self.path=path
        self.options=trial.allocation(options)
        self.providers=providers
        self.session=None

    def make(self, options):
        out=self.owner.constructor(self.path, sess_options=options, providers=self.providers)
        guard(out.get_providers()==self.providers,'Unexpected execution provider')
        return out

    def run(self, names, inputs):
        try:
            return self.execute(names, inputs)
        except ValueError as e:
            raise RuntimeError('Session validation must not be treated as an image failure') from e

    def execute(self, names, inputs):
        guard(names is None and set(inputs)=={'image'},'Unexpected graph interface')
        a=inputs['image']
        guard(a.ndim==5 and a.shape[0]==a.shape[-1]==1 and a.dtype==np.float32 and
              a.flags.c_contiguous, 'Unexpected array layout')
        shape=a.shape[1:4]
        name=trial.tag(shape)
        self.owner.encountered.add(name)

        def call():
            if self.session is None:
                self.session=self.make(self.options)
            return self.session.run(names,inputs)

        if name in self.owner.verified:
            return call()
        out, proof = checked_outputs(call,inputs,shape,lambda:self.make(trial.initial()))
        target=self.owner.folder/(name+'.json')
        trial.store(target,proof)
        self.owner.verified[name]=digest(target)
        print('First real tile under both policies matched exactly',name,flush=True)
        return out


class Monitor:
    def __init__(self, folder, constructor=ORIGINAL):
        self.folder = folder
        self.constructor = constructor
        self.verified = checked_trials(folder)
        self.encountered = set()

    def __call__(self,path,*,sess_options,providers):
        guard(path==str(anatomy.MODEL) and providers==['CPUExecutionProvider'],
              'Only the original CPU atlas is permitted')
        try:
            return CheckedSession(self,path,sess_options,providers)
        except ValueError as e:
            raise RuntimeError('Unexpected session arguments') from e


@contextmanager
def isolated(monitor):
    guard(ort.InferenceSession is ORIGINAL, 'A session wrapper is already active')
    try:
        ort.InferenceSession=monitor
        yield
        guard(ort.InferenceSession is monitor, 'Session factory changed during execution')
    finally:
        ort.InferenceSession=ORIGINAL


def method(root,stage):
    from cortex.study import age_replay, motion_score, norm_score, transfer_challenge
    placement(root,stage)
    folder=root/trial.FOLDER
    record=folder/'verification.json'
    pin=root/'runtime-verified.sha256'
    guard(record.is_file() and not record.is_symlink() and pin.is_file() and not pin.is_symlink()
          and digest(record)==pin.read_text().strip() and read(record)==trial.inventory(folder),
          'Runtime verification has not been preserved')
    return dict(mode='CPU arena, no intra-op spinning',stage=stage,proof=digest(record),
                method=digest(Path(__file__)),protocol=digest(SPEC),code={
                k.__name__:digest(Path(k.__file__)) for k in
                (age_replay,motion_score,norm_score,transfer_challenge)})


def outputs(root,stage):
    folder,index=placement(root,stage)
    if index is not None:
        return digest(folder/index)
    return digest(root/'age-replay'/stage/'manifest.json')


def invoke(root,stage,encoder):
    from cortex.study import age_replay, motion_score, transfer_challenge
    if stage=='motion':
        motion_score.score(root,root/'motion-scores')
    elif stage=='stress':
        transfer_challenge.process(root,stage,encoder)
    else:
        age_replay.capture(root,stage)


def verify(root,stage):
    destination=root/trial.FOLDER/stage
    start=destination/'method.json'
    done=destination/'complete.json'
    checks=checked_trials(destination/'checks')
    guard(checks and read(start)==method(root,stage) and
          read(done)==dict(method=digest(start),checks=checks,output=outputs(root,stage)),
          'Missing or changed study runtime receipt')
    return len(checks)


def run(root,stage,encoder=None):
    out,_=placement(root,stage)
    guard((stage=='stress')==(encoder is not None), 'Only the stress stage needs an encoder')
    setup=method(root,stage)
    dest=root/trial.FOLDER/stage
    start=dest/'method.json'
    folder=dest/'checks'
    private(folder)
    guard(not dest.is_symlink() and not folder.is_symlink() and
          (start.exists() or (not list(out.glob('*.json')) and not list(folder.iterdir()))),
          'Prior outputs predate the runtime checks')
    trial.store(start,setup)
    monitor=Monitor(folder)
    with isolated(monitor):
        invoke(root,stage,encoder)
    guard(checked_trials(folder)==monitor.verified and monitor.verified and
          monitor.encountered<=set(monitor.verified) and setup==method(root,stage),
          'Incomplete or changed study runtime')
    trial.store(dest/'complete.json',
                dict(method=digest(start),checks=monitor.verified,output=outputs(root,stage)))
    print(stage,verify(root,stage),'real tile shapes verified under both CPU policies')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=ACTIVE)
    parser.add_argument('--encoder',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    run(args.root,args.stage,args.encoder)
