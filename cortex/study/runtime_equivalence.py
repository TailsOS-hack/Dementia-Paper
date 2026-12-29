"""Check FP32 CPU segmentation identity when changing allocation and worker waiting.

Dedicated study subprocess only. No new graph, weights, provider, thread count,
precision, geometry, source images, or scientific thresholds.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from itertools import product
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort

from cortex import anatomy
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest


FOLDER = 'runtime-equivalence'
SEED = 127398
THREADS = 6
BUDGET = 160 * 160 * 128
SHAPES = tuple(s for s in product(range(128, BUDGET//(128*128)+1, 32),repeat=3)
               if math.prod(s) <= BUDGET)


def guard(value, message):
    # A ValueError can be interpreted as an unsupported MRI by the calling study.
    if not value:
        raise RuntimeError(message)


def tag(s):
    guard(s in SHAPES,'Unverified tile size')
    return 'x'.join(map(str,s))


def version():
    model=digest(anatomy.MODEL)
    guard(model==anatomy.MODEL_DIGEST and (os.cpu_count() or 1)>=THREADS,
          'Unrecognized atlas or insufficient processors')
    guard(ort.__version__=='1.23.2','Runtime differs from the study environment')
    return dict(implementation=digest(Path(__file__)),anatomy=digest(Path(anatomy.__file__)),
                atlas=model,runtime=ort.__version__,numpy=np.__version__,seed=SEED,
                provider='CPUExecutionProvider',threads=THREADS,machine=platform.machine(),
                system=platform.system(),release=platform.release(),python=platform.python_version())


def initial():
    o=ort.SessionOptions()
    o.enable_cpu_mem_arena=False
    o.enable_mem_pattern=False
    o.intra_op_num_threads=THREADS
    o.inter_op_num_threads=1
    return o


def allocation(o):
    guard(not o.enable_cpu_mem_arena and not o.enable_mem_pattern and
          o.intra_op_num_threads==THREADS and o.inter_op_num_threads==1 and
          o.execution_mode==ort.ExecutionMode.ORT_SEQUENTIAL and
          o.graph_optimization_level==ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
          'Session settings differ from the original')
    o.enable_cpu_mem_arena=True
    o.add_session_config_entry('session.intra_op.allow_spinning','0')
    return o


def tensor_hash(out,shape):
    guard(isinstance(out,list) and len(out)==1,'Output count mismatch')
    a=out[0]
    guard(a.shape==(1,*shape,len(anatomy.LABELS)) and a.dtype==np.float32 and
          a.flags.c_contiguous,'Output format mismatch')
    # Hash every byte. Check finiteness in bounded memory.
    for plane in a[0]:
        guard(np.isfinite(plane).all(),'Nonfinite atlas output')
    return hashlib.sha256(a).hexdigest()


def measure(original,shape,seed):
    x=np.random.default_rng(seed).random((1,*shape,1),dtype=np.float32)
    identity=hashlib.sha256(x).hexdigest()
    o=initial()
    if not original:
        allocation(o)
    session=ort.InferenceSession(str(anatomy.MODEL),sess_options=o,
                                 providers=['CPUExecutionProvider'])
    guard(session.get_providers()==['CPUExecutionProvider'],'Unexpected provider')
    begin=time.monotonic()
    cpu=time.process_time()
    result=session.run(None,{'image':x})
    elapsed=time.monotonic()-begin
    cycles=time.process_time()-cpu
    checksum=tensor_hash(result,shape)
    guard(identity==hashlib.sha256(x).hexdigest(),'Atlas input changed')
    return dict(input=identity,output=checksum,elapsed=elapsed,cpu=cycles)


def store(path,entry):
    guard(not path.is_symlink() and not path.with_suffix('.next').is_symlink(),'Unsafe receipt')
    if not path.exists():
        write_json(path,entry)
    guard(read(path)==entry,'Previous runtime receipt differs')


def validate_pair(item,shape):
    a,b=item['original'],item['pooled']
    guard(item['shape']==list(shape) and a['input']==b['input'] and a['output']==b['output'],
          'Changed tile input or output')
    for r in (a,b):
        guard(all(isinstance(r[k],str) and len(r[k])==64 and
                  set(r[k])<=set('0123456789abcdef') for k in ('input','output')),
              'Invalid tile receipt')
        guard(all(0<r[k]<math.inf for k in ('elapsed','cpu')),'Invalid duration')


def inventory(folder):
    method=version()
    guard(read(folder/'method.json')==method,'Different timing or runtime environment')
    records={}
    for shape in SHAPES:
        file=folder/(tag(shape)+'.json')
        guard(file.is_file() and not file.is_symlink(),'Missing trial')
        row=read(file)
        validate_pair(row,shape)
        guard(row['version']==digest(folder/'method.json'),'Trial under different settings')
        records[tag(shape)]=digest(file)
    return dict(environment=method,trials=records)


def benchmark(root):
    out=root/FOLDER
    private(out)
    guard(not out.is_symlink(),'Invalid output location')
    store(out/'method.json',version())
    for j,shape in enumerate(SHAPES):
        path=out/(tag(shape)+'.json')
        if not path.exists():
            record=dict(shape=list(shape),version=digest(out/'method.json'))
            for name in (('original','pooled') if j%2==0 else ('pooled','original')):
                record[name]=measure(name=='original',shape,SEED+j)
                gc.collect()
            validate_pair(record,shape)
            store(path,record)
        item=read(path)
        validate_pair(item,shape)
        print('Equal FP32 output',tag(shape),
              'wall',[round(item[k]['elapsed'],2) for k in ('original','pooled')],
              'CPU',[round(item[k]['cpu'],2) for k in ('original','pooled')],flush=True)
    store(out/'verification.json',inventory(out))
    print(len(SHAPES),'tile layouts checked. Private verification SHA-256',
          digest(out/'verification.json'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    benchmark(cli.parse_args().root)
