"""WHV-T2. Audit the frozen encoder and its matched random control.

Use only for eligible academic research. See docs/whole-volume/transformer-study.md.
Never load an arbitrary serialized model or pass this code an image for clinical use.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import zipfile

import torch

from cortex.study import transformer_encoder as net
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


FOLDER='transformer-weights'
FILE='f22bdbcae26823a9d9e8aee883c6f24386ba4617339c12269848b6666cc62693'
SIZE=362_119_240
SEED=9703
CONDITIONS=('random','pretrained')
PLAN=Path(__file__).resolve().parents[2]/'docs/whole-volume/transformer-study.md'


def identity(state,spec=net.FULL):
    n=net.validate(state,spec)
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update((k+' '+','.join(map(str,v.shape))+'\n').encode('ascii'))
        h.update(v.contiguous().numpy().tobytes(order='C'))
    return dict(tensors=len(state),parameters=n,sha256=h.hexdigest())


def restricted(path):
    # These isolated offline commands run with no parallel readers. Torch imports
    # may register nested and distributed Tensor types. None are needed here.
    existing=torch.serialization.get_safe_globals()
    torch.serialization.clear_safe_globals()
    try:
        require(not torch.serialization.get_safe_globals() and
                not torch.serialization.get_unsafe_globals_in_checkpoint(path),
                'Custom globals prohibited')
        return torch.load(path,weights_only=True,map_location='cpu')
    finally:
        torch.serialization.add_safe_globals(existing)


def release(path):
    require(not path.is_symlink() and path.is_file() and path.stat().st_size==SIZE and
            digest(path)==FILE,'Expected the verified research encoder')
    with zipfile.ZipFile(path) as z:
        entries=z.infolist()
        names={f.filename for f in entries}
        require(len(entries)==len(names)==153 and
                sum(f.file_size for f in entries)==362090865 and
                all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in names)
                and z.testzip() is None,'Unexpected checkpoint layout')
    payload=restricted(path)
    items=payload['state_dict']
    state={k.removeprefix('backbone.'):v for k,v in items.items() if k.startswith('backbone.')}
    require(len(items)==149 and len(state)==137 and net.validate(state)==88340736,
            'Wrong reference network')
    return state


def method():
    return dict(plan=digest(PLAN),source=FILE,seed=SEED,torch=str(torch.__version__),
                verifier=digest(Path(__file__)),encoder=digest(Path(net.__file__)))


def checked_state(folder,key,receipt):
    require(key in CONDITIONS,'Unknown training condition')
    path=folder/(key+'.pt')
    require(not folder.is_symlink() and not path.is_symlink() and path.is_file() and
            path.stat().st_size<400_000_000 and digest(path)==receipt['artifact'],
            'Unexpected encoder artifact')
    state=restricted(path)
    require(identity(state)==receipt['identity'],'Locked tensors differ')
    return state


def compare(model,state,x):
    """Fail on any numerical difference on this fixed CPU build."""
    model.load_state_dict(state,strict=True)
    model.eval()
    replay=net.Encoder(state)
    with torch.no_grad():
        y,blocks=model(x)
        z,stages=replay.tokens(x,intermediate=True)
    require(len(blocks)==len(stages)==12 and y.shape==z.shape==(1,216,768) and
            all(torch.equal(a,b) for a,b in zip(blocks,stages,strict=True)) and
            torch.equal(y,z),'Encoder differs from the reference')
    difference=float((y[:,0]-y.mean(1)).abs().max().item())
    require(math.isfinite(difference) and difference>0,'Ineffective readout check')
    return dict(blocks=len(blocks),final=list(y.shape),equal=True,
                output=hashlib.sha256(y.contiguous().numpy().tobytes()).hexdigest(),
                first_vs_mean_max=difference)


def create(root,checkpoint):
    import monai,einops
    from monai.networks.nets import ViT

    require((monai.__version__,einops.__version__,str(torch.__version__))==
            ('1.3.2','0.8.1','2.8.0'),'Different initialization environment')
    out=root/FOLDER
    private(out)
    require(not out.is_symlink(),'Unexpected output folder')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model=ViT(in_channels=1,img_size=(96,)*3,patch_size=(16,)*3,hidden_size=768,
              mlp_dim=3072,num_layers=12,num_heads=12,save_attn=True).cpu().eval()
    require(not hasattr(model,'cls_token'),'Expected no separate classification token')
    x=torch.randn((1,1,96,96,96),generator=torch.Generator().manual_seed(9851))
    checks={}
    log=out/'index.json'
    require(not log.is_symlink() and not log.with_suffix('.next').is_symlink(),'Unexpected link')
    for key in CONDITIONS:
        state=dict(model.state_dict()) if key=='random' else release(checkpoint)
        stamp=identity(state)
        parity=compare(model,state,x)
        target=out/(key+'.pt')
        temp=target.with_suffix('.pending')
        require(not temp.is_symlink() and not target.is_symlink(),'Unexpected archive link')
        if not target.exists():
            require(not log.exists(),'Missing saved model')
            with temp.open('wb') as f:
                torch.save(state,f)
            temp.replace(target)
        record=checks[key]=dict(identity=stamp,artifact=digest(target),parity=parity)
        verified=checked_state(out,key,record)
        require(all(torch.equal(v,verified[k]) for k,v in state.items()),'Write mismatch')
        del verified,state
        print('Checked',key,stamp,parity,flush=True)
    require(checks['random']['identity']!=checks['pretrained']['identity'] and
            checks['random']['parity']['output']!=checks['pretrained']['parity']['output'],
            'Both models are the same')
    receipt=dict(method=method(),monai=monai.__version__,einops=einops.__version__,checks=checks)
    if not log.exists():
        write_json(log,receipt)
    require(read(log)==receipt,'Model verification differs from previous run')


def load(root):
    out=root/FOLDER
    path=out/'index.json'
    require(not out.is_symlink() and not path.is_symlink(),'Unexpected model location')
    receipt=read(path)
    require(receipt['method']==method() and set(receipt['checks'])==set(CONDITIONS)
            and (receipt['monai'],receipt['einops'])==('1.3.2','0.8.1'),
            'Unverified encoder configuration')
    return {k:net.Encoder(checked_state(out,k,receipt['checks'][k])) for k in CONDITIONS}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('checkpoint',type=Path)
    args=cli.parse_args()
    create(args.root,args.checkpoint)
