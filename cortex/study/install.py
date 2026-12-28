"""Stage only the locked pilot inference artifact for an authorized local build."""
from pathlib import Path
import argparse
import os
import shutil
from cortex.study.prepare import digest,require
from cortex.study.freeze import verify_lock
from cortex.study.cache import write_json
from cortex.inference import Ensemble


def stage(source,run):
    os.umask(0o077)
    root=Path(__file__).resolve().parents[1]/'weights'
    lock=verify_lock(source,run)
    arm=lock['candidate']
    fingerprint=lock['arms'][arm]['sha256']
    root.mkdir(mode=0o700,exist_ok=True)
    require(not root.is_symlink(),'Use a local asset folder')
    model=root/'candidate.pt'
    require(not model.exists() or digest(model)==fingerprint,'Preserve the existing build first')
    original=run/'frozen'/f'{arm}.pt'
    if not model.exists():
        tmp=model.with_suffix('.next')
        shutil.copyfile(original,tmp)
        require(digest(tmp)==fingerprint,'Artifact changed')
        tmp.replace(model)
    result=Ensemble.load(model,fingerprint)
    require(result.arm==arm and arm in ('D','E'),'Unsupported 3D candidate')
    write_json(root/'release.json',dict(arm=arm,version=lock['version'],sha256=fingerprint))
    print('Staged locked 3D pilot',arm,'· verified SHA-256',fingerprint)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tensors',type=Path)
    cli.add_argument('run',type=Path)
    args=cli.parse_args()
    stage(args.tensors,args.run)
