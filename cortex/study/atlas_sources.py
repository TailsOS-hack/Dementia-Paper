"""WHV-V2. Verify the CoBrALab release and read only the five T1 atlas members."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

from cortex.study.cache import private,write_json
from cortex.study.prepare import digest,require
from cortex.study.overlap import read

RELEASE='5b8f86e14e917739c6eb6a7ac84274badbb55e1e'
BUNDLE='brains_t1.tar.bz2'
DIRECTORIES=('hippocampus-subfields/labels','amygdala/labels','5-atlas-subcortical/labels_manual')
FILES=tuple(f'brains_t1/brain{i}_t1.mnc' for i in range(1,6))
PROOF='326cf37dbece0daab99e9cec25e3a0cca105465235436db2c6c4fcd5b9bedcac'


def reference(folder,index):
    return f'{folder}/brain{index+1}_labels.mnc'


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode('ascii')).hexdigest()


def file(root,name):
    path=root/name
    require(path.is_file() and path.resolve()==root.resolve()/name,'Unexpected source path')
    return path


def source(root):
    require(root.is_dir() and not root.is_symlink(),'Use a private atlas directory')
    entries={BUNDLE:digest(file(root,BUNDLE))}
    for folder in DIRECTORIES:
        for i in range(5):
            key=reference(folder,i)
            entries[key]=digest(file(root,key))
    require(fingerprint(entries)==PROOF,'Source archive or pinned expert reference changed')
    return entries


def unpack(path,stage):
    """Never restore archive names, metadata, attributes or links."""
    seen=set()
    hashes={}
    with tarfile.open(path,'r|bz2',bufsize=2**20) as archive:
        for member in archive:
            name=member.name
            require(name not in seen,'Duplicate archive name')
            seen.add(name)
            if member.isdir() and name=='brains_t1':
                continue
            require(name in FILES and member.type in (tarfile.REGTYPE,tarfile.AREGTYPE)
                    and not member.issparse() and 0<member.size<=600_000_000,
                    'Unexpected archive member')
            tmp=stage/Path(name).name
            value=hashlib.sha256()
            with archive.extractfile(member) as original,tmp.open('xb') as out:
                while block:=original.read(2**20):
                    out.write(block)
                    value.update(block)
            require(tmp.stat().st_size==member.size,'Incomplete extraction')
            hashes[name]=value.hexdigest()
    require(set(hashes)==set(FILES) and len(set(hashes.values()))==5,
            'Missing or duplicate reference image')
    return hashes


def check(root):
    source(root)
    receipt=read(file(root,'atlas-files.json'))
    require(receipt['proof']==PROOF and receipt['release']==RELEASE and
            receipt['images']=={name:digest(file(root,name)) for name in FILES},
            'Altered T1 archive receipt')
    return receipt


def prepare(root):
    private(root)
    expected=source(root)
    dest=root/'brains_t1'
    record=root/'atlas-files.json'
    if record.exists():
        return check(root)
    require(not dest.exists() and not dest.is_symlink() and not record.is_symlink(),
            'Preserve prior atlas inputs')
    with tempfile.TemporaryDirectory(dir=root) as folder:
        stage=Path(folder)/'images'
        private(stage)
        hashes=unpack(root/BUNDLE,stage)
        require(digest(root/BUNDLE)==expected[BUNDLE],'Archive changed during preparation')
        stage.rename(dest)
    write_json(record,dict(release=RELEASE,proof=PROOF,images=hashes))
    return check(root)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    prepare(cli.parse_args().directory)
    print('Verified official T1 archive, five image members and fifteen label images.')
