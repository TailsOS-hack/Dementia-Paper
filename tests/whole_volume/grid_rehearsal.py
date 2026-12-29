"""End-to-end WHV-L5 software rehearsal with simulated people and tissue only.

Run explicitly. The temporary tree is discarded, and no real input root,
model, credential, public reference scan or MRI reader is used.
"""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from cortex import geometry as geo
from cortex.study import (brainlat_prepare as prep,center_space as space,center_train as train,
                          center_networks as networks,center_lock as lock,center_copies as copies,
                          center_report as earlier,grid_training as fit,grid_report as review)
from cortex.study.cache import write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require


def render(root,rng,row):
    """Build objects of varying sizes on the unit grid, then project them once."""
    i=row['i']
    sz=(106,106,106)
    z,y,x=np.ogrid[-52.5:53,-52.5:53,-52.5:53]
    radius=np.sqrt(z*z+.9*y*y+x*x)
    display=np.zeros(sz,'u1')
    display[radius<rng.uniform(41.,45.)]=3
    display[radius<rng.uniform(32.,36.)]=2
    display[radius<rng.uniform(11.,13.)]=24
    for pos,codes in ((-1,(17,18,4,5,10)),(1,(53,54,43,44,49))):
        for j,k in enumerate(codes):
            r=rng.uniform(2.2,4.6,3)
            mask=(((x-16.*pos)/r[0])**2+((y+20.-10.*j)/r[1])**2+
                  ((z-rng.uniform(-7.,7.))/r[2])**2)<=1.
            display[mask]=k
    if i==13:
        display[display==54]=2
    matrix=np.eye(4)
    if not space.prior(row):
        theta=rng.uniform(-.1,.1)
        c,s=np.cos(theta),np.sin(theta)
        matrix[:3,:3]=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])*np.array([.95,1.04,1.02])
        matrix[:3,3]=52.5-matrix[:3,:3]@np.full(3,52.5)
    labels=geo.reslice(display,np.eye(4),matrix,sz,0)
    if not space.prior(row):
        space.receive(root/space.FOLDER/'fields',
                      SimpleNamespace(display=(display>0).astype('u1'),labels=display,
                                      display_frame=np.eye(4),original_labels=labels,
                                      original_frame=matrix))
    foreground=labels>0
    grid=geo.make_grid(foreground,matrix)
    p=geo.Projector(sz,matrix,grid)
    val=foreground*(.5+.1*np.sin(z+.01*i)+.05*row['origin']['y']+.03*np.cos(y+x))
    components=[p.push(val),p.push(foreground)]
    components.extend(p.push(np.isin(labels,rg)) for rg in geo.REGIONS)
    features=np.stack(components)
    q=dict(ml=round(float(foreground.sum()*abs(np.linalg.det(matrix[:3,:3]))/1000),1),
           white=713.+i,gray=558.+i,fluid=177.)
    info=prep.describe(features,labels,matrix,grid,p.support(foreground),q)
    f=root/prep.INPUT/f'{i:03}.npy'
    np.save(f,features,allow_pickle=False)
    return dict(**row,accepted=True,tensor=digest(f),**info)


def generate(root):
    rng=np.random.default_rng(492)
    rows=[]
    for i in range(36):
        origin=dict(center=prep.GROUPS[i//12],index=i%12,y=i%2,age=float(rng.integers(53,79)),
                    digest=f'{i:064x}',sex='A' if i%3 else 'B')
        row=dict(i=i,origin=origin)
        if i%12==8:
            rows.append(dict(**row,accepted=False,failure='Artificial',stage='anatomy'))
        else:
            rows.append(render(root,rng,row))
    write_json(root/prep.INPUT/'index.json',dict(records=rows))


def receipt(root,folder):
    dest=root/(folder.name+'-selection.sha256')
    with dest.open('xb') as stream:
        stream.write((folder/'lock.sha256').read_bytes())


def flow(path):
    for subdir in (prep.INPUT,'tensors','bl-development',copies.FOLDER):
        (path/subdir).mkdir()
    write_json(path/'bl-development/audit.json',{})
    write_json(path/'tensors/index.json',{})

    def inputs(root,verify=True):
        return read(root/prep.INPUT/'index.json')['records']

    with (patch.object(prep,'validate',inputs),patch.object(prep,'prepare_all',generate),
          patch.object(prep,'SIZE',36),patch.object(networks,'EPOCHS',1),
          patch.object(train,'fit_one',partial(train.fit_one,epochs=1)),
          patch.object(train,'verify_fit',partial(train.verify_fit,epochs=1)),
          patch.object(review.stats,'REPS',127)):
        space.prepare(path)
        space.compare(path)
        # Only these local fixtures replace the earlier duplicate-screen receipts.
        for name in ('raw','model'):
            write_json(path/copies.FOLDER/(name+'.json'),
                       dict(method=copies.version(path,name),aggregate={'review':0}))
        target=path/train.FOLDER
        for folder in (target,path/(train.FOLDER+'-repeat')):
            train.train(path,folder,'cpu')
            lock.seal(path,folder)
            receipt(path,folder)
        lock.compare(path)
        table,_,rows,raw=lock.verify(path,target)
        standard=earlier.assemble(rows,raw,table['calibrations'])
        # Leave out the pilot classifier, which is unnecessary for this comparison.
        output=earlier.result(rows,raw,table,standard,127)
        (target/'results').mkdir()
        method=dict(lock=digest(target/'lock.json'),repeats=127,
                    code=digest(Path(earlier.__file__)),
                    statistics=digest(Path(review.stats.__file__)))
        write_json(target/'results/clinical.json',dict(method=method,**output))
        fit.run(path,False)
        receipt(path,path/fit.FOLDER)
        fit.run(path,True)
        review.run(path)
        report=path/fit.FOLDER/'results/clinical.json'
        doc=read(report)
        totals=doc['counts']
        require(sum(v['accepted'] for v in totals.values())==32 and
                sum(v['upstream'] for v in totals.values())==3 and
                totals[prep.GROUPS[1]]['both']==1,'Synthetic coverage changed')
        require(len(doc['results']['overall']['models'])==8 and
                doc['drift']['Besga']['models']['Guard']['absolute']['estimate']==0. and
                doc['drift']['brainlat']['models']['Form']['absolute']['estimate']>0.,
                'Unexpected test projection')
        review.run(path)
        require(doc==read(report),'Different report after a second calculation')
        print('Synthetic workflow complete. Four exclusions, eight comparisons, report identical.')


if __name__=='__main__':
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        flow(Path(tmp))
