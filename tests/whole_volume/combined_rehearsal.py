"""WHV-L7 standalone simulation. Generate base model outputs without reading scans.

Exercise both receipts, model recomputation, participant resampling and the
second calculation. Substitute only L1 and L3 access to the original fits.
"""
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from cortex.study import combined_training as ct, combined_report as cr, combined_audit as audit
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest
from test_combined_report import synthetic


def files(root,rows,base,profile):
    home=root/ct.parent.train.FOLDER
    other=root/(ct.parent.train.FOLDER+'-repeat')
    local=root/ct.local.FOLDER
    copies=ct.checks.copies
    for record in rows:
        record.update(shape=[96,96,96],brain_axes=[80,80,80],mass_error=0.,
                      failure=None if record['accepted'] else 'simulated')
    params,raw=base
    params['method']=dict(training='simulation')
    for folder in (home,other,home/'results',local/'results',root/copies.FOLDER):
        private(folder)
    for name in (ct.parent.prep.INPUT+'/index.json','tensors/index.json','bl-development/audit.json',
                 'run/lock.json',ct.local.FOLDER+'/repeated.json',ct.local.FOLDER+'/results/maps.json'):
        private((root/name).parent)
        write_json(root/name,dict(simulated=True))
    for mode in ('raw','model'):
        write_json(root/copies.FOLDER/(mode+'.json'),
                   dict(method=copies.version(root,mode),aggregate=dict(review=0)))
    for folder in (home,other):
        write_json(folder/'lock.json',params)
        write_json(folder/'omitted.json',raw)
    write_json(home/'repeated.json',dict(n=84,controls=42,identical=84,scores_equal=True,
               calibrations_equal=True,locks=[digest(x/'lock.json') for x in (home,other)]))
    ref=dict(lock=digest(home/'lock.json'),pilot=digest(root/'run/lock.json'),
             code=digest(Path(ct.parent.__file__)),statistics=digest(Path(cr.stats.__file__)),
             repeats=cr.stats.REPS)
    earlier=ct.parent.assemble(rows,raw,params['calibrations'])
    write_json(home/'results/clinical.json',
        dict(method=ref,flow=ct.parent.flow(rows),results=cr.stats.compare(earlier,ct.CENTERS,29)))
    write_json(local/'lock.json',profile)
    more=ct.previous.assemble(rows,profile,earlier)
    write_json(local/'results/clinical.json',dict(method=ct.previous.version(root),
               evidence=digest(local/'results/maps.json'),results=ct.previous.compare(more,29)))
    checks=dict(controls='artificial',fits={str(i):dict(weights=str(i)) for i in range(84)})

    def load(base_path,path):
        require(base_path==root and path in (home,other),'Unexpected root')
        return read(path/'lock.json'),checks,rows,read(path/'omitted.json')

    return load


def rejects(fn,reason):
    try:
        fn()
    except ValueError as err:
        require(reason in str(err),'Unexpected rejection')
        return
    raise AssertionError('Expected rejection of a modified input')


def rehearse(root):
    rows,base,profile,_=synthetic(True)
    load=files(root,rows,base,profile)
    pin=root/(ct.FOLDER+'-selection.sha256')
    where=root/ct.FOLDER
    with patch.object(ct.base,'verify',side_effect=load),patch.object(
            ct.local,'check',side_effect=lambda r:read(r/ct.local.FOLDER/'lock.json')):
        ct.train(root)
        rejects(lambda:ct.confirm(root),'Missing protected fit')
        pin.write_text('x\n')
        rejects(lambda:ct.confirm(root),'Combination lock mismatch')
        pin.write_bytes((where/'lock.sha256').read_bytes())
        cr.run(root)
        audit.run(root)
        report=read(where/'summary.json')
        require(report['repeat_equal'] and read(where/'audit.json')['people']==281,
                'Wrong repetition size')
        old=read(where/'lock.json')
        old['training']['initial']['6']['models']['Guarded']['fit']['intercept']+=.01
        write_json(where/'lock.json',old)
        rejects(lambda:ct.confirm(root),'Combination lock mismatch')
        for file in [pin,where/'lock.sha256']:
            file.write_text(digest(where/'lock.json')+'\n')
        rejects(lambda:ct.confirm(root),'Recomputed ensemble differs')
        receipts=root/ct.checks.copies.FOLDER/'raw.json'
        table=read(receipts)
        table['aggregate']['review']+=1
        write_json(receipts,table)
        rejects(lambda:ct.confirm(root),'Unresolved copy review')
        print('Rejected four missing or changed fit receipts and one unresolved intake review.')


def stress_solvers():
    """Two separate optimizers on 401 fixed designs, including near-collinearity."""
    y=np.array([0]*11+[1]*21+[0]*45+[1]*22+[0]*75+[1]*107)
    sites=np.repeat([1,2,4],[32,67,182])
    worst=error=n=0
    for seed in range(401):
        g=np.random.default_rng(40517+seed)
        z=g.normal(size=(len(y),5))+g.normal(size=5)*np.sign(y-.5)[:,None]
        z+=g.normal(size=(5,5))[sites]
        if seed<14:
            z[:,1:]=z[:,:1]+.00001*z[:,1:]
        if seed%4==0:
            z*=1000.
        if seed%4==1:
            z*=.001
        for mode in ('Average','Guarded'):
            result=ct.fit.fit(z,y,sites,mode)
            worst=max(worst,result['gap'])
            error=max(error,result['coefficient_error'])
            n+=1
    require(n==802 and worst<=1.e-8 and error<=1.e-5,'Solver agreement failed')
    print(n,'optimization checks. Maximum bound',worst,'maximum coefficient difference',error)


if __name__=='__main__':
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as directory:
        rehearse(Path(directory))
    stress_solvers()
