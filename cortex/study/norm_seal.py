"""Fit the G1 and I1 cutoffs from training folds and lock assessments before inference."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch

from cortex import inference,networks
from cortex.study import fit,freeze,norm_fit as study,norm_prepare,structure
from cortex.study import paired_fit as base,paired_report,paired_seal as p2
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest,require

ALL = ('E','F',*study.ARMS)
PAIRS = {'g1':study.ARMS,'i1':structure.KINDS}


def signature(root,key):
    from cortex.study import norm_stats
    if key=='g1':
        from cortex.study import norm_report,norm_score
        modules = (study,norm_prepare,norm_report,norm_stats,norm_score)
        source = digest(root/'norm/audit.json')
    else:
        from cortex.study import structure_report,norm_report
        modules = (study,structure,structure_report,norm_report,norm_stats)
        source = None
    return dict(version='WHV-'+key.upper(),code=digest(Path(__file__)),
                analysis={m.__name__:digest(Path(m.__file__)) for m in modules},
                methods={a:study.signature(root,a) for a in PAIRS[key]},
                paired=digest(root/'p2/lock.json'),source=source)


def results(root,arm,y,roles):
    folder = root/('g1' if arm in study.ARMS else 'i1')/arm
    require(read(folder/'method.json')==study.signature(root,arm),'Unverified fit')
    files = {}
    outer = np.full((len(y),len(networks.SEEDS)),np.nan)
    inner = {pair:np.full_like(outer,np.nan) for pair in base.PAIRS}
    for j,seed in enumerate(networks.SEEDS):
        for pair in study.SPLITS:
            key = base.name(pair,seed)
            path = folder/(key+'.json')
            entry = read(path)
            base.valid(entry,pair,seed,arm,roles,folder/(key+'.pt'),'cpu')
            files[key] = dict(record=digest(path),weights=entry['model_hash'])
            if pair:
                target = outer if len(pair)==1 else inner[pair]
                target[entry['excluded_ids'],j] = entry['excluded_logits']
    require(np.isfinite(outer).all(),'Missing external fold')
    parts = {key:x.mean(1) for key,x in inner.items()}
    record = p2.nested(y,roles,outer.mean(1),parts)
    calibration,raw = p2.calibrate(y,outer.mean(1))
    record.update(refit=calibration,oof=raw.tolist())
    return record,files


def checks(root,key):
    require(key in PAIRS,'Invalid study')
    paired = p2.verify(root,root/'p2')
    require((root/'p2-selection.sha256').read_text().strip()==digest(root/'p2/lock.json'),
            'P2 selection does not match archived digest')
    if key=='g1':
        norm_prepare.verify(root)
    return paired


def verify(root,key='g1'):
    paired = checks(root,key)
    out = root/key
    require(digest(out/'lock.json')==(out/'lock.sha256').read_text().strip(),'Study seal changed')
    lock = read(out/'lock.json')
    require(lock['method']==signature(root,key) and lock['roles']==paired['roles'] and
            set(lock['fits'])==set(lock['models'])==set(PAIRS[key]),'Different study method')
    for arm,files in lock['fits'].items():
        require(set(files)=={base.name(p,s) for p in study.SPLITS for s in networks.SEEDS} and
                read(out/arm/'method.json')==study.signature(root,arm),'Wrong training records')
        for k,h in files.items():
            require(digest(out/arm/(k+'.json'))==h['record'] and
                    digest(out/arm/(k+'.pt'))==h['weights'],'Record or weight changed')
    return lock,paired


def seal(root,key):
    require(key in PAIRS,'Invalid study')
    out = root/key
    private(out)
    require(not (out/'lock.json').exists(),'Study already locked')
    paired = checks(root,key)
    method = signature(root,key)
    rows = fit.manifest(root/'tensors')
    y = np.asarray([r['y'] for r in rows if r['split']=='train'])
    roles = fit.split_folds(y)
    require(paired['roles']==roles.tolist() and len(y)==32,'Changed training roles')
    models,files = {},{}
    for arm in PAIRS[key]:
        models[arm],files[arm] = results(root,arm,y,roles)
    require(sum(len(v) for v in files.values())==66 and method==signature(root,key),'Unstable study')
    write_json(out/'lock.json',dict(method=method,roles=roles.tolist(),models=models,fits=files))
    (out/'lock.sha256').write_text(digest(out/'lock.json')+'\n')
    verify(root,key)
    print('Sealed 66 fits without reading any assessment scores.')
    print(key,'lock',digest(out/'lock.json'))


def new_model(root,lock,arm,role):
    directory = 'g1' if arm in study.ARMS else 'i1'
    require(arm in PAIRS[directory] and role in (-1,0,1,2,3),'Invalid prediction route')
    models = []
    for seed in networks.SEEDS:
        key = base.name((role,) if role>=0 else (),seed)
        file = root/directory/arm/(key+'.pt')
        require(digest(file)==lock['fits'][arm][key]['weights'],'Unverified checkpoint')
        net = networks.make_model('E') if arm in study.ARMS else structure.Constrained(arm)
        net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True),strict=True)
        require(all(torch.isfinite(v).all() for v in net.state_dict().values()),'Divergent checkpoint')
        models.append(net)
    info = lock['models'][arm]
    calibration = info['folds'][str(role)]['calibration'] if role>=0 else info['refit']
    return inference.Ensemble('E',models,calibration,fingerprint=f'WHV-{directory.upper()}-{arm}-{role}')


def models(root,roles,key='g1'):
    lock,paired = verify(root,key)
    require((root/(key+'-selection.sha256')).read_text().strip()==digest(root/key/'lock.json'),
            'Study does not match archived digest')
    parent = freeze.verify_lock(root/'tensors',root/'run')
    result = {}
    for role in roles:
        for arm in ('E','F',*PAIRS[key]):
            if arm in PAIRS[key]:
                net = new_model(root,lock,arm,role)
            else:
                net = paired_report.load_models(root,root/'p2',paired,parent,arm,role)
            result[arm,role] = net
    return lock,paired,result


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--study',choices=tuple(PAIRS),required=True)
    args = cli.parse_args()
    seal(args.root,args.study)
