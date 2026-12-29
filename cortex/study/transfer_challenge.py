"""WHV-T1 post-lock reprocessing of the original stress and technical age samples."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
import torch

from cortex import scan
from cortex.study import (fit,freeze,paired_views as views,paired_report,paired_seal,
    harmony_prepare,norm_score,norm_audit,norm_seal,transfer_encoder as enc,
    transfer_cache as cache,transfer_fit as heads,transfer_eval as audit)
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest

SAMPLES = ('stress','temple','hongkong')


def paired_sets(root):
    out = root/'p2'
    per_case = views.inspect(root,out,'assessment')
    summary = read(out/'results/summary.json')
    require(summary['selection']==digest(out/'lock.json') and
            summary['assessment']==digest(out/'assessment/index.json'),'Different P2 evaluation')
    scored = read(out/'results/records.json')
    saved = {r['i']:r for group in scored.values() for r in group['people']}
    roster = fit.manifest(root/'tensors')
    require(len(per_case)==129 and len(saved)==len(roster)==43,'Original denominator changed')
    roles = read(out/'lock.json')['roles']
    expected = {i:roles[j] for j,i in enumerate(i for i,r in enumerate(roster) if r['split']=='train')}
    records = []
    for v in per_case:
        i,k = v['i'],v['view']
        original = saved[i]
        require(original['role']==expected.get(i,-1) and v['accepted']==('E' in original[k]),
                'Wrong stress assignment')
        records.append(dict(i=i,condition=k,role=original['role'],source=v['source'],
                            accepted=v['accepted'],E=original[k].get('E'),verified=v))
    return records


def age_sets(root,name):
    require(name in norm_score.TRANSFER,'No tuning on age reference scans')
    norm_seal.verify(root)
    proof = digest(root/'g1/lock.json')
    require(proof==(root/'g1-selection.sha256').read_text().strip(),'G1 receipt mismatch')
    verified = norm_audit.validate(root,read(root/'norm/audit.json'))[name]
    prior = norm_score.collect(root,name,proof)
    rows = []
    for i,(row,src) in enumerate(zip(prior,verified,strict=True)):
        require(src['digest']==row['source'] and row['index']==i,'Mismatched age record')
        rows.append(dict(i=i,condition=name,source=row['source'],age=row['age'],role=-1,
                         accepted=row['accepted'],E=row.get('scores',{}).get('E'),
                         verified=src,coverage=row.get('coverage'),failure=row.get('failure')))
    require(len(rows)=={'temple':114,'hongkong':50}[name],'Incomplete age sample')
    return rows


def original(root,sample):
    require(sample in SAMPLES,'Unknown challenge')
    return paired_sets(root) if sample=='stress' else age_sets(root,sample)


def reconstruct(root,item,roster):
    """Rerun the same source operations. Keep original failures and verify every array."""
    i = item['i']
    k = item['condition']
    src = item['verified']
    stress = k in views.TEST
    if stress:
        raw,labels = cache.source(root,i,roster[i])
        require(src['source']==roster[i]['cache'],'Changed stress origin')
    else:
        file = root/'norm'/k/'images'/src['file']
        require(not file.is_symlink() and digest(file)==item['source'],'Changed external source')
    image = None
    try:
        if stress:
            image = views.perturb(raw,labels>0,k,i)
            matrix = np.eye(4)
        else:
            if not src['axes']:
                raise ValueError('Ambiguous release axes')
            image,matrix = harmony_prepare.volume(file)
        anatomy,case = scan.analyze(image,matrix)
    except ValueError as exc:
        reason = str(exc)[:180 if stress else 160]
        require(not item['accepted'] and reason==(src['failure'] if stress else item['failure']),
                'Original failure differs')
        if stress and src.get('pixel') is not None:
            require(image is not None and hashlib.sha256(image).hexdigest()==src['pixel'],
                    'Failed variant pixels changed')
        return None
    require(item['accepted'] and case.coverage==(src['coverage'] if stress else item['coverage']),
            'Coverage changed in new processing')
    if stress:
        require(hashlib.sha256(image).hexdigest()==src['pixel'],'Variant pixel mismatch')
        file = root/'p2/assessment'/f'{k}-{i:03}.npz'
        require(digest(file)==src['archive'],'Different P2 array')
        with np.load(file,allow_pickle=False) as z:
            require(np.array_equal(case.features,z['x']),'P2 features changed in replay')
    return image,anatomy.original_labels,matrix,case


def compare(root,item,roster,baseline,model,encoder):
    prepared = reconstruct(root,item,roster)
    if prepared is None:
        return dict(accepted=False,failure='Prior processing failure')
    image,labels,matrix,case = prepared
    role = item['role']
    net = baseline[role]
    a = float(net.predict(case.features)[0][0])
    b = item['E']
    require(abs(a-b)<=1e-6 and (a>=net.threshold)==(b>=net.threshold),'Different E prediction')
    package = enc.prepare(image,labels,matrix)
    require(package['coverage']['brain']==package['coverage']['covered']==case.coverage['brain'],
            'New transfer path lost tissue')
    inputs = enc.encode(package,encoder)
    probabilities = audit.ordinary(inputs,model,role)
    return dict(accepted=True,coverage=package['coverage'],scores={**probabilities,'E':b},
                original_error=abs(a-b),mass_error=package['relative_mass_error'])


def signature(root,sample):
    checked = (views,paired_report,scan,norm_score,norm_audit,harmony_prepare)
    return dict(sample=sample,method=digest(Path(__file__)),
                modules={m.__name__:digest(Path(m.__file__)) for m in checked},
                model=digest(root/'transfer/lock.json'),p2=digest(root/'p2/lock.json'))


def valid(result,j,item):
    require(result['origin']==item and result['row']==j and result['accepted']==item['accepted'],
            'Reordered or incomplete challenge')
    if result['accepted']:
        a = result['scores']
        require(set(a)==set(audit.ARMS) and a['E']==item['E'] and
                all(np.isfinite(p) and 0<=p<=1 for p in a.values()) and result['original_error']<=1e-6
                and result['mass_error']<=1e-5 and
                result['coverage']['brain']==result['coverage']['covered']>0,'Invalid challenge score')
    else:
        require('scores' not in result and result['failure']=='Prior processing failure',
                'Unplanned score for rejected scan')


def process(root,sample,folder=None):
    torch.set_num_threads(3 if sample=='stress' else 2)
    model = heads.verify(root)
    ref = freeze.verify_lock(root/'tensors',root/'run')
    p2 = paired_seal.verify(root,root/'p2')
    baseline = {i:paired_report.load_models(root,root/'p2',p2,ref,'E',i) for i in range(-1,4)}
    roster = fit.manifest(root/'tensors')
    cases = original(root,sample)
    out = root/'transfer'/sample
    private(out)
    spec = signature(root,sample)
    stamp = out/'method.json'
    if not stamp.exists():
        require(folder is not None,'Missing challenge calculation')
        write_json(stamp,spec)
    require(read(stamp)==spec,'Different challenge requested')
    data,files,encoder = [],[],None
    for j,item in enumerate(cases):
        path = out/f'{j:03}.json'
        if not path.exists():
            begin = time.monotonic()
            require(folder is not None,'Missing challenge record')
            if encoder is None:
                encoder = enc.load(folder)
            values = compare(root,item,roster,baseline,model,encoder)
            write_json(path,dict(row=j,origin=item,**values))
            print(f'WHV-T1 {sample} · {j+1}/{len(cases)} · {time.monotonic()-begin:.1f} s',flush=True)
        r = read(path)
        valid(r,j,item)
        data.append(r)
        files.append(digest(path))
    index = dict(method=spec,records=files)
    if folder is not None and not (out/'index.json').exists():
        write_json(out/'index.json',index)
    require(index==read(out/'index.json') and heads.verify(root)==model and
            signature(root,sample)==spec,'Challenge records changed')
    return data


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('sample',choices=SAMPLES)
    cli.add_argument('weights',type=Path)
    args = cli.parse_args()
    process(args.root,args.sample,args.weights)
