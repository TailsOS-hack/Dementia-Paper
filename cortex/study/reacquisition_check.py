"""WHV-D2. Independent replay using the release tree and sealed receipts.

No acquisition, scoring, D1 or D2 analysis functions are imported. Inputs and
outputs stay local. Compare the complete result, including every denominator.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import comb,exp,fsum,isfinite
from pathlib import Path
from statistics import median

import numpy as np

from cortex.study.cache import private, write_json
from cortex.study.overlap import pixel

HERE = Path(__file__).resolve().parent
EXPECTED = '2ed5f9ef8ed0038464748c4ce4e5492469f7674de54313b1afe278f8bc0b5be0'


def check(condition):
    if not condition:
        raise ValueError('D2 evidence disagrees. Keep the results private and investigate.')


def fingerprint(p):
    check(p.is_file() and p.resolve()==p.absolute())
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(p):
    check(p.is_file() and p.resolve()==p.absolute())
    return json.loads(p.read_bytes())


def compare(x,y):
    """Bool, int, float and unavailable are distinct, even at zero."""
    if isinstance(x,dict):
        check(isinstance(y,dict) and set(x)==set(y))
        for key,value in x.items():
            compare(value,y[key])
    elif isinstance(x,list):
        check(isinstance(y,list) and len(x)==len(y))
        for u,v in zip(x,y,strict=True):
            compare(u,v)
    elif type(x) is float:
        check(type(y) is float and isfinite(x) and isfinite(y) and abs(x-y)<1.e-10)
    else:
        check(type(x) is type(y) and x==y)


def limit(k,n):
    if k==0:
        return 0.
    lo,hi = 0.,1.
    for _ in range(64):
        v = (lo+hi)/2
        tail = fsum(comb(n,j)*v**j*(1-v)**(n-j) for j in range(k,n+1))
        if tail>.025:
            hi = v
        else:
            lo = v
    return (lo+hi)/2


def frequency(k,n):
    check(0<=k<=n<=10)
    return dict(k=k,n=n,rate=k/n if n else None,ci=[limit(k,n),1-limit(n-k,n)] if n else None)


def interval(data):
    sample = [float(x) for x in data]
    n = len(sample)
    check(n<=10 and all(map(isfinite,sample)))
    bounds = None
    if n>=2:
        # Draw participant indices. Use occurrence counts instead of gathering
        # repeated values, then interpolate the two order statistics explicitly.
        rng = np.random.Generator(np.random.PCG64(204602))
        indices = rng.integers(n,size=(10000,n))
        weights = np.column_stack([(indices==j).sum(1) for j in range(n)])
        means = np.sort((weights*np.asarray(sample)).sum(1)/n)
        bounds = []
        for percentile in (25,975):
            i,d = divmod(percentile*9999,1000)
            bounds.append(float((means[i]*(1000-d)+means[i+1]*d)/1000))
    return dict(n=n,mean=fsum(sample)/n if n else None,median=median(sample) if n else None,ci=bounds)


def changes(delta):
    return dict(signed=interval(delta),absolute=interval(map(abs,delta)))


def outcomes(all_pairs,quality,threshold):
    availability = dict(both=0,neither=0,first_only=0,second_only=0)
    delta,up,down = [],0,0
    stops = [defaultdict(int),defaultdict(int)]
    check(0<=threshold<=1)
    for scans in all_pairs:
        values = []
        for i,row in enumerate(scans):
            value = row['quality'] if quality else row
            ok = value['available' if quality else 'accepted']
            check(type(ok) is bool)
            key = 'index' if quality else 'p'
            if ok:
                check(0<=value[key]<=1)
                values.append(value[key])
            else:
                check(key not in value)
                stops[i]['missing' if quality else value['failure']] += 1
                values.append(None)
        a,b = values
        key = ('neither' if b is None else 'second_only') if a is None else (
            'first_only' if b is None else 'both')
        availability[key] += 1
        if key=='both':
            delta.append(b-a)
            if (a>=threshold)!=(b>=threshold):
                if b>a:
                    up += 1
                else:
                    down += 1
    out = dict(availability=availability,values=changes(delta),up=up,down=down,
               changed=frequency(up+down,len(delta)))
    if quality:
        out['stops'] = [sum(c.values()) for c in stops]
    else:
        out['stops'] = [dict(c) for c in stops]
        out['large'] = frequency(sum(abs(x)>=.05 for x in delta),len(delta))
    return out


def field(r,available):
    flag = r['state']
    check((flag!='missing')==available)
    if flag in ('registration','missing'):
        check(set(r)=={'state'})
        return
    check(0<=r['mask']<=1 and (flag=='overlap')==(r['mask']<.85))
    if flag in ('overlap','nonfinite'):
        check(set(r)=={'mask','state'})
        return
    check(flag=='aligned')
    cells = r['common']
    check(len(r['sizes'])==2 and 0<cells<=min(r['sizes']) and 2*cells/sum(r['sizes'])==r['mask'])
    check(len(r['variable'])==len(r['positive'])==2 and
          all(type(v) is bool for v in r['variable']) and
          all(type(v) is int and 0<=v<=cells for v in r['positive']))
    check((r['rank'] is not None)==all(r['variable']))
    if r['rank'] is not None:
        check(-1<=r['rank']<=1)
    width = 1+(cells-1)//10
    if all(r['variable']) and min(r['positive'])>=width:
        check(type(r['overlap']) is int and 0<=r['overlap']<=width and r['dice']==r['overlap']/width)
    else:
        check(r['overlap'] is None and r['dice'] is None)


def rebuild(items,cutoff,qcut):
    check(len(items)==len({v['index'] for v in items})==10)
    pairs = [r['scans'] for r in items]
    values = {k:[] for k in ('intracranial','Hippocampus','LatVent')}
    counts = defaultdict(int)
    metrics = {'rank':[], 'mask':[], 'dice':[]}
    for pair in items:
        a,b = pair['scans']
        usable = a['accepted'] and b['accepted']
        if usable:
            values['intracranial'].append(b['icv']-a['icv'])
            for key in ('Hippocampus','LatVent'):
                values[key].append((fsum(b['regions'][key])-fsum(a['regions'][key]))*.001)
        r = pair['registration']
        field(r,usable)
        counts[r['state']] += 1
        if r['state']=='aligned':
            for k,seq in metrics.items():
                if r[k] is not None:
                    seq.append(r[k])
    return dict(people=len(items),images=sum(map(len,pairs)),prediction=outcomes(pairs,False,cutoff),
                quality=outcomes(pairs,True,qcut),ml={k:changes(v) for k,v in values.items()},
                maps=dict(states=dict(counts),**{k:interval(v) for k,v in metrics.items()}))


def ordered_pairs(paths,roster,count=10,total=957):
    """Enumerate candidate paths from the roster rather than parsing image names."""
    first_runs,pairs = [],[]
    for wave in range(1,4):
        for identifier in sorted(roster):
            name = f'{identifier}/ses-wave{wave}/anat/{identifier}_ses-wave{wave}_acq-MPRAGE_run-'
            first,second = [name+str(run)+'_T1w.nii.gz' for run in (1,2)]
            if first in paths:
                if second in paths:
                    check(56<=int(roster[identifier][f'AgeMRI_W{wave}'])<=89)
                    pairs.append((len(first_runs),identifier,wave,first,second))
                first_runs.append(first)
    check(len(pairs)==count==len({p[1] for p in pairs}) and len(first_runs)==total)
    check(set(first_runs)=={p for p in paths if p.endswith('_acq-MPRAGE_run-1_T1w.nii.gz')})
    check({p[4] for p in pairs}=={p for p in paths if p.endswith('_acq-MPRAGE_run-2_T1w.nii.gz')})
    return pairs


def blob(file,entry,mode):
    check(entry['mode']==mode and entry['type']=='blob')
    raw = file.read_bytes()
    check(len(raw)==entry['size'] and not file.is_symlink() and
          hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==entry['sha'])
    return raw


def link(root):
    home = root/'dallas'
    paired = root/'reacquisition'
    original,source = (read(x/'inventory.json') for x in (home,paired))
    first = read(home/'audit.json')
    stamp = source['method']
    check(stamp['previous']==fingerprint(home/'audit.json'))
    check(first['inventory']==fingerprint(home/'inventory.json') and
          stamp['plan']==fingerprint(HERE.parents[1]/'docs/whole-volume/reacquisition.md') and
          stamp['program']==fingerprint(HERE/'reacquisition_fetch.py') and
          stamp['tree']==fingerprint(home/'tree.json')==EXPECTED and
          stamp['roster']==fingerprint(home/'participants.tsv')==original['meta']['participants.tsv'] and
          stamp['additional']==fingerprint(root/'bl-development/audit.json'))
    release = read(home/'tree.json')
    check(release['sha']==stamp['commit']==original['tree'] and not release['truncated'])
    table = {r['path']:r for r in release['tree']}
    check(len(table)==len(release['tree']))
    with (home/'participants.tsv').open() as fin:
        members = list(csv.DictReader(fin,delimiter='\t'))
    roster = {e['participant_id']:e for e in members}
    check(len(roster)==len(members))
    design = ordered_pairs(table,roster)
    files,images,outputs = set(),set(),[]
    for j,((idx,person,wave,old,new),meta) in enumerate(zip(design,source['records'],strict=True)):
        check(idx==meta['index'] and meta['first']==first['scans'][idx])
        bound = []
        for k,(directory,n,path,record) in enumerate(((home,idx,old,original['scans'][idx]),
                                                       (paired,j,new,meta['reference']))):
            known = meta['first' if k==0 else 'second']
            name = f'{n:04}.nii.gz'
            image = directory/'images'/name
            check((record['participant'],record['wave'])==(person,wave) and
                  known['file']==name==record['file'] and known['planes']==160)
            pointer = blob(directory/'pointers'/(name+'.txt'),table[path],'120000')
            header = blob(directory/'sidecars'/f'{n:04}.json',table[path[:-7]+'.json'],'100644')
            check(hashlib.sha256(header).hexdigest()==record['sidecar'])
            kind = record['provider']
            check(kind in ('MD5E','SHA256E'))
            h = fingerprint(image)
            with image.open('rb') as f:
                published = hashlib.file_digest(f,{'MD5E':'md5','SHA256E':'sha256'}[kind]).hexdigest()
            size = image.stat().st_size
            check(pointer.decode().strip().split('/')[-1]==f'{kind}-s{size}--{published}.nii.gz')
            check(size==record['size'] and h==known['digest']==record['digest'] and pixel(image)==known['pixel'])
            files.add(h)
            images.add(known['pixel'])
            bound.append(h)
        outputs.append((idx,bound))
    check(len(files)==len(images)==20)
    return outputs


def scan(s,model,qcut):
    quality = s['quality']
    if quality['available']:
        a,b = quality['index'],quality['check']
        check(0<=a<=1 and abs(a-b)<1.e-12 and (a>=qcut)==(b>=qcut))
    else:
        check('reason' in quality and 'index' not in quality)
    if s['accepted']:
        cover = s['coverage']
        check(cover['acquired']==160 and 0<cover['brain']==cover['covered']<=160 and
              0<s['icv'] and isfinite(s['icv']) and 0<=s['parity']<=1.e-6)
        check(len(s['logits'])==3 and all(map(isfinite,s['logits'])))
        z = model['offset']+model['slope']*fsum(s['logits'])/3
        check(abs(1/(1+exp(-z))-s['p'])<1.e-6)
        for key in ('Hippocampus','LatVent'):
            left,right = s['regions'][key]
            check(min(left,right)>=0 and left+right<=1000*s['icv'])
    else:
        check(set(s)=={'quality','accepted','failure'} and bool(s['failure']))


def verify(root):
    root = root.resolve()
    pairs = link(root)
    source = root/'reacquisition'
    folder = source/'results'
    d1 = root/'dallas-scores'
    data = read(folder/'summary.json')
    method,completed = read(folder/'method.json'),read(folder/'finished.json')
    d1_seal = read(d1/'finished.json')
    d1_check = read(d1/'recheck.json')['method']
    measure = read(root/'run/lock.json')
    fit = measure['arms']['E']['calibration']
    qcut = read(root/'quality/lock.json')['models']['full']['threshold']
    cut = fit['threshold']
    check(method['study']=='WHV-D2' and method['d1']==read(d1/'method.json') and
          method['model']==d1_check['lock']==fingerprint(root/'run/lock.json') and
          method['plan']==read(source/'inventory.json')['method']['plan'] and
          method['monitor']==fingerprint(root/'quality/lock.json') and
          method['inputs']==fingerprint(source/'inventory.json') and
          method['code']==fingerprint(HERE/'reacquisition_score.py') and
          method['threshold']==cut and method['quality']==qcut and measure['candidate']=='E')
    for mod,digest in method['modules'].items():
        p = HERE.parents[1].joinpath(*mod.split('.')).with_suffix('.py')
        check(p.is_relative_to(HERE.parent) and fingerprint(p)==digest)
    check(fingerprint(d1/'finished.json')==d1_check['seal'] and
          fingerprint(d1/'summary.json')==d1_check['summary'] and
          fingerprint(d1/'method.json')==d1_seal['proof'] and len(d1_seal['hashes'])==957 and
          fingerprint(HERE/'dallas_recheck.py')==d1_check['verification'] and
          fingerprint(folder/'method.json')==completed['method'] and len(completed['receipts'])==10)
    compare(dict(verified=fingerprint(d1/'recheck.json'),reference=d1_check['seal'],method=completed['method'],
                 pairs=fingerprint(folder/'finished.json'),report=fingerprint(HERE/'reacquisition_results.py'),
                 draws=10000,seed=204602),data['method'])
    items = []
    for j,(idx,files) in enumerate(pairs):
        file,previous = folder/f'{j:02}.json',d1/f'{idx:04}.json'
        check(fingerprint(file)==completed['receipts'][j] and fingerprint(previous)==d1_seal['hashes'][idx])
        pair,old = read(file),read(previous)
        check(pair['pair']==j and pair['index']==idx and pair['method']==completed['method'] and
              pair['files']==files and old.pop('proof')==d1_seal['proof'] and old.pop('digest')==files[0])
        check(0<=old.pop('seconds'))
        first,second = pair['scans']
        check(all(first[k]==v for k,v in old.items()) and
              set(first)==set(old)|({'quality','icv','logits'} if old['accepted'] else {'quality'}))
        for value in (first,second):
            scan(value,fit,qcut)
        items.append(pair)
    compare(rebuild(items,cut,qcut),data['summary'])
    result = dict(summary=fingerprint(folder/'summary.json'),verification=fingerprint(Path(__file__).resolve()),
                  d1=fingerprint(d1/'recheck.json'),seal=fingerprint(folder/'finished.json'),
                  participants=len(items),images=2*len(items),draws=10000)
    private(folder)
    write_json(folder/'recheck.json',result)
    print('D2 linkage, all first-run measurements, map denominators and paired intervals verified.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    verify(parser.parse_args().root)
