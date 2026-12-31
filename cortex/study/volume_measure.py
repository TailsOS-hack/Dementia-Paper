"""WHV-V6. Repeat V3 comparisons without replacing any usable result or refitting."""
from __future__ import annotations

import argparse
from pathlib import Path
from math import prod
from cortex import anatomy
from cortex.study import volume_repeat as run, paired_comparison as study
from cortex.study import paired_anatomy_audit as independent
from cortex.study import paired_masks as prior
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


def engineering(anchors, extra, values):
    require(set(values)==set(anchors+extra) and not set(anchors)&set(extra),
            'Unexpected input group')
    counts={}
    stride=(len(anatomy.LABELS)+1)*4
    for tag,series in (('anchor',anchors),('extension',extra)):
        selected=[values[t] for t in series if values[t]['accepted']]
        dense=rolling=0
        for entry in selected:
            shape=entry['shape']
            x,y,z=shape
            live=entry['profile']
            window=anatomy._layout(shape)[0][0]
            size=min(window,x)*y*z
            require(live['dense']==prod(shape)*stride and live['rolling']==size*stride
                    and size<=19_000_000 and live['planes']==min(window,x),
                    'Mismatch in float buffers')
            dense+=prod(shape)*stride
            rolling+=size*stride
        counts[tag]=dict(total=len(series), succeeded=len(selected),
                         quality=sum(e['quality'] for e in selected),
                         dense=dense,rolling=rolling,ratio=rolling/dense if dense else None)
    require(counts['anchor']['succeeded']==counts['anchor']['total'], 'Missing anchor')
    return counts


def material(root):
    inputs=run.source(root)
    out=run.directory(root/run.OUT)
    first=run.review(root,inputs)
    second=run.review(root,inputs,True)
    src,base,files,rows,poses,old,dest=study.setup(root)
    anchors,extra=run.selection(rows)
    require(len(anchors)==len(extra)==4 and set(extra)==set(second), 'Inconsistent repeat flow')
    earlier=read(dest/'summary.json')
    require(read(dest/'method.json')==earlier['method']==old and
            study.release.verify(root,('3t','7t','manual'))==101,'Original input changed')
    summary=engineering(anchors,extra,first)
    provenance=dict(first=digest(out/'first'/'complete.json'),repeat=digest(out/'repeat'/'complete.json'),
                    prior=digest(dest/'recheck.json'),version='WHV-V6',
                    comparison=digest(Path(study.__file__)), audit=digest(Path(independent.__file__)),
                    code=digest(Path(__file__)), definition=digest(run.PLAN))
    receipt=prior.lock(out/'analysis.json',provenance)
    return (out,receipt,provenance,summary,src,base,dest,files,rows,poses,first,second,earlier)


def baseline(dest,earlier,key):
    item=dest/(key+'.json')
    require(not item.is_symlink() and digest(item)==earlier['records'][key],
            'Original result row changed')
    r=read(item)
    require(r['key']==key and r['method']==digest(dest/'method.json'), 'Untrusted baseline')
    return r['item']


def relevant(input_pair, previous, new):
    if input_pair in new:
        require(previous['accepted'] is False and previous['failure']=='segmentation' and
                new[input_pair]['name']==previous['name'], 'Replacing an available estimate')
        return new[input_pair]
    return previous

def assess(root):
    out,receipt,metadata,sizes,src,base,dest,files,rows,poses,first,second,earlier=material(root)
    new=run.directory(out/'comparisons')
    changes={q:first[q] for q in second}
    entries={}
    hashes={}
    for q,outcome in zip(prior.SCHEDULE,rows,strict=True):
        key=prior.key(*q)
        v=baseline(dest,earlier,key)
        if q in changes:
            mask=relevant(q,outcome,changes)
            require(v['problem']=='segmentation' and not v['estimate'], 'Unexpected V3 comparison')
            v=study.analyze(src,out/'first',files,q,mask,poses[q])
            hashes[key]=prior.lock(new/(key+'.json'),dict(receipt=receipt,key=key,item=v))
        entries[q]=v
    summary=study.aggregate(entries)
    require(summary['results']['7t']==earlier['results']['7t'], 'Unchanged field differs')
    require(digest(dest/'recheck.json')==metadata['prior'] and metadata['code']==digest(Path(__file__)),
            'Unexpected change during analysis')
    prior.lock(out/'summary.json',dict(method=metadata, changed=hashes, engineering=sizes,**summary))
    print('V6 · additional comparisons stored. Verification pending.')


def audit(root):
    out,receipt,metadata,sizes,src,base,dest,files,rows,poses,first,second,earlier=material(root)
    start=digest(out/'summary.json')
    results=read(out/'summary.json')
    require(results['method']==metadata and results['engineering']==sizes and
            set(results['changed'])=={prior.key(*p) for p in second},'Incorrect analysis record')
    entries={}
    sets=0
    for j,(q,item) in enumerate(zip(prior.SCHEDULE,rows,strict=True),1):
        key=prior.key(*q)
        mask=relevant(q,item,second)
        old=baseline(dest,earlier,key)
        if q in second:
            file=out/'comparisons'/(key+'.json')
            require(old['problem']=='segmentation' and not file.is_symlink() and
                    digest(file)==results['changed'][key], 'Wrong replacement record')
            rec=read(file)
            require(rec['receipt']==receipt and rec['key']==key, 'Record mismatch')
            entry=rec['item']
            folder=out/'repeat'
        else:
            entry=old
            folder=base
        require(entry['estimate']==mask['accepted'] and entry['qc']==mask.get('quality'),
                'Wrong availability flags')
        pose=poses[q]
        require(entry['forward']==(pose.get('forward') is not None)
                and entry['reverse']==(pose.get('reverse') is not None)
                and entry['cycle']==pose.get('cycle',dict(center=None,maximum=None,flagged=True)),
                'Unexpected transform change')
        if 'result' in entry:
            require(entry['estimate'] and entry['forward'], 'Missing inputs')
            saved=entry['result']
            data=independent.load_arrays(src,folder,*q,saved['volume'])
            sets+=independent.audit_one(data,pose['forward']['matrix'],saved)
            require((entry['problem'] is None)==(saved['main'] is not None),'Incorrect support flag')
        else:
            require(entry['problem'] is not None and
                    entry==study.analyze(src,folder,files,q,mask,pose),'Different failure')
        entries[q]=entry
        if j%5==0:
            print('V6 · recount',j,'of',len(rows),flush=True)
    checked=independent.verify_statistics(entries,results['results'])
    require(checked==63 and study.aggregate(entries)['flow']==results['flow'],
            'Inconsistent denominator or summary')
    require(digest(out/'summary.json')==start and digest(dest/'recheck.json')==metadata['prior']
            and digest(Path(__file__))==metadata['code'], 'Study changed during audit')
    prior.lock(out/'recheck.json',dict(source=start,records=len(entries),measures=checked,
                                     sets=sets,program=digest(Path(__file__))))
    print('V6 · verified all counts, transformations and aggregate statistics')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    (audit if args.check else assess)(args.root)
