"""WHV-D1. Local join only after completion of all MRI-only inference."""
from __future__ import annotations
from pathlib import Path
import argparse
from cortex.study import dallas_stats as stats,dallas_tables as tables,dallas_audit as audit
from cortex.study import dallas_fetch as src,dallas_score as study,freeze
from cortex.study.cache import private,write_json
from cortex.study.overlap import read
from cortex.study.prepare import require,digest


def join(root,out):
    d=root/'dallas'
    scans=audit.validate(root,read(d/'audit.json'))
    proof=out/'method.json'
    require(read(proof)==study.signature(root) and (out/'finished.json').is_file(),
            'Analysis requires all sealed MRI scores')
    stamp=study.complete(out,scans,digest(proof))
    lock=freeze.verify_lock(root/'tensors',root/'run')
    link=read(d/'linked.json')
    require(link['inputs']==tables.HASHES and link['method']==digest(Path(tables.__file__)) and
            link['reader']=='3.1.5' and digest(d/'linked.json')==(d/'linked.sha256').read_text().strip(),
            'Workbook or join changed')
    require(all(digest(d/k)==v for k,v in tables.HASHES.items()),'Measurement sources changed')
    people,roster,_=src.metadata(d)
    waves={w:[] for w in src.COUNTS}
    seen=set()
    for i,((pid,w),_) in enumerate(roster):
        ref=people[pid]
        f=out/f'{i:04}.json'
        require(digest(f)==stamp['hashes'][i],'Score changed')
        entry=read(f)
        key=pid+'/'+str(w)
        measures=link['values'].get(key,{})
        age=int(ref[f'AgeMRI_W{w}'])
        years=float(ref[f'MRIW1toW{w}']) if w>1 else 0.
        require(abs(age-int(ref['AgeMRI_W1'])-years)<=1.05,'Age mismatch')
        require(key not in seen,'Repeated visit')
        seen.add(key)
        edu=ref['EduYrsEstCap']
        waves[w].append(dict(entry,key=pid,measures=measures,age=age,elapsed=years,
                        age_group='under56' if age<56 else '56to69' if age<70 else '70up',
                        sex=ref['Sex'],race=ref['Race'],ethnicity=ref['Ethnicity'],
                        education=None if edu=='n/a' else float(edu)))
    require(set(link['values'])<=seen,'Measurement key mismatch')
    for w,rows in waves.items():
        require(len(rows)==src.COUNTS[w],'Missing visit')
        for kind in tables.KIND:
            expected=link['flow'].get(f'{kind}_W{w}_linked',0)
            require(sum(kind in r['measures'] for r in rows)==expected,'Incorrect linkage counts')
    return waves,float(lock['arms']['E']['calibration']['threshold'])


def report(root,out):
    private(out)
    waves,cut=join(root,out)
    inputs={m.__name__:digest(Path(m.__file__)) for m in (stats,tables,study,audit,src)}
    inputs.update(stamp=digest(out/'finished.json'),link=digest(root/'dallas/linked.json'),
                  method=digest(Path(__file__)))
    baseline=waves[1]
    analyses=dict(entry=stats.at_entry(baseline,cut),threshold=cut,
                  visits={w:stats.describe(v,cut) for w,v in waves.items()},
                  principal=stats.association(baseline),
                  half_year=stats.association(baseline,years=.5),
                  all_ages=stats.association(baseline,age_limit=False),
                  repeated={w:stats.association(waves[w]) for w in (2,3)},
                  tau=stats.association(waves[2],'tau'),
                  annual={w:{k:stats.yearly(baseline,waves[w],cut,age_limit=age)
                          for k,age in (('all',False),('matched',True))} for w in (2,3)},
                  complete=stats.three([waves[w] for w in (1,2,3)]),
                  measurements={w:stats.morphology(v,study.REGIONS,stats.REPS if w==1 else 0)
                                for w,v in waves.items()})
    write_json(out/'summary.json',dict(version='WHV-D1',proof=inputs,summary=analyses))
    print('Private linked report complete. Review disclosure before summarizing results.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    report(args.root,args.out)
