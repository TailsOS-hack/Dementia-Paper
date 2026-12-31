"""WHV-L16. Model stability across scanners and both motion conditions."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cortex.study import (center_explain as explain, center_replay_check as recount,
                          center_technical as original, group_audit as audit,
                          group_lock as lock, group_report as report, group_train as train,
                          local_technical as prior, reference_fields as volunteers)
from cortex.study.brainlat_release import packed, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


EXPOSURES = ('across', *original.CONDITIONS[1:])
RUNS = ('first', 'repeat')


def signature(root, study):
    folder = root/report.OUT
    recheck = read(folder/'recheck.json')
    require(recheck['source'] == digest(folder/'summary.json') and
            recheck['verifier'] == digest(Path(audit.__file__)) and
            read(folder/'summary.json')['method'] == report.identity(root),
            'Clinical development outputs not verified')
    records = root/'center-training/results'
    proof = records/(study+'-recheck.json')
    done = read(proof)
    require(done['method'] == study and done['summary'] == digest(records/(study+'.json')) and
            done['records'] == digest(records/(study+'-records.json')) and
            done['code'] == digest(Path(recount.__file__)), 'Original technical scores not verified')
    return dict(exposure=study, development=digest(folder/'recheck.json'),
                audit=digest(proof), inputs=original.track(root, study), method=digest(Path(__file__)),
                scripts={m.__name__:digest(Path(m.__file__)) for m in
                         (prior, recount, volunteers, lock, report, audit, explain, original)})


def view(rows, arm):
    """Map the original paired evaluator's E and V slots to fixed and adaptive fits."""
    require(arm in ('E', 'V') and tuple(original.KINDS) == ('E', 'V'),
            'Invalid fixed and adaptive comparison')
    answer = []
    for row in rows:
        if 'scores' not in row:
            answer.append(row)
            continue
        z = row['scores']
        require(set(z) == set(lock.ALL), 'Missing technical comparator')
        answer.append(dict(row, scores={'E': z[arm], 'V': z['Adaptive'+arm]}))
    return answer


def comparison(rows, study, links, reference, rules, reps=10_000):
    result, proofs = {}, {}
    for arm in ('E', 'V'):
        records = view(rows, arm)
        summary = original.evaluate(records, study, links, reps)
        require(all(summary[k] == reference[k] for k in ('reps','acquired','failed','scored','replays')),
                'Wrong number of technical records')
        for name, table in summary['conditions'].items():
            before = reference['conditions'][name]
            require({k:v for k,v in table.items() if k != 'analysis'} ==
                    {k:v for k,v in before.items() if k != 'analysis'},
                    'Missing repeated acquisition or different pairing')
            current = table['analysis']
            old = before['analysis']
            require((current is None) == (old is None) and
                    (current is None or current['models']['E'] == old['models'][arm]),
                    'Control no longer reproduces its earlier results')
        policy = {'V':rules['Adaptive'+arm], 'E':rules[arm]}
        proofs[arm] = recount.technical(records, summary, study, policy, reps)
        result[arm] = summary
    return dict(results=result, checks=proofs)


def replay(root, study, sources, repeat):
    data, _, cuts, fitted, previous = lock.verify(root, repeat)
    out = train.folder(root, repeat)
    before = root/('center-training-repeat' if repeat else 'center-training')
    models = lock.load(out, before, data, fitted, previous, 7)
    params = cuts['7']['models']
    heads = {k: explain.Predictor(models[k], k[-1], params[k]) for k in lock.ALL}
    samples = volunteers.harmony(root) if study == 'harmony' else volunteers.motion(root)
    rows = []
    for i, (old, (person, condition, x, _, _)) in enumerate(zip(sources, samples, strict=True)):
        require((old['person'], old['condition']) == (person, condition) and
                (x is not None) == ('scores' in old), 'Unmatched reference scan')
        if x is None:
            rows.append(old)
        else:
            values = {k:h.score(x) for k,h in heads.items()}
            require({k:values[k] for k in ('E','V')} == old['scores'], 'Changed technical reference')
            rows.append(dict(old, scores=values))
        if (i+1) % 20 == 0:
            print('L16 ·', study, 'repeat' if repeat else 'first', i+1, 'of', len(sources), flush=True)
    return rows, params


def run(root, study):
    torch.set_num_threads(2)
    method = signature(root, study)
    folder = root/report.OUT/'technical'
    private(folder)
    original_rows, links, ref = prior.read_prior(root, study)
    reports = {}
    for run_name in RUNS:
        rows, parameters = replay(root, study, original_rows, run_name == 'repeat')
        verified = comparison(rows, study, links, ref, parameters)
        path = folder/(study+'-'+run_name+'.json')
        store(path, packed(dict(method=method, rows=rows)))
        reports[run_name] = dict(receipt=digest(path), **verified)
    require(signature(root, study) == method, 'Inputs changed during comparison')
    store(folder/(study+'.json'), packed(dict(method=method, **reports)))
    print('Checked', study, 'for both executions.')


def recommendation(clinical, technical):
    tests = {}
    development = {}
    for run_name in RUNS:
        tests[run_name] = {}
        criteria = clinical[run_name]['criteria']
        require(set(criteria) == {'both_classes','ranking','coverage','mean_preserved',
                                  'positive_minimum'} and
                all(isinstance(v, bool) for v in criteria.values()), 'Wrong criteria')
        development[run_name] = all(criteria.values())
        for name in EXPOSURES:
            study = 'harmony' if name == 'across' else 'motion'
            conditions = technical[study][run_name]['results']['E']['conditions']
            item = conditions[name]['analysis']
            change = item['contrasts']['V-E']['relative']['estimate'] if item is not None else None
            tests[run_name][name] = change is not None and change <= 0
    return dict(technical=tests, development=development,
                new_experiment=all(development.values()) and all(all(x.values()) for x in tests.values()),
                replace_application=False, clinical_use=False)


def combine(root):
    torch.set_num_threads(2)
    folder = root/report.OUT/'technical'
    clinical = read(root/report.OUT/'summary.json')
    pair = {}
    hashes = {}
    for name in ('harmony', 'motion'):
        doc = read(folder/(name+'.json'))
        require(doc['method'] == signature(root, name), 'Changed technical evidence')
        originals, links, reference = prior.read_prior(root, name)
        for run_name in RUNS:
            stamp = folder/(name+'-'+run_name+'.json')
            require(digest(stamp) == doc[run_name]['receipt'], 'Changed technical receipt')
            source = read(stamp)
            require(source['method'] == doc['method'], 'Different methods in technical records')
            rules = lock.verify(root, run_name == 'repeat')[2]['7']['models']
            for old, new in zip(originals, source['rows'], strict=True):
                common = new if 'scores' not in new else dict(new, scores={k:new['scores'][k]
                                                                          for k in ('E','V')})
                require(common == old, 'Changed a volunteer or reference')
            replayed = comparison(source['rows'], name, links, reference, rules)
            require(all(doc[run_name][k] == v for k,v in replayed.items()),
                    'Reproduced estimates do not agree')
        pair[name] = doc
        hashes[name] = digest(folder/(name+'.json'))
    answer = recommendation(clinical, pair)
    store(folder/'decision.json', packed(dict(technical_files=hashes, **answer)))
    print('Both technical analyses checked against first and repeated fits.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=('harmony','motion','combine'))
    args = cli.parse_args()
    if args.mode == 'combine':
        combine(args.root)
    else:
        run(args.root, args.mode)
