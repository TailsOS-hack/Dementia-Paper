"""Artificial derivative, attribution and confidence summaries. No study inputs."""
from __future__ import annotations

from copy import deepcopy
import unittest

import numpy as np
from scipy.special import expit

from cortex.study import (center_audit as a, center_experiments as ex, center_explain,
                          center_map_check as maps, center_planes, center_trace_check as traces)
from cortex.study.prepare import require


def params():
    out = {}
    for i,mask in enumerate((6,5,3)):
        out[str(mask)] = dict(models={k:dict(threshold=None if i else .5,balanced=.6,
                                              slope=.9,offset=.125) for k in a.NEURAL})
    return out


def plane_fixture(count=11):
    rules = params()
    rules['3']['models']['A'].update(threshold=None,balanced=None,slope=None,offset=None)
    entries = {c:[] for c in a.GROUPS}
    rows,obs,fields = [],[],[]
    for j,c in enumerate(a.GROUPS):
        for i in range(count):
            accepted = i!=2
            r = dict(accepted=accepted,origin=dict(center=c))
            rows.append(r)
            if not accepted:
                r.update(failure='example')
                entries[c].append(dict(accepted=False,failure='example'))
                fields.append(None)
                obs.append(dict(header=dict(labels=None,replay=False),result=entries[c][-1]))
                continue
            order = [(v+j)%3 for v in range(3)]
            frame = np.eye(4)
            frame[:3,:3] = np.eye(3)[:,order]
            frame[:3,1] *= -1
            r['segmentation'] = str(len(rows))
            tag = dict(key=r['segmentation'],frame=frame.tolist())
            r.update(shape=[30,60,100],grid=np.eye(4).tolist(),brain_axes=[25,50,75],
                     coverage=dict(integration='interval'))
            axes = [dict(physical=('SI','AP','RL')[order[q]],acquired=r['shape'][q],
                         brain=r['brain_axes'][q]) for q in range(3)]
            values,calls = {},{}
            for k in a.NEURAL:
                rule = rules[str(7-a.BITS[c])]['models'][k]
                calls[k] = rule['threshold'] is not None
                if rule['slope'] is None:
                    continue
                active = i!=0 or k!='B'
                values[k] = [dict(active=b-int(k=='A') if active else 0,total=.25 if active else 0.,
                                  error=0.,scaled_error=0.,frames_for_90=b//2 if active else None)
                             for b in r['brain_axes']]
            d = dict(accepted=True,axes=axes,interval=True,results=values,decisions=calls)
            fields.append(tag)
            entries[c].append(d)
            obs.append(dict(header=dict(labels=tag,replay=i==0 or (i>=10 and i%10==0)),result=d))
    doc = dict(replay=sum(d['header']['replay'] for d in obs),observations=ex.canonical(entries),
               groups={k:center_planes.group(v) for k,v in entries.items()},
               overall=center_planes.group([d['result'] for d in obs]))
    return doc,rows,obs,rules,fields


def artificial_map(spec,k,z,i):
    def vector(v):
        p = float(np.float32(expit(.9*v+.125)))
        return dict(raw=float(v),p=p,call=None if spec['threshold'] is None else p>=.5)
    terms = dict(regional=.3*z,intercept=.125,local=.125 if k=='V' else 0.)
    terms['global_term'] = z-sum(terms.values())
    signal = .5+i/10
    axes = [dict(active=m-1,any=m,planes=m+1,total=signal) for m in (57,59,61)]
    gradient = dict(axes=axes,by_channel=[signal+1]+[.25]*9,signal=signal+1,other=2.25,
                    intensity_inside=signal)
    mask = dict(positive=True,flat=False,outside=(i%3)/8.,boundary=.125,
                inside_boundary_fraction=.1,positive_fraction=.65)
    focus = dict(share=.02,decile=None if i%4==0 else .18,positive=.097,mask=mask)
    report = dict(profile=focus,positive=True,parity=0.,error=1.e-8,peak=.1)
    match = dict(fraction=.09,occupancy_mismatch=.125,tissue_mismatch=.015)
    changed = None
    if i%4!=int(k=='V'):
        changed = dict(count=12,fraction=.1,low=match.copy(),random=match.copy())
        v = (i%5)/100.
        for mode,t in [('all',1.),('intensity',.5)]:
            changed[mode] = dict(**center_explain.effects(.5,[.5-v*t,.499,.49,.505,.51,.52]),
                                 dose=2500.*t+i,matched_dose=1000.*t+i)
    out = dict(pool_difference=1.e-7,reconstruction=1.e-7,terms=terms,gradient=gradient,
               full=vector(z),limited=vector(terms['intercept']+terms['regional']),map=report,edit=changed)
    if k=='V':
        out.update(without_local=vector(z-.125))
    return out


def map_fixture(sizes=(9,10,11),reps=21):
    rules = params()
    rows,data,predictions = [],[],[]
    rng = np.random.default_rng(78)
    for c,n in zip(a.GROUPS,sizes,strict=True):
        mask = str(7-a.BITS[c])
        for i in range(n):
            valid = i%14!=2
            row = dict(i=len(rows),origin=dict(center=c,y=i%2,age=51+(i*3)%32),accepted=valid)
            rows.append(row)
            d = dict(accepted=valid)
            data.append(d)
            rec = {}
            predictions.append({mask:rec})
            if not valid:
                row['failure'] = d['failure'] = 'simulated'
                continue
            for k in ('E','V'):
                p = rules[mask]['models'][k]
                rec[k] = rng.normal(size=3).tolist()
                d[k] = artificial_map(p,k,a.scores(rec[k],p)[0],i)
                d[k]['full']['p'] = a.scores(rec[k],p)[1]
            d['agreement'] = dict(rank=(i%3-1)*.2,dice=.3 if i%4 else None)
    doc = dict(observations=ex.canonical(data),**ex.summarize(rows,data,rules,reps))
    return rows,data,rules,predictions,doc,reps


class Recount(unittest.TestCase):
    def test_three_axes_same_mass_and_absent_calibration(self):
        output = traces.check(*plane_fixture())
        self.assertEqual(output,dict(records=33,accepted=30,stack_replays=6,scored_volumes=110,
                                     axis_profiles=330,plane_tables=64))

    def test_permutation_and_frame_receipt_checked_together(self):
        inputs = plane_fixture()
        inputs[-1][0]['frame'] = np.eye(4)[:,[1,0,2,3]].tolist()
        with self.assertRaisesRegex(ValueError,'Original axes'):
            traces.check(*inputs)

    def test_silent_trace_and_counterfeited_mass(self):
        for key,value in (('total',2.),('active',-1),('scaled_error',.1),('frames_for_90',0)):
            f = plane_fixture()
            f[2][0]['result']['results']['B'][1][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                traces.check(*f)

    def test_reference_subsample_and_missing_class(self):
        f = plane_fixture()
        f[2][10]['header']['replay'] = False
        with self.assertRaisesRegex(ValueError,'subsample'):
            traces.check(*f)
        f = plane_fixture()
        f[2][-1]['result']['decisions']['V'] = True
        with self.assertRaisesRegex(ValueError,'cutoff'):
            traces.check(*f)

    def test_direction_count_not_duplicated(self):
        f = plane_fixture()
        f[0]['overall']['models']['A']['SI']['active_planes'] += 1
        with self.assertRaisesRegex(ValueError,'activity'):
            traces.check(*f)

    def test_missing_edit_and_call_and_paired_interval(self):
        output = maps.check_maps(*map_fixture())
        self.assertEqual(output['scored_models'],54)
        self.assertEqual(output['descriptive'],336)
        self.assertEqual(output['ablation_metrics'],736)
        self.assertTrue(0<2*output['paired']<output['edits']<54)

    def test_paired_difference_reconstructed_before_averaging(self):
        f = map_fixture()
        f[4]['groups']['CLB']['paired']['V-E.edit.all.relative']['ci'][1] = 1.
        with self.assertRaisesRegex(ValueError,'Summary value'):
            maps.check_maps(*f)

    def test_wrong_omitted_logits(self):
        f = map_fixture()
        f[3][0]['6']['E'][0] += .25
        with self.assertRaisesRegex(ValueError,'omitted scores'):
            maps.check_maps(*f)

    def test_changed_call_without_threshold(self):
        f = map_fixture()
        f[1][-1]['V']['without_local']['call'] = True
        f[4]['observations'] = ex.canonical(f[1])
        with self.assertRaisesRegex(ValueError,'Changed call'):
            maps.check_maps(*f)

    def test_damaged_gradient_map_and_reconstruction(self):
        for key,target in [(('gradient','signal'),2.25),(('terms','intercept'),1.25),
                           (('map','parity'),.02),(('limited','p'),.91)]:
            f = map_fixture()
            self.assertNotEqual(f[1][0]['V'][key[0]][key[1]],target)
            f[1][0]['V'][key[0]][key[1]] = target
            f[4]['observations'] = ex.canonical(f[1])
            with self.subTest(key=key),self.assertRaises(ValueError):
                maps.check_maps(*f)

    def test_no_averaging_without_a_center(self):
        f = map_fixture()
        s = f[4]['overall']['models']['E_full']['sensitivity']
        self.assertIsNone(s['estimate'])
        s['estimate'] = .7
        with self.assertRaisesRegex(ValueError,'Unavailable'):
            maps.check_maps(*f)

    def test_occupancy_is_mass_and_not_a_probability(self):
        s = artificial_map(params()['6']['models']['E'],'E',1.,1)['edit']
        s['random']['occupancy_mismatch'] = 1.002
        maps.effect(s)
        s['random']['tissue_mismatch'] = 1.002
        with self.assertRaisesRegex(ValueError,'matching summary'):
            maps.effect(s)

    def test_distinct_failure_reason_required(self):
        f = plane_fixture()
        f[1][2]['failure'] = 'different'
        with self.assertRaisesRegex(ValueError,'exclusion'):
            traces.check(*f)

    def test_no_absolute_of_mean_substitution(self):
        s = artificial_map(params()['6']['models']['E'],'E',1.,1)['edit']
        maps.effect(s)
        bad = deepcopy(s)
        bad['intensity']['absolute'] = .2
        with self.assertRaisesRegex(ValueError,'absolute contrast'):
            maps.effect(bad)
        bad = deepcopy(s)
        bad['all']['relative'] = .2
        with self.assertRaisesRegex(ValueError,'Summary value'):
            maps.effect(bad)
        bad = deepcopy(s)
        bad['intensity']['matched_dose'] *= 10
        with self.assertRaisesRegex(ValueError,'matched dose'):
            maps.effect(bad)


if __name__=='__main__':
    p = traces.check(*plane_fixture(101))
    m = maps.check_maps(*map_fixture((32,67,182),10_000))
    require(p['records']==303 and p['stack_replays']==33 and m['records']==281 and
            m['descriptive']==336 and m['ablation_metrics']==736 and m['paired']>0,
            'Synthetic accounting changed')
    print('Rehearsed artificial trace and map checks',p,m)
