"""Illustrative fixed-site power scenarios. Reads no clinical data, authorizes no trial."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from research.dementia_round3.sample_size import simulate_plan
from cortex.study.cache import write_json,private


def paired_cells(old,new,discordance):
    """Joint correctness ordered as both, reference only, candidate only, neither."""
    both=(old+new-discordance)/2
    values=[both,old-both,new-both,1-old-new+both]
    if min(values)<-1e-12 or max(values)>1+1e-12:
        raise ValueError('Impossible discordance')
    return [round(v,10) for v in values]


# Hypotheses only. Deliberately independent of observed development performance.
# Within each hypothetical institution sensitivity and specificity are equal.
SCENARIOS={
    'high_gain':[(.80,.90,.16),(.80,.90,.16)],
    'same_gain_more_disagreement':[(.80,.90,.26),(.80,.90,.26)],
    'at_target':[(.85,.90,.15),(.85,.90,.15)],
    'weak_second_site':[(.80,.90,.16),(.78,.83,.17)]
}


def design(count,scenario):
    return {'sites':[dict(site_id=f'institution_{j+1}',
              classes={key:dict(n=count,correctness_probabilities=paired_cells(*triple))
                       for key in ('CN','AD')}) for j,triple in enumerate(SCENARIOS[scenario])]}


def simulate(out):
    private(out)
    summaries=[]
    for s,scenario in enumerate(SCENARIOS):
        for i,n in enumerate([50,100,200,300,500]):
            target=out/f'{scenario}_{n}.json'
            seed=90107+10*s+i
            reps,boot=(5000,10000) if scenario=='high_gain' and n in (200,300) else (2000,1000)
            a=design(n,scenario)
            if target.is_file():
                r=json.loads(target.read_text())
                if (r['assumptions'],r['simulations'],r['bootstrap_replicates'],r['seed'])!=(a,reps,boot,seed):
                    raise ValueError('Stale simulation. Use a fresh folder')
            else:
                r=simulate_plan(a,simulations=reps,bootstrap_replicates=boot,seed=seed)
                write_json(target,r)
            summaries.append(dict(scenario=scenario,per_site_class=n,n=r['total_patients'],
                                  probability=r['joint_gate_power'],mc=r['joint_gate_power_95ci'],
                                  parts=r['component_pass_proportions'],draws=reps,bootstrap=boot))
            print(scenario,n,round(r['joint_gate_power'],4),flush=True)
    write_json(out/'summary.json',dict(status='hypothetical planning only',results=summaries))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    simulate(cli.parse_args().out)
