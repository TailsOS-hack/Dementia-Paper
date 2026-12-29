"""A calibration sample diagnostic for the original model. Never changes a call."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re
from scipy.special import expit

VERSION = 'WHV-U2'
EPS = 1e-6


def _valid(value):
    return type(value) in (float,int) and math.isfinite(value)


def _check(test):
    if not test:
        raise ValueError('Cannot verify cutoff sensitivity.')


def fingerprint(card):
    data=json.dumps(card,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(data.encode('ascii')).hexdigest()


def check_card(card,model):
    """Private fitted cutoffs only. No source records are needed at inference."""
    _check(isinstance(card,dict) and set(card)=={'version','model','counts','endpoints',
           'slope','offset','threshold','guards'})
    _check(card['version']==VERSION and model.arm=='E' and card['counts']==[21,11])
    _check(isinstance(card['model'],str) and re.fullmatch('[0-9a-f]{64}',card['model'])
           and model.fingerprint==card['model'])
    a,b,t=card['slope'],card['offset'],card['threshold']
    _check(all(_valid(v) for v in (a,b,t)) and a>0 and 0<t<1 and
           (a,b,t)==(model.slope,model.offset,model.threshold))
    bounds=card['endpoints']
    guards=card['guards']
    _check(type(bounds) is list and len(bounds)==3 and all(_valid(z) for z in bounds)
           and bounds==sorted(bounds) and abs(expit(a*bounds[1]+b)-t)<=1e-14)
    _check(type(guards) is list and len(guards)==3)
    for z,pair in zip(bounds,guards,strict=True):
        _check(type(pair) is list and len(pair)==2 and all(_valid(v) for v in pair)
               and pair[0]<z<pair[1])


def at_raw(x,lo,cut,hi):
    """Smallest omission size permitting reversal. Zero means none through two."""
    _check(all(_valid(v) for v in (x,lo,cut,hi)) and lo<=cut<=hi)
    if cut<=x<hi:
        return 1
    return 2 if lo<=x<cut else 0


def inspect(card,model,explanation):
    check_card(card,model)
    raw=explanation.raw
    _check(len(raw)==3 and all(_valid(r) for r in raw))
    x=math.fsum(raw)/3
    p=explanation.probability
    _check(_valid(p) and 0<=p<=1 and abs(expit(model.slope*x+model.offset)-p)<=EPS and
           (p>=model.threshold)==explanation.called_ad and explanation.threshold==model.threshold)
    # Do not resolve a numerical boundary with a different precision.
    if any(l<=x<=h for l,h in card['guards']) or abs(p-model.threshold)<=EPS:
        return dict(near=True,minimum=None)
    _check((x>=card['endpoints'][1])==explanation.called_ad)
    return dict(near=False,minimum=at_raw(x,*card['endpoints']))


def local(model,explanation):
    path=Path(__file__).parent/'weights'/'release.json'
    if not path.is_file():
        return None
    try:
        if path.stat().st_size>8192:
            return None
        release=json.loads(path.read_text())
        card=release['cutoff']
        _check(release['cutoff_sha256']==fingerprint(card) and
               release['sha256']==model.fingerprint)
        return inspect(card,model,explanation)
    except (OSError,KeyError,TypeError,ValueError,OverflowError,AttributeError,RecursionError):
        return None
