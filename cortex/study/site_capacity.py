"""Prospective feasibility from hypothetical aggregate recruitment limits only.

The original study's criteria and statistical implementation are unchanged.
Use rational arithmetic for the class count and fixed-probability calculations.
Never use this for selecting subjects, sites or cutoffs after observing outcomes.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import json
import math


def check_count(n):
    if type(n) is not int or n<0:
        raise ValueError('Expected a nonnegative count')


def chance(p):
    if isinstance(p,bool):
        raise ValueError('Expected a probability')
    v = Fraction(str(p))
    if v<0 or v>1:
        raise ValueError('Probability outside the unit interval')
    return v


def needed(n):
    """Minimum correct with rate >= 85% and exact two-sided 95% lower >= 80%."""
    check_count(n)
    if not n:
        return None
    # At p=4/5 the binomial upper tail must be no larger than 1/40.
    limit = 5**n
    term,tail,minimum = 4**n,0,None
    k = n
    while 20*k>=17*n:
        tail += term
        if 40*tail>limit:
            break
        minimum = k
        term = term*k//(4*(n-k+1))
        k -= 1
    return minimum


def probability(n,p):
    """Each eligible person counts once. A failure is an incorrect result."""
    p = chance(p)
    k = needed(n)
    if k is None:
        return Fraction(0)
    a,b = p.numerator,p.denominator
    numerator = sum(math.comb(n,j)*a**j*(b-a)**(n-j) for j in range(k,n+1))
    return Fraction(numerator,b**n)


@lru_cache(maxsize=128,typed=True)
def ceiling(limit,p):
    """Upper bounds for passing at least two specified sites in one class.

    Check every possible positive size up to the recruitment limit. For an
    arbitrary number of sites >=2, passing all implies passing the first two.
    The joint probability at those two is at most their smaller marginal.
    If independent, it is their product. No distribution for site sizes is
    assumed. Assumes binomial marginals, each with success probability at
    most p, and count allocation chosen without seeing the outcomes.
    """
    check_count(limit)
    p = chance(p)
    best = [Fraction(0)]
    for n in range(1,limit+1):
        best.append(max(best[-1],probability(n,p)))
    free = best[limit//2]
    paired = max(best[n]*best[limit-n] for n in range(limit//2+1))
    return free,paired


def scenario(ad,cn,coverage,conditional):
    """Apply one illustrative upper rate for both classes and every site."""
    check_count(ad)
    check_count(cn)
    available = chance(coverage)
    conditional = chance(conditional)
    p = available*conditional
    any_ad,ind_ad = ceiling(ad,p)
    any_cn,ind_cn = ceiling(cn,p)
    return dict(ad=ad,cn=cn,coverage=float(available),conditional=float(conditional),
                unconditional=float(p),any_dependence=float(min(any_ad,any_cn)),
                independent_ad=float(ind_ad),independent_cn=float(ind_cn),
                independent_all=float(ind_ad*ind_cn))


def examples():
    # Published baseline counts, before MRI availability or diagnostic review.
    # Deliberately optimistic capacities, never represented as an eligible roster.
    return dict(scope='Illustrative ceilings. No clinical data or performance estimate.',
                minimum=[dict(n=n,correct=needed(n)) for n in [11,16,17,20,25,30,40,50,63,100,200,300,500]],
                bounds=[scenario(126,236,c,r) for r in ['.85','.90','.95'] for c in ['1','.98','.95','.90']])


if __name__=='__main__':
    print(json.dumps(examples(),indent=2,allow_nan=False))
