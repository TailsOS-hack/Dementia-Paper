"""Public design illustration, using group counts only. No images or fitted models.

The EDSD rows are a planning illustration from the published DTI table, not
a T1 inventory. See docs/whole-volume/source-composition.md for applicability.
"""
from __future__ import annotations

from fractions import Fraction
import json

from cortex.study import site_capacity


# (contributing center, AD count, control count) in fixed roster order.
DEVELOPMENT=(('Besga',21,11),('COB',22,45),('CLB',107,75))
# EDSD Table 3. Only published class totals for DTI. Multiple devices may
# share a center. Zero binary participants on a device are intentional.
# https://doi.org/10.1016/j.neuroimage.2016.03.067
HISTORICAL=(('I',0,0),('II',17,16),('III',0,24),('IV',9,20),('V',16,8),
            ('VI',4,9),('VII',16,16),('VIII',1,17),('IX',15,14),('IX',0,10),
            ('X',26,20),('XI',20,20),('XI',15,20))


def groups(table,merge=True):
    result={}
    for i,(name,a,b) in enumerate(table):
        if not isinstance(name,str) or not name:
            raise ValueError('Missing center code')
        site_capacity.check_count(a)
        site_capacity.check_count(b)
        x,y=result.get(name,(0,0)) if merge else (0,0)
        result[name if merge else i]=(x+a,y+b)
    return tuple(result.values())


def total(rows):
    a,b=sum(k[0] for k in rows),sum(k[1] for k in rows)
    if min(a,b)<2:
        raise ValueError('Need a training member of each class after the pair is omitted')
    return a,b


def best(rows):
    """Largest apparent balanced accuracy from a constant call per group."""
    a,b=total(rows)
    value=sum(max(x*b,y*a) for x,y in rows)
    return Fraction(value,2*a*b)


def held_pair(rows):
    """Leave out one representative of each class per opposing pair.

    Train a table rule on the remaining group counts. Ties and empty groups
    receive half credit. The pair's two members share one fitted rule.
    """
    a,b=total(rows)
    correct=matched=within=0
    def credit(z):
        return 1+int(z>0)-int(z<0)
    for i,(x,_) in enumerate(rows):
        for j,(_,y) in enumerate(rows):
            if not x*y:
                continue
            def difference(k):
                m,n=rows[k]
                return (m-int(i==k))*(b-1)-(n-int(j==k))*(a-1)
            value=credit(difference(i))+credit(-difference(j))
            correct+=x*y*value
            if i==j:
                matched+=x*y
                within+=x*y*value
    if matched and within!=2*matched:
        raise ArithmeticError('Same-group predictions must agree')
    return dict(paired=Fraction(correct,4*a*b),pairs=a*b,within=matched,
                within_accuracy=Fraction(within,4*matched) if matched else None)


def capacity(rows):
    counts=[(a,b) for a,b in rows if min(a,b)>0]
    allowed=[]
    for a,b in counts:
        x,y=site_capacity.needed(a),site_capacity.needed(b)
        if x is not None and y is not None:
            allowed.append([a,b,a-x,b-y])
    return dict(total_groups=len(rows),both=len(counts),feasible=len(allowed),
                ceilings=allowed)


def illustration(table,merge=True):
    rows=groups(table,merge)
    a,b=total(rows)
    return dict(ad=a,cn=b,apparent=best(rows),**held_pair(rows),**capacity(rows))


def examples():
    if total(groups(HISTORICAL))!=(139,194) or total(groups(DEVELOPMENT))!=(150,131):
        raise ArithmeticError('Source table totals changed')
    return dict(development=illustration(DEVELOPMENT),historical_centers=illustration(HISTORICAL),
                historical_scanners=illustration(HISTORICAL,False))


if __name__=='__main__':
    print(json.dumps(examples(),default=float,indent=2,allow_nan=False))
