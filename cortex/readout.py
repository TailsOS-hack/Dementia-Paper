"""Verified log-odds decomposition of the frozen anatomy-assisted score."""
from __future__ import annotations
import math
import numpy as np
import torch
from cortex.networks import WIDTH
from cortex.inference import TOLERANCE

NAMES=('Cerebral cortex','Cerebral white matter','Lateral ventricles','Hippocampi',
       'Inferior ventricular horns','Amygdalae','CSF label','Thalami')


@torch.no_grad()
def explain_readout(ensemble,x,probability):
    """Sum signed terms before sigmoid. Never infer causation from coefficients."""
    if ensemble.arm!='E':
        return None
    data=ensemble._input(x)
    if data.shape[0]!=1:
        raise ValueError('One case required')
    rows=[]
    for model in ensemble.models:
        logit,acts=model(data,capture=True)
        pooled=acts.mean((2,3,4))[0]
        spatial=model.fc(pooled[:WIDTH]).item()
        anatomy=(pooled[WIDTH:]-model.centre)/model.spread*model.regional.weight[0]
        parts=[spatial,*anatomy.tolist()]
        if not np.isfinite(parts).all() or abs(math.fsum(parts)-logit.item())>1e-4:
            return None
        rows.append(parts)
    scaled=ensemble.slope*np.mean(rows,axis=0)
    intercept=ensemble.offset
    total=math.fsum([*scaled,intercept])
    reconstructed=1./(1.+math.exp(-total)) if total>=0 else math.exp(total)/(1+math.exp(total))
    if (not math.isfinite(reconstructed) or abs(reconstructed-probability)>TOLERANCE
            or (reconstructed>=ensemble.threshold)!=(probability>=ensemble.threshold)):
        return None
    return dict(offset=intercept,spatial=float(scaled[0]),regional=float(scaled[1:].sum()),
                total=total,error=abs(reconstructed-probability),
                terms=[dict(name=name,value=float(value)) for name,value in zip(NAMES,scaled[1:])])
