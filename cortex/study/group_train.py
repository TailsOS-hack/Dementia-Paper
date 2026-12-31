"""WHV-L16. Matched full-volume E and V fits using adaptive source-class weights."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch

from cortex.study import (brainlat_prepare as prep, center_lock as original,
                          center_networks as nets, center_sampling as sampling,
                          center_train as base, fit, group_risk as policy)
from cortex.study.brainlat_release import packed, sha, store
from cortex.study.cache import private
from cortex.study.overlap import read
from cortex.study.prepare import digest, require


FOLDER = 'adaptive-training'
ARMS = ('E', 'V')
PLAN = Path(__file__).resolve().parents[2]/'docs/whole-volume/group-risk.md'
COUNT = 42


def keys():
    return [(mask, kind, seed) for mask, kind, seed in base.keys() if kind in ARMS]


def folder(root, repeat):
    out = root/(FOLDER + ('-repeat' if repeat else ''))
    require(not out.is_symlink(), 'Linked training directory')
    return out


def identity(root, device):
    previous = root/base.FOLDER
    require(read(previous/'method.json') == base.method(root, device),
            'Use the original device and environment')
    return dict(study='WHV-L16', plan=digest(PLAN), train=digest(Path(__file__)),
                policy=digest(Path(policy.__file__)), previous=digest(previous/'complete.json'),
                baseline=digest(previous/'method.json'), network=digest(Path(nets.__file__)),
                loader=digest(Path(base.__file__)), verified=digest(Path(original.__file__)),
                device=device, epochs=nets.EPOCHS, batch=nets.BATCH, total=COUNT)


def one(data, mask, kind, seed, device, epochs=nets.EPOCHS):
    require(kind in ARMS and mask in sampling.SPLITS and seed in nets.SEEDS and
            1 <= epochs <= nets.EPOCHS, 'Invalid adaptive fit settings')
    start = time.monotonic()
    ids, labels, b = base.subset(data.records, mask, kind)
    actual, centers, _ = sampling.parameters(data.records, ids)
    require(np.array_equal(labels, actual), 'Labels changed between steps')
    cells, p = policy.layout(centers, labels, b)
    u = np.zeros_like(p)
    m = base.setup(kind, data.records, ids, seed).to(device)
    opt = fit.optimizer_for(m)
    eta = [g['lr'] for g in opt.param_groups]
    order_rng = np.random.default_rng(seed+1009*mask)
    noise_rng = torch.Generator().manual_seed(seed+8191*mask)
    y = torch.as_tensor(labels, dtype=torch.float32)
    history = []
    trajectory = []
    for epoch in range(epochs):
        weights, q = policy.weights(b, cells, p, u)
        if epoch == 0:
            require(np.array_equal(weights, b), 'Incorrect baseline weights')
        w = torch.as_tensor(weights, dtype=torch.float32)
        factor = min(1., (epoch+1)/3)*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)
        for group, rate in zip(opt.param_groups, eta, strict=True):
            group['lr'] = rate*factor
        m.train()
        loss_total = torch.zeros((), device=device)
        correct = torch.zeros((), device=device)
        order = order_rng.permutation(len(ids))
        batches = np.array_split(order, math.ceil(len(ids)/nets.BATCH))
        trace = []
        for j in batches:
            x = data.batch(ids[j], kind, device, noise_rng)
            label = y[j].to(device)
            scale = w[j].to(device)
            opt.zero_grad(set_to_none=True)
            loss, value = nets.objective(m, x, label, scale)
            trace.append(value.detach().clone())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 3., foreach=False)
            opt.step()
            if kind == 'V':
                m.project()
            loss_total += loss.detach()*len(j)
            correct += ((value.detach() >= 0) == label).sum()
        mean = loss_total.item()/len(ids)
        logits = np.full(len(ids), np.nan, dtype='d')
        logits[order] = torch.cat(trace).cpu().numpy()
        require(math.isfinite(mean) and int(correct.item()) == int(((logits >= 0) == labels).sum()),
                'Incomplete combined logit trajectory')
        risks, after = policy.update(logits, labels, b, cells, p, u)
        history.append([epoch+1, mean, int(correct.item())])
        trajectory.append(dict(order=sha(packed(order.tolist())), logits=logits.tolist(),
                               q=q.tolist(), risk=risks.tolist(), before=u.tolist(), after=after.tolist(),
                               weights=sha(w.numpy().tobytes()), effective=sampling.effective(weights)))
        u = after
    m.cpu().eval()
    require(all(torch.isfinite(a).all().item() for a in m.state_dict().values()),
            'Nonfinite adaptive model')
    result = dict(kind=kind, seed=seed, mask=mask, device=device, indices=ids.tolist(),
                  effective=sampling.effective(b), history=history, p=p.tolist(), trace=trajectory,
                  parameters=sum(p.numel() for p in m.parameters()), seconds=time.monotonic()-start)
    return m, result


def prior(root, records):
    old = root/base.FOLDER
    proof = read(old/'lock.json')
    require(proof['method'] == original.basis(root, old) and digest(old/'lock.json') ==
            (root/'center-training-selection.sha256').read_text().strip(),
            'Unsealed baseline training run')
    return original.unchanged(old, records)


def verify_one(root, out, records, reference, key, device):
    mask, kind, seed = key
    name = base.name(mask, kind, seed)
    current = base.verify_fit(out/name, records, *key, device)
    stamp = root/base.FOLDER/(name+'.json')
    require(digest(stamp) == reference['fits'][name]['record'], 'Changed baseline history')
    original_record = read(stamp)
    candidate = read((out/name).with_suffix('.json'))
    require(all(candidate[k] == original_record[k] for k in
                ('kind', 'seed', 'mask', 'device', 'indices', 'parameters', 'effective')) and
            len(candidate['trace']) == nets.EPOCHS and
            candidate['history'][0] == original_record['history'][0],
            'Baseline inputs, initialization or first epoch differ')
    return current


def check(root, out, records):
    require(out in (folder(root, False), folder(root, True)) and
            not (out/'method.json').is_symlink(), 'Unknown adaptive location')
    method = read(out/'method.json')
    device = method['device']
    require(method == identity(root, device), 'Different adaptive training environment')
    reference = prior(root, records)
    proofs = {}
    for key in keys():
        proofs[base.name(*key)] = verify_one(root, out, records, reference, key, device)
    require(len(proofs) == COUNT and set(proofs) == {p.stem for p in out.glob('*.pt')} and
            set(proofs) == {p.stem for p in out.glob('[1-7]-*.json')}, 'Unexpected checkpoint set')
    return dict(method=digest(out/'method.json'), fits=proofs)


def train(root, repeat=False):
    torch.set_num_threads(2)
    device = read(root/base.FOLDER/'method.json')['device']
    require(device == 'mps' and torch.backends.mps.is_available(), 'Original accelerator unavailable')
    records = prep.validate(root, verify=False)
    ref = prior(root, records)
    out = folder(root, repeat)
    private(out)
    require(not (out/'lock.json').exists(), 'Training already locked')
    if repeat:
        first = folder(root, False)
        require(read(first/'complete.json') == check(root, first, records), 'Incomplete first run')
    store(out/'method.json', packed(identity(root, device)))
    data = base.Data(root, records)
    require(len(keys()) == COUNT and len(set(keys())) == COUNT, 'Changed schedule')
    for pos, key in enumerate(keys(), 1):
        name = base.name(*key)
        path = out/name
        stamp = path.with_suffix('.json')
        require(not any(path.with_suffix(ext).is_symlink()
                        for ext in ('.json', '.pt', '.pending', '.next')), 'Linked checkpoint')
        if not stamp.exists():
            m, report = one(data, *key, device)
            base.write_fit(path, m, report)
        verify_one(root, out, records, ref, key, device)
        print('L16 · matched fits', pos, 'of', COUNT, '·',
              round(read(stamp)['seconds'], 1), 's', flush=True)
    store(out/'complete.json', packed(check(root, out, records)))
    print('All 42 initial epochs matched their original reference.')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--repeat', action='store_true')
    args = cli.parse_args()
    train(args.root, args.repeat)
