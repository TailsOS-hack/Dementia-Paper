"""WHV-P5 area and bounded attention pooling. The pilot remains unchanged."""
from __future__ import annotations

import argparse
from copy import copy
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cortex import networks
from cortex.study import fit, freeze, paired_fit as base, paired_seal as seal
from cortex.study.cache import private, write_json
from cortex.study.overlap import read
from cortex.study.prepare import digest, require

VERSION = 'WHV-P5'
ARMS = ('M', 'O')
FLOOR = .25
LIMIT = 4.
SPLITS = base.omissions('F')


def area_weights(occupancy):
    """One continuous mass share per axial plane, with no slice threshold."""
    if occupancy.ndim != 4:
        raise ValueError('Expected participant, axial, row and column')
    area = occupancy.sum((-2, -1))
    return area / area.sum(1, keepdim=True)


def reweight(area, evidence):
    """Positive on the same support, with an explicit area-weight floor."""
    if evidence.shape != area.shape or area.ndim != 2:
        raise ValueError('Mismatched plane arrays')
    raw = area * torch.exp(math.log(LIMIT) * torch.tanh(evidence))
    return FLOOR * area + (1. - FLOOR) * raw / raw.sum(1, keepdim=True)


class VolumePool(networks.Planar):
    def __init__(self, arm):
        require(arm in ARMS, 'Unsupported weighting')
        super().__init__('B')
        self.arm = arm
        if arm == 'O':
            self.direction = nn.Parameter(torch.zeros(networks.WIDTH))

    def forward(self, x, valid=None, *, capture=False, chunk=0):
        if valid is not None or x.ndim != 5 or x.shape[1] != 2 or chunk:
            raise ValueError('Expected unpadded intensity and occupancy')
        n, _, depth, h, w = x.shape
        planes = x[:, 0].reshape(n * depth, 1, h, w)
        feat = self.encoder(planes)
        mean = feat.reshape(n, depth, networks.WIDTH, *feat.shape[-2:]).mean((-1, -2))
        area = area_weights(x[:, 1])
        weights = (reweight(area, (mean * self.direction).sum(-1))
                   if self.arm == 'O' else area)
        logits = self.fc((mean * weights.unsqueeze(-1)).sum(1)).squeeze(-1)
        if not capture:
            return logits
        return logits, weights, area, self.fc(mean).squeeze(-1)


def validate_input(x):
    require(x.ndim == 5 and x.shape[1] == 2 and min(x.shape) > 0 and
            torch.isfinite(x).all() and torch.all(x[:, 1] >= 0.) and
            torch.all(x[:, 1] <= 1.00001) and torch.all(x[:, 1].sum((1, 2, 3)) > 0),
            'Invalid intensity or occupancy')


def training_data(root):
    data = fit.Partition(root / 'tensors', 'E', 'train')
    require(len(data.ids) == 32 and data.valid is None and data.folds is not None and
            all(r['split'] == 'train' for r in data.rows), 'Unexpected training rows')
    data.x = data.x[:, :2].contiguous()
    validate_input(data.x)
    return data


def run(data, arm, seed, fold, device='cpu', epochs=networks.EPOCHS):
    """Same participant updates, random streams and learning rates as B."""
    require(arm in ARMS and data.folds is not None and data.x.shape[1] == 2 and
            data.arm == 'E' and data.valid is None, 'Wrong subset or feature channels')
    use = np.flatnonzero(data.folds != fold)
    omit = np.flatnonzero(data.folds == fold)
    n = len(use)
    npos = int(data.y[use].sum())
    require(0 < npos < n and not set(use).intersection(omit), 'Invalid training split')
    start = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1009 * (fold + 1))
    gen = torch.Generator().manual_seed(seed + 8191 * (fold + 1))
    model = VolumePool(arm).to(device)
    optim = fit.optimizer_for(model)
    eta = [g['lr'] for g in optim.param_groups]
    weights = torch.tensor([n / (2 * (n - npos)), n / (2 * npos)], device=device)
    history = []
    for epoch in range(epochs):
        rate = min(1., (epoch + 1) / 3) * (.08 + .92 * (1 + math.cos(math.pi * epoch / epochs)) / 2)
        for group, lr in zip(optim.param_groups, eta):
            group['lr'] = lr * rate
        model.train()
        total = torch.zeros((), device=device)
        hits = torch.zeros((), device=device)
        batches = np.array_split(rng.permutation(use), math.ceil(n / 4))
        for ids in batches:
            x, valid, y = data.batch(ids, device, gen)
            optim.zero_grad(set_to_none=True)
            logits = model(x, valid)
            loss = F.binary_cross_entropy_with_logits(logits, y, weight=weights[y.long()])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3., foreach=False)
            optim.step()
            total += loss.detach() * len(ids)
            hits += ((logits.detach() >= 0) == y).sum()
        avg = total.item() / n
        require(math.isfinite(avg), 'Training diverged')
        history.append(dict(epoch=epoch+1, weighted_loss=avg, augmented_accuracy=hits.item() / n))
    model.cpu().eval()
    predictions = fit.predict(model, data, omit) if len(omit) else np.empty(0)
    trained = fit.predict(model, data, use)
    record = dict(arm=arm, seed=seed, fold=fold, device=device, seconds=time.monotonic() - start,
                  parameters=sum(p.numel() for p in model.parameters()), history=history,
                  training_ids=use.tolist(), excluded_ids=omit.tolist(),
                  train_logits=trained.tolist(), excluded_logits=predictions.tolist())
    return model, record


def signature(root):
    from cortex.study import weight_eval, weight_motion, paired_report, paired_stats
    modules = (base, seal, networks, fit, freeze, seal.numeric, seal.stats,
               weight_eval, weight_motion, paired_report, paired_stats, weight_eval.paired_views,
               weight_motion.motion_score, weight_motion.motion_report, weight_motion.attribution,
               weight_motion.motion_transfer, weight_motion.quality_holdout)
    return dict(version=VERSION, torch=str(torch.__version__), source=digest(Path(__file__)),
                protocol=digest(Path(__file__).resolve().parents[2]/'docs/whole-volume/slice-weighting.md'),
                methods={m.__name__: digest(Path(m.__file__)) for m in modules},
                data=digest(root/'tensors/index.json'), pilot=digest(root/'run/lock.json'),
                nested=digest(root/'p2/lock.json'))


def check_record(row, pair, seed, arm, folds, file, device):
    base.valid(row, pair, seed, arm, folds, file, device)
    history = row['history']
    require([e['epoch'] for e in history] == list(range(1, networks.EPOCHS + 1)) and
            all(math.isfinite(e['weighted_loss']) and e['weighted_loss'] >= 0 and
                0 <= e['augmented_accuracy'] <= 1 for e in history) and
            len(row['train_logits']) == len(row['training_ids']) and
            np.isfinite(row['train_logits']).all(), 'Invalid training history')


def train(root, device):
    out = root / 'slice-weighting'
    private(out)
    require(not (out/'lock.json').exists(), 'Weights already sealed')
    prior = seal.verify(root, root/'p2')
    torch.set_num_threads(4)
    stamp = out/'method.json'
    method = dict(inputs=signature(root), device=device)
    if stamp.exists():
        require(method == read(stamp), 'Input, code or device changed')
    else:
        write_json(stamp, method)
    source = training_data(root)
    require(source.folds.tolist() == prior['roles'], 'Changed fold assignments')
    for arm in ARMS:
        private(out/arm)
        for pair in SPLITS:
            data = copy(source)
            data.folds, fold = base.split(source.folds, pair)
            for seed in networks.SEEDS:
                key = base.name(pair, seed)
                file, info = out/arm/(key+'.pt'), out/arm/(key+'.json')
                if not info.exists():
                    model, row = run(data, arm, seed, fold, device)
                    tmp = file.with_suffix('.tmp')
                    torch.save(model.state_dict(), tmp)
                    tmp.replace(file)
                    row.update(model_hash=digest(file), omitted=list(pair))
                    write_json(info, row)
                    print(f'P5 {arm} · {key} · {row["seconds"]:.1f} s', flush=True)
                check_record(read(info), pair, seed, arm, source.folds, file, device)
    require(signature(root) == method['inputs'], 'Changed training method')


def load(file, arm, expected):
    require(expected == digest(file), 'Changed weighting checkpoint')
    model = VolumePool(arm)
    model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True), strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), 'Nonfinite weights')
    return model.eval()


def collect(out, data, arm, device):
    """Replay on CPU in the original batches before computing nested calibration."""
    outer = np.full((len(data.y), len(networks.SEEDS)), np.nan)
    pairs = {pair: np.full_like(outer, np.nan) for pair in base.PAIRS}
    files = {}
    for pair in SPLITS:
        for j, seed in enumerate(networks.SEEDS):
            key = base.name(pair, seed)
            file, info = out/arm/(key+'.pt'), out/arm/(key+'.json')
            row = read(info)
            check_record(row, pair, seed, arm, data.folds, file, device)
            model = load(file, arm, row['model_hash'])
            require(sum(p.numel() for p in model.parameters()) == row['parameters'],
                    'Parameter count changed')
            for part in ('train', 'excluded'):
                ids = np.asarray(row['training_ids' if part == 'train' else 'excluded_ids'], dtype=int)
                if len(ids):
                    value = fit.predict(model, data, ids)
                    require(np.array_equal(value, row[part+'_logits']), 'CPU replay disagreement')
            files[key] = dict(weights=row['model_hash'], record=digest(info))
            if pair:
                dest = pairs[pair] if len(pair) == 2 else outer
                dest[row['excluded_ids'], j] = row['excluded_logits']
    require(np.isfinite(outer).all(), 'Missing outer prediction')
    y = data.y.numpy().astype(int)
    nested = seal.nested(y, data.folds, outer.mean(1), {k: v.mean(1) for k, v in pairs.items()})
    nested['refit'] = seal.calibrate(y, outer.mean(1))[0]
    nested['oof_logits'] = outer.tolist()
    return nested, files


def verify(root):
    out = root/'slice-weighting'
    prior = seal.verify(root, root/'p2')
    lock = read(out/'lock.json')
    require(digest(out/'lock.json') == (out/'lock.sha256').read_text().strip() and
            lock['method'] == read(out/'method.json') and
            lock['method']['inputs'] == signature(root) and
            lock['roles'] == prior['roles'] and
            set(lock['models']) == set(lock['fits']) == set(ARMS), 'Changed P5 lock')
    for arm in ARMS:
        expected = {base.name(pair, seed) for pair in SPLITS for seed in networks.SEEDS}
        require(set(lock['fits'][arm]) == expected, 'Missing or additional checkpoints')
        for key, proof in lock['fits'][arm].items():
            require(digest(out/arm/(key+'.pt')) == proof['weights'] and
                    digest(out/arm/(key+'.json')) == proof['record'], 'Changed training record')
    return lock


def check_receipt(root):
    require(digest(root/'slice-weighting/lock.json') ==
            (root/'slice-weighting-selection.sha256').read_text().strip(),
            'P5 selection differs from archived digest')
    return verify(root)


def lock_models(root):
    torch.set_num_threads(4)
    out = root/'slice-weighting'
    require(not (out/'lock.json').exists(), 'Already sealed')
    prior = seal.verify(root, root/'p2')
    data = training_data(root)
    method = read(out/'method.json')
    require(method['inputs'] == signature(root) and data.folds.tolist() == prior['roles'],
            'Split or training method changed')
    models, files = {}, {}
    for arm in ARMS:
        models[arm], files[arm] = collect(out, data, arm, method['device'])
    require(method['inputs'] == signature(root) and sum(map(len, files.values())) == 66,
            'Cannot lock this training run')
    write_json(out/'lock.json', dict(method=method, models=models, fits=files, roles=prior['roles']))
    (out/'lock.sha256').write_text(digest(out/'lock.json')+'\n')
    verify(root)
    print('Frozen 66 P5 fits. SHA-256', digest(out/'lock.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'seal'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--device', choices=('mps', 'cpu'), default='cpu')
    args = parser.parse_args()
    if args.action == 'train':
        train(args.root, args.device)
    else:
        lock_models(args.root)
