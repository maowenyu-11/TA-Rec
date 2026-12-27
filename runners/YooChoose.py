"""Corrected TA-Rec/TDM supplementary measurements on pinned DreamRec splits."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
import argparse
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
from editing import probabilities, check_probabilities, VARIANTS
EDIT_VARIANT = None
EDIT_COUNTS = {"rows": 0, "edited_rows": 0, "removed_items": 0, "eligible_rows": 0, "eligible_items": 0, "empty_rows": 0, "observed_items": 0}
AUX_CE = 0.0
CE_TEMPERATURE = .1
NEGATIVE_ENTROPY = 0.0


def write(path, value):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def load_model(method, stage, settings, device):
    if method not in ('tarec', 'tdm'):
        raise ValueError(f'Unknown method: {method}')
    from source.model import Tenc
    from source.diffusion import diffusion
    return Tenc, diffusion


def pretraining_loss(model, diff, x, h, t, consistency, targets=None):
    noisy = diff.q_sample(x, t)
    prediction = model(noisy, h, t)
    loss = F.mse_loss(prediction, x)
    valid = t > 0
    if consistency and bool(valid.any()):
        # At t=0 there is no trained t=-1; omit this regularization term there.
        coef1 = diff.posterior_mean_coef1.to(t.device)[t[valid], None]
        coef2 = diff.posterior_mean_coef2.to(t.device)[t[valid], None]
        previous = coef1 * prediction[valid] + coef2 * noisy[valid]
        adjacent = model(previous, h[valid], t[valid] - 1)
        loss = loss + consistency * F.mse_loss(adjacent, prediction[valid])
    if AUX_CE or NEGATIVE_ENTROPY:
        classes = F.normalize(model.item_embeddings.weight[:model.item_num], dim=-1)
        logits = F.normalize(prediction, dim=-1) @ classes.T / CE_TEMPERATURE
        loss = loss + AUX_CE * F.cross_entropy(logits, targets)
        if NEGATIVE_ENTROPY:
            logp = F.log_softmax(logits, dim=-1)
            loss = loss + NEGATIVE_ENTROPY * (logp.exp() * logp).sum(-1).mean()
    return loss


def preference_loss(model, teacher, diff, x, negative, h, t, targets=None):
    noise = torch.randn_like(x)
    positive_noisy = diff.q_sample(x, t, noise)
    negative_noisy = diff.q_sample(negative, t, noise)
    positive_pred, negative_pred = model(positive_noisy, h, t), model(negative_noisy, h, t)
    with torch.no_grad():
        positive_ref, negative_ref = teacher(positive_noisy, h, t), teacher(negative_noisy, h, t)
    # One error and one adaptive weight per preference pair, then batch mean.
    error = lambda a, b: (a - b).square().flatten(1).mean(1)
    weight = ((diff.timesteps - t) / diff.timesteps + (1 - F.cosine_similarity(x, negative)) / 2) / 2
    margin = (error(x, positive_pred) - error(x, positive_ref)) - (
              error(negative, negative_pred) - error(negative, negative_ref))
    loss = -F.logsigmoid(-weight * margin).mean()
    if AUX_CE or NEGATIVE_ENTROPY:
        classes = F.normalize(model.item_embeddings.weight[:model.item_num], dim=-1)
        logits = F.normalize(positive_pred, dim=-1) @ classes.T / CE_TEMPERATURE
        loss = loss + AUX_CE * F.cross_entropy(logits, targets)
        if NEGATIVE_ENTROPY:
            logp = F.log_softmax(logits, dim=-1)
            loss = loss + NEGATIVE_ENTROPY * (logp.exp() * logp).sum(-1).mean()
    return loss


def negatives(sequences, labels, item_num):
    result = torch.randint(item_num, labels.shape, device=labels.device)
    for _ in range(128):
        invalid = (result == labels) | sequences.eq(result[:, None]).any(1)
        if not bool(invalid.any()):
            return result
        result[invalid] = torch.randint(item_num, (int(invalid.sum()),), device=labels.device)
    raise ValueError('Unable to sample an unobserved negative')


def edited_context(model, states, lengths, p, sequence_rate=.1, item_rate=.1):
    """TDM continuity/stability editing, restricted to observed positions."""
    batch, width = states.shape
    positions = torch.arange(width, device=states.device)[None, :].expand(batch, -1)
    valid = states.ne(model.item_num) & (positions < lengths[:, None])
    with torch.no_grad():
        emb = model.cacu_x(states)
        continuity, stability = probabilities(emb, valid, EDIT_VARIANT)
        if EDIT_VARIANT == "no_edit":
            sequence_rate = 0.
        edit = torch.rand(batch, device=states.device) < (sequence_rate * stability * batch).clamp(0, 1)
        prob = torch.cat((continuity * item_rate * width, torch.zeros(batch, 1, device=states.device)), 1).clamp(0, 1)
        # Preserve the last observed item; a nonempty input stays nonempty.
        removable = valid & (positions < (valid.sum(1) - 1)[:, None])
        keep = valid & ~(edit[:, None] & removable & (torch.rand_like(prob) < prob))
        ordering = (positions + (~keep) * width).argsort(dim=1, stable=True)
        compact = states.gather(1, ordering)
        count = keep.sum(1)
        compact = compact.masked_fill(positions >= count[:, None], model.item_num)
        nonempty = valid.any(1)
        assert torch.all(count[nonempty] >= 1), 'A nonempty input must stay nonempty'
        rows = torch.arange(batch, device=states.device)[nonempty]
        last_observed = positions.masked_fill(~valid, -1).max(1).values
        assert torch.equal(compact[rows, count[rows] - 1], states[rows, last_observed[rows]])
        # Empty/padding-only histories are valid data. Keep the masked context
        # and clamp its gather index to zero, matching the archived runner.
        EDIT_COUNTS["rows"] += batch
        EDIT_COUNTS['eligible_rows'] += int(removable.any(1).sum())
        EDIT_COUNTS['eligible_items'] += int(removable.sum())
        EDIT_COUNTS['empty_rows'] += int((~valid.any(1)).sum())
        EDIT_COUNTS['observed_items'] += int(valid.sum())
        EDIT_COUNTS["edited_rows"] += int((count < valid.sum(1)).sum())
        EDIT_COUNTS["removed_items"] += int((valid.sum(1) - count).sum())
        lengths = count.clamp_min(1)
    inputs = model.item_embeddings(compact)
    inputs = inputs + model.positional_embeddings(torch.arange(width, device=states.device))
    mask = compact.ne(model.item_num).to(inputs.dtype).unsqueeze(-1)
    seq = model.emb_dropout(inputs) * mask
    attention = model.mh_attn(model.ln_1(seq), seq)
    ff = model.feed_forward(model.ln_2(attention)) * mask
    ff = model.ln_3(ff)
    h = ff[torch.arange(batch, device=states.device), lengths - 1]
    keep_context = (torch.rand(batch, 1, device=states.device) >= p).to(h.dtype)
    return h * keep_context + model.none_embedding(torch.zeros(batch, dtype=torch.long, device=states.device)) * (1 - keep_context)


def evaluate(model, diff, data, device, seed, output=None, batch_size=128):
    model.eval()
    ranks, tops = [], []
    devices = [0] if device.type == 'cuda' else []
    # Every validation call uses the same initial noise for each ordered row.
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        torch.manual_seed(seed)
        for begin in range(0, len(data['target']), batch_size):
            seq = torch.as_tensor(data['seq'][begin:begin + batch_size], device=device)
            lengths = torch.as_tensor(data['len_seq'][begin:begin + batch_size], device=device)
            score = model.predict(seq, lengths, diff)[:, :model.item_num]
            assert bool(torch.isfinite(score).all())
            top = score.topk(min(50, model.item_num), dim=1).indices
            label = torch.as_tensor(data['target'][begin:begin + batch_size], device=device)
            matches = top.eq(label[:, None])
            rank = torch.where(matches.any(1), matches.long().argmax(1) + 1, 0)
            ranks.append(rank.cpu().numpy())
            tops.append(top.cpu().numpy())
    ranks = np.concatenate(ranks)
    metrics = {}
    for k in (10, 20, 50):
        hit = (ranks > 0) & (ranks <= k)
        gain = np.zeros(len(ranks))
        gain[hit] = 1 / np.log2(ranks[hit] + 1)
        metrics[f'HR@{k}'], metrics[f'NDCG@{k}'] = float(hit.mean()), float(gain.mean())
    if output:
        np.savez_compressed(output, row_id=np.arange(len(ranks)), target=data['target'],
                            top50=np.concatenate(tops), observed_top50_rank=ranks)
    assert len(ranks) == len(data['target'])
    return metrics



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True, choices=['tarec', 'tdm'])
    parser.add_argument('--dataset', required=True, choices=['yc', 'ks', 'zhihu'])
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--trial', required=True)
    parser.add_argument('--config-file', type=Path, required=True)
    parser.add_argument('--validation-only', action='store_true')
    cli = parser.parse_args()
    if cli.validation_only:
        # Enforce the zero-test-read policy at Python's file-open boundary.
        import sys
        def prohibit_test_read(event, args):
            if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
                if Path(os.fsdecode(args[0])).name == 'test.npz':
                    raise RuntimeError('Validation search is forbidden to open test.npz')
        sys.addaudithook(prohibit_test_read)
    assert '..' not in Path(cli.trial).parts
    if not cli.validation_only:
        import hashlib
        if cli.trial.startswith('diagnostic/'):
            candidate = cli.trial.split('/')
            assert len(candidate) == 2 and candidate[1].startswith('candidate-')
            lock = json.loads((ROOT / 'CANDIDATES_LOCKED.json').read_text())
            assert hashlib.sha256(cli.config_file.read_bytes()).hexdigest() == lock['config_sha256'][candidate[1]]
        else:
            assert cli.trial == f'final/{cli.method}/{cli.dataset}'
            lock = json.loads((ROOT / 'ALL_CONFIGS_LOCKED.json').read_text())
            assert hashlib.sha256(cli.config_file.read_bytes()).hexdigest() == lock['config_sha256'][f'{cli.method}/{cli.dataset}']
    torch.set_num_threads(1 if cli.smoke else 4)
    torch.set_num_interop_threads(1)
    device = torch.device('cuda:0')
    assert torch.cuda.is_available()
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    config = json.loads(cli.config_file.read_text())
    setting = config[cli.method][cli.dataset]
    global AUX_CE, CE_TEMPERATURE, EDIT_VARIANT, NEGATIVE_ENTROPY
    EDIT_VARIANT = setting.get("editing_variant", "full")
    assert EDIT_VARIANT in VARIANTS
    checks = check_probabilities(device) if cli.method == "tdm" else {}
    AUX_CE = float(setting.get('aux_ce', 0.))
    CE_TEMPERATURE = float(setting.get('ce_temperature', .1))
    assert CE_TEMPERATURE > 0
    folder = ROOT / 'trials' / cli.trial / ('smoke' if cli.smoke else 'runs') / cli.method / cli.dataset / f'seed-{cli.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'RESULT.json').exists(), 'Completed final measurements are immutable'
    receipt = json.loads((ROOT / 'data' / cli.dataset / 'READY.json').read_text())
    arrays = {}
    for split in ('train', 'val'):
        import hashlib
        filename = ROOT / 'data' / cli.dataset / f'{split}.npz'
        assert hashlib.sha256(filename.read_bytes()).hexdigest() == receipt['splits'][split]['npz_sha256']
        with np.load(ROOT / 'data' / cli.dataset / f'{split}.npz', allow_pickle=False) as archive:
            arrays[split] = {k: archive[k] for k in archive.files}
        if cli.smoke:
            arrays[split] = {k: v[:5] for k, v in arrays[split].items()}
    write(folder / 'START.json', {'method': cli.method, 'dataset': cli.dataset, 'seed': cli.seed,
        'config': setting, 'data': receipt, 'device': str(device), 'smoke': cli.smoke,
        'historical_reproduction': False, 'selection': 'validation NDCG@20; one checkpoint per stage',
        'protocol_sha256': __import__('hashlib').sha256((ROOT / 'PROTOCOL.md').read_bytes()).hexdigest(),
        'runner_sha256': __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest(),
        'config_sha256': __import__('hashlib').sha256(cli.config_file.read_bytes()).hexdigest(),
        'test_evaluations_planned': 0 if cli.validation_only else 1, 'editing_variant': EDIT_VARIANT,
        'probability_checks': checks})
    history, selections, teacher, models = [], [], None, []
    started = time.monotonic()
    for stage, maximum in enumerate(setting['epochs']):
        AUX_CE = float(setting.get('aux_ce_by_stage', [setting.get('aux_ce', 0.)] * len(setting['epochs']))[stage])
        NEGATIVE_ENTROPY = float(setting.get('negative_entropy_by_stage', [setting.get('negative_entropy', 0.)] * len(setting['epochs']))[stage])
        assert AUX_CE >= 0. and NEGATIVE_ENTROPY >= 0.
        model_cls, diffusion_cls = load_model(cli.method, stage, setting, device)
        model = model_cls(setting['hidden'], receipt['item_num'], receipt['seq_size'], setting.get('dropout', .1), 'mlp1', device).to(device)
        steps = setting.get('sampling_steps', 1 if cli.method == 'tarec' else math.ceil(setting['T'] / 100))
        diff = diffusion_cls(setting['T'], .0001, .02, setting['w'][stage], 100, eta=0., sampling_steps=steps, beta_sche=setting['beta'])
        if teacher is not None:
            model.load_state_dict(teacher.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=setting['lr'][stage], weight_decay=setting.get('weight_decay', 0.))
        best, stale = -1., 0
        for epoch in range(1 if cli.smoke else maximum):
            model.train()
            order = np.random.permutation(len(arrays['train']['target']))
            loss_sum, seen = 0., 0
            batch_size = 2 if cli.smoke else setting.get('batch_size', 256)
            for begin in range(0, len(order), batch_size):
                indices = order[begin:begin + batch_size]
                seq, lengths, labels = [torch.as_tensor(arrays['train'][k][indices], device=device)
                                         for k in ('seq', 'len_seq', 'target')]
                optimizer.zero_grad(set_to_none=True)
                x = model.cacu_x(labels)
                h = (edited_context(model, seq, lengths, setting['p'][stage], setting.get('edit_sequence_rate', .1), setting.get('edit_item_rate', .1)) if cli.method == 'tdm'
                     else model.cacu_h(seq, lengths, setting['p'][stage]))
                t = torch.randint(setting['T'], (len(indices),), device=device)
                if stage == 0:
                    loss = pretraining_loss(model, diff, x, h, t, setting.get('consistency_weight', .1) if cli.method == 'tarec' else 0., targets=labels)
                else:
                    neg = negatives(seq, labels, receipt['item_num'])
                    loss = preference_loss(model, teacher, diff, x, model.cacu_x(neg), h, t, targets=labels)
                assert bool(torch.isfinite(loss))
                loss.backward()
                if cli.smoke:
                    gradients = [p.grad for p in model.parameters() if p.grad is not None]
                    assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
                    assert any(bool(g.abs().sum() > 0) for g in gradients)

                if setting.get('gradient_clip', 0.):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), setting['gradient_clip'])
                optimizer.step()
                seen += len(indices)
                loss_sum += float(loss.detach()) * len(indices)
            assert seen == len(order)
            row = {'stage': stage, 'epoch': epoch, 'train_loss': loss_sum / seen,
                   'training_rows_covered': seen, 'elapsed_seconds': time.monotonic() - started}
            interval = 1 if stage > 0 else 5
            if (epoch + 1) % interval == 0 or epoch + 1 == (1 if cli.smoke else maximum):
                validation = evaluate(model, diff, arrays['val'], device, cli.seed + 10000, batch_size=setting.get('eval_batch_size', 128))
                row['validation'] = validation
                value = validation['NDCG@20']
                if value > best:
                    best, stale = value, 0
                    torch.save({'state_dict': model.state_dict(), 'epoch': epoch,
                                'validation': validation}, folder / f'stage-{stage}-selected.pt')
                else:
                    stale += 1
            history.append(row)
            write(folder / 'TRAIN_HISTORY.json', history)
            print(json.dumps(row), flush=True)
            if stale >= config['validation_patience_checks']:
                break
        checkpoint = torch.load(folder / f'stage-{stage}-selected.pt', weights_only=True, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval().requires_grad_(False)
        selections.append({'stage': stage, 'selected_epoch': checkpoint['epoch'], 'validation': checkpoint['validation']})
        models.append((model, diff))
        teacher = model
    if cli.method == 'tdm':
        write(folder / 'EDIT_SUMMARY.json', EDIT_COUNTS)
    write(folder / 'SELECTION_MANIFEST.json', {'selection_source': 'validation', 'selection_metric': 'NDCG@20',
        'all_metrics_from_one_checkpoint_per_variant': True,
        'test_loaded_after_selection': not cli.validation_only,
        'selections': selections,
        'planned_test_evaluations': 0 if cli.validation_only else 1})
    if cli.validation_only:
        if cli.smoke:
            model, diff = models[-1]
            first = folder / 'smoke-original.npz'
            second = folder / 'smoke-label-flip.npz'
            evaluate(model, diff, arrays['val'], device, cli.seed + 10000, first)
            flipped = dict(arrays['val'])
            flipped['target'] = (arrays['val']['target'] + 1) % receipt['item_num']
            evaluate(model, diff, flipped, device, cli.seed + 10000, second)
            with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
                assert np.array_equal(a['top50'], b['top50']), 'Inference used evaluation labels'
        write(folder / 'VALIDATION_RESULT.json', {'status': 'completed', 'method': cli.method,
            'dataset': cli.dataset, 'seed': cli.seed, 'trial': cli.trial, 'setting': setting,
            'selections': selections, 'validation_NDCG20': selections[-1]['validation']['NDCG@20'],
            'test_evaluations': 0, 'smoke': cli.smoke, 'auxiliary_training_loss': AUX_CE})
        return
    # Re-evaluate the validation-selected checkpoint after writing its manifest.
    assert __import__('hashlib').sha256((ROOT / 'data' / cli.dataset / 'test.npz').read_bytes()).hexdigest() == receipt['splits']['test']['npz_sha256']
    with np.load(ROOT / 'data' / cli.dataset / 'test.npz', allow_pickle=False) as archive:
        test = {k: archive[k] for k in archive.files}
    if cli.smoke:
        test = {k: v[:5] for k, v in test.items()}
    variants = []
    for index in (len(models)-1,):
        model, diff = models[index]
        name = 'full'
        metrics = evaluate(model, diff, test, device, cli.seed + 20000, folder / f'{name}.test.npz', batch_size=setting.get('eval_batch_size', 128))
        variants.append({'variant': name, 'metrics': metrics, **selections[index], 'test_evaluations': 1})
    write(folder / 'RESULT.json', {'status': 'completed', 'method': cli.method, 'dataset': cli.dataset,
        'seed': cli.seed, 'smoke': cli.smoke, 'rows': len(test['target']), 'variants': variants,
        'metrics': variants[-1]['metrics'], 'test_evaluations': 1,
        'elapsed_seconds': time.monotonic() - started, 'historical_reproduction': False,
        'editing_variant': EDIT_VARIANT, 'setting': setting})


if __name__ == '__main__':
    main()
