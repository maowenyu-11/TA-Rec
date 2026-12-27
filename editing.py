"""Explicit probability interventions for the corrected TDM KS ablation."""
import torch
from torch.nn import functional as F

VARIANTS = ('full', 'no_edit', 'no_local', 'no_global', 'no_both', 'archived_negative_entropy')


def probabilities(emb, valid, variant):
    assert variant in VARIANTS
    pairs = valid[:, :-1] & valid[:, 1:]
    cosine = F.cosine_similarity(emb[:, :-1], emb[:, 1:], dim=2)
    local = F.softmax(cosine.masked_fill(~pairs, -1e9), 1) * pairs
    entropy = -(local * (local + 1e-9).log()).sum(1)
    # Equation 8 and the upstream implementation use positive entropy.
    global_probability = F.softmax(-entropy if variant == 'archived_negative_entropy' else entropy, 0)
    if variant in ('no_local', 'no_both'):
        local = pairs.to(emb.dtype) / pairs.sum(1, keepdim=True).clamp_min(1)
    if variant in ('no_global', 'no_both'):
        global_probability = torch.full_like(global_probability, 1 / len(valid))
    return local, global_probability


def check_probabilities(device):
    emb = torch.tensor([[[1., 0.], [1., 0.], [-1., 0.], [1., 0.]],
                        [[1., 0.], [1., 0.], [1., 0.], [1., 0.]]], device=device)
    valid = torch.ones((2, 4), dtype=torch.bool, device=device)
    local, positive = probabilities(emb, valid, 'full')
    _, negative = probabilities(emb, valid, 'archived_negative_entropy')
    assert positive[1] > positive[0] and negative[1] < negative[0]
    assert torch.allclose(local.sum(1), torch.ones(2, device=device))
    uniform_local, uniform_global = probabilities(emb, valid, 'no_both')
    assert torch.allclose(uniform_local, torch.full_like(uniform_local, 1 / 3))
    assert torch.allclose(uniform_global, torch.full_like(uniform_global, .5))
    valid[0, 1:] = False
    local, global_probability = probabilities(emb, valid, 'full')
    assert local[0].sum() == 0 and torch.isfinite(global_probability).all()
    return {'entropy_direction': 'passed', 'uniform_interventions': 'passed',
            'padding_and_single_item': 'passed'}
