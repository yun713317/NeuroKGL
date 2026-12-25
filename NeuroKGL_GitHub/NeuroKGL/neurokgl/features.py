"""Fold-specific encodings and interaction channels from the main experiment."""
import numpy as np
from scipy.special import softmax


def clinical(X, tr):

    def score(k, up=False):
        x = X[k].to_numpy(float)
        ref = np.sort(x[tr][np.isfinite(x[tr])])
        if not len(ref):
            return np.zeros(len(X))
        q = (np.searchsorted(ref, x, 'right') + np.searchsorted(ref, x, 'left')) / (2 * len(ref))
        return np.where(np.isfinite(x), (q if up else 1 - q) - 0.5, 0) * 2
    npi = ['npiq_' + k for k in 'APA AGIT IRR ANX DISN NITE DEPD'.split()]
    behavior = X[npi].fillna(0).to_numpy() / 3
    mem = (score('lm_imm') + score('lm_del')) / 2
    att = (score('digitF') + score('digitB')) / 2
    lan = (score('boston') + score('animal') + score('vege')) / 3
    zero = np.zeros(len(X))
    cog = faq = zero
    base = [score(k) for k in ['lm_imm', 'lm_del', 'animal', 'vege', 'boston', 'digitF', 'digitB', 'education']]
    base.extend((score(k, True) for k in ['trailA', 'trailB', 'age', 'apoe', 'gds']))
    base += [behavior.mean(1), X[['digitB', 'trailA', 'vege']].isna().mean(axis=1).to_numpy()]
    if 'cdr' in X:
        cog = score('mmse')
        faq = X.filter(regex='^faq_').mean(axis=1).fillna(0).to_numpy() / 5
        base.extend([cog, score('cdr', True), score('cdrSum', True), score('moca'), faq, X.cdr.isna().to_numpy(), X.moca.isna().to_numpy()])
    c = np.column_stack(base)
    c = np.clip((c - c[tr].mean(0)) / np.maximum(c[tr].std(0), 0.15), -3, 3)
    E = np.maximum(0, np.c_[mem, cog, faq, att, lan, behavior])
    return (c, E)


def image(raw, g, tr):
    z = np.zeros_like(raw)
    for j in [0, 1]:
        if not np.any(g == j):
            continue
        ref = raw[tr[g[tr] == j]]
        if not len(ref):
            raise ValueError("No training reference for this MRI intensity group")
        z[g == j] = (ref.mean(0) - raw[g == j]) / np.maximum(ref.std(0), 0.0001)
    return np.clip(z, -3, 3)


def interaction(e, h, w, B):
    r = e @ w
    weight = (1 + 7 * r) / (1 + r.sum(1, keepdims=True))
    amt = np.tanh(r * 7)
    feat = [weight * h]
    if B:
        d = np.tanh(h / 2)
        feat.extend([amt * d, np.abs(amt - d)])
    return np.column_stack(feat)


def odds(p):
    return np.diff(np.log(np.clip(p, 1e-08, 1)), axis=-1)


def prob(r):
    return softmax(np.stack([-r[..., 0], np.zeros_like(r[..., 0]), r[..., 1]], axis=-1), axis=-1)
