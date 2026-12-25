"""Cross-fitted clinical stack from the original study, without filesystem caches."""
from itertools import combinations
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUPS = ["memory", "bp", "npiq_AGIT", "npiq_DISN", "npiq_IRR"]


def lr(c):
    return LogisticRegression(C=c, max_iter=1500)


def tree(seed):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        ExtraTreesClassifier(n_estimators=400, min_samples_leaf=4,
                             max_features=.65, random_state=seed, n_jobs=2),
    )


def check(value, msg):
    if not value:
        raise ValueError(msg)


def evidence(X, train, test):

    def memory(f):
        r = X[f].iloc[train].dropna().sort_values().to_numpy(float)
        vals = X[f].iloc[test].to_numpy(float)
        check(len(r) > 1, '训练折无记忆量表')
        val = 1 - (np.searchsorted(r, vals, 'left') + np.searchsorted(r, vals, 'right')) / (2 * len(r))
        return np.where(np.isfinite(vals), val, 0)
    z = [0.5 * (memory('lm_imm') + memory('lm_del'))]
    for col in ['his_HYPERTEN', *GROUPS[2:]]:
        cap = 1 if col == 'his_HYPERTEN' else 3
        x = X[col].iloc[test].fillna(0).to_numpy(float)
        check(np.isin(x, np.arange(cap + 1)).all(), '病史或症状编码不符')
        z.append(x / cap)
    blocks = [['cdr', 'cdrSum', 'mmse', 'moca'], [c for c in X if c.startswith('faq_')], ['trailA', 'trailB', 'lm_imm', 'lm_del', 'animal', 'vege', 'boston', 'digitF', 'digitB'], [c for c in X if c.startswith('npiq_')]]
    missing = [X[b].iloc[test].isna().mean(axis=1).to_numpy(float) for b in blocks if b and set(b) <= set(X)]
    return (np.column_stack(z), np.mean(missing, axis=0))


def foundation(X, y, tr, te, fold, seed):
    a = np.empty((len(X), 6))
    z = np.empty((len(X), len(GROUPS)))
    gap = np.empty(len(X))

    def fill(train, test):
        a[test, :3] = tree(seed).fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])
        linear = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), lr(0.035))
        a[test, 3:] = linear.fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])
        z[test], gap[test] = evidence(X, train, test)
    assigned = np.zeros(len(y), int)
    for u, j in StratifiedKFold(3, shuffle=True, random_state=360 + fold).split(tr, y[tr]):
        fill(tr[u], tr[j])
        assigned[tr[j]] += 1
    fill(tr, te)
    assigned[te] += 1
    check((assigned == 1).all() and np.isfinite(a).all(), '内折对齐失败')
    logits = np.log(np.clip(a.reshape(-1, 2, 3), 1e-06, 1 - 1e-06))
    base = (logits - logits.mean(2, keepdims=True)).reshape(-1, 6)
    p = (a[:, :3] + a[:, 3:]) * 0.5
    q = np.argsort(-p, axis=1, kind='stable')
    pair = 2 - q[:, 2]
    top = np.take_along_axis(p, q, axis=1)
    uncertainty = 1 - (top[:, 0] - top[:, 1])
    strength = uncertainty * (1 + gap) * 0.5
    pairwise = np.column_stack([z[:, i] * z[:, j] for i, j in combinations(range(z.shape[1]), 2)])
    anchors = np.c_[base, gap, uncertainty, np.eye(3)[pair] * strength[:, None], z * strength[:, None], pairwise * strength[:, None]]
    return (base, anchors, z, gap, pair, uncertainty, a[:, :3])


def head(x, y, tr, te):
    w = np.sqrt(len(tr) / (3 * np.bincount(y[tr], minlength=3)))
    t = time.perf_counter()
    m = lr(0.5).fit(x[tr], y[tr], sample_weight=w[y[tr]])
    fit_time = time.perf_counter() - t
    t = time.perf_counter()
    p = m.predict_proba(x[te])
    return (p, fit_time, time.perf_counter() - t, int(m.coef_.size + m.intercept_.size))
