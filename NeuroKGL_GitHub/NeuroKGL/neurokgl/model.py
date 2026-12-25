"""Cross-validated adjacent classifiers with shared clinical probabilities."""
import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from . import anchor
from .features import clinical, image, interaction, odds, prob
from .graph import ROOT, build

FIELDS = json.loads((ROOT/'config/features.json').read_text(encoding='utf8'))['clinical']
ROI = [f'roi{i}' for i in range(7)]


def adjacent(features, y, tr, te):
    scores = []
    counts = np.bincount(y[tr], minlength=3)
    for left in (0, 1):
        use = tr[np.isin(y[tr], [left, left+1])]
        weight = np.sqrt(len(use)/(2*counts[y[use]]))
        model = anchor.lr(.1).fit(features[use], y[use], sample_weight=weight)
        scores.append(model.decision_function(features[te]))
    return np.column_stack(scores)


def clinical_odds(X, y, tr, te, fold, seed, checkpoint):
    from tabicl import TabICLClassifier
    u = anchor.foundation(X, y, tr, te, fold, seed)[1]
    p = anchor.head(u, y, tr, te)[0]
    tab = TabICLClassifier(device='cpu', n_estimators=8, random_state=seed, n_jobs=6,
                          model_path=checkpoint, allow_auto_download=False)
    x = X.to_numpy()
    q = tab.fit(x[tr], y[tr]).predict_proba(x[te])
    return odds(p) + odds(q / np.sqrt(np.bincount(y[tr], minlength=3)))


def evaluate(frame, seed=11, checkpoint=None):
    """Return aggregate scores. Without a checkpoint, run only the adjacent heads."""
    import pandas as pd
    mapping = {'female': 0, 'male': 1, 'whi': 0, 'blk': 1, 'ind': 3, 'ans': 4}
    X = frame[FIELDS].apply(lambda s: pd.to_numeric(
        s.map(lambda v: mapping.get(v, v)), errors='coerce')).astype(float)
    X = X.mask((X < 0) | ~np.isfinite(X))
    for col, values in [('label', range(3)), ('fold', range(1, 6)), ('group', range(2))]:
        if not frame[col].isin(values).all():
            raise ValueError(f'Invalid values in {col}')
    y, folds, g = [frame[col].to_numpy(int) for col in ['label', 'fold', 'group']]
    raw = frame[ROI].to_numpy(float)
    if not np.isfinite(raw).all() or not np.all((raw >= 0) & (raw <= 1)):
        raise ValueError("ROI means must be finite and between zero and one")
    weights = build()
    output = {key: np.empty((len(X), 3)) for key in weights}
    with threadpool_limits(limits=1):
        for k in range(1, 6):
            tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            if not len(te) or np.bincount(y[tr], minlength=3).min() < 3:
                raise ValueError("Expected five folds with adequate training coverage")
            c, e = clinical(X, tr)
            h = image(raw, g, tr)
            shared = None if checkpoint is None else clinical_odds(X, y, tr, te, k, seed, checkpoint)
            for key, w in weights.items():
                u = c if w is None else np.c_[c, interaction(e, h, w, key not in ('00', 'A'))]
                z = adjacent(u, y, tr, te)
                output[key][te] = prob(z if shared is None else (shared + z)/3)
    return {name: {
        'accuracy': float(accuracy_score(y, p.argmax(1))),
        'macro_f1': float(f1_score(y, p.argmax(1), average='macro')),
        'auc': float(roc_auc_score(y, p, multi_class='ovr', average='macro'))
    } for name, p in output.items()}
