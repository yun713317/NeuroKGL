"""Region selection from cached path similarities and constrained evidence grades."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'knowledge'


def normalize(x):
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-12)


def build(paths=CACHE/'paths.csv', evidence=CACHE/'evidence.json'):
    table = pd.read_csv(paths)
    coords = (table.i.to_numpy(), table.j.to_numpy())
    degree = 1 / np.sqrt(table.degree.to_numpy())
    sim = table.cosine.to_numpy()
    semantic = np.exp((sim - sim.mean()) / sim.std())
    scores = np.zeros((12, 7))
    structural = np.zeros_like(scores)
    np.maximum.at(scores, coords, degree * semantic)
    np.maximum.at(structural, coords, degree)
    weights = normalize(scores)
    uniform = np.broadcast_to(weights.sum(axis=1, keepdims=True)/7, weights.shape)
    factors = np.ones_like(scores)
    for item in json.loads(Path(evidence).read_text(encoding='utf-8')):
        if not item['sources']:
            continue
        a, b = item['output']
        f = np.sqrt({'A': 2, 'B': 1, 'C': .5}[a] * {'H': 2, 'M': 1, 'L': .5}[b])
        if not any(s['verdict'] == '支持' for s in item['sources']):
            f = min(f, 1)
        factors[item['i'], item['j']] = f
    return {'AB': weights, 'B': uniform, 'A': weights, '00': uniform,
            'Graph': normalize(structural), 'RAG': normalize(structural*factors),
            'Hybrid': normalize(weights*factors), 'Clinic': None}
