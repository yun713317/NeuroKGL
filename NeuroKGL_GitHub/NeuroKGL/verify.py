"""Check the public tables offline using Python's standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import csv
import json
import math

ROOT = Path(__file__).resolve().parent
LABELS = ('CN', 'MCI', 'AD')


def rows(filename):
    with (ROOT/filename).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(observed, expected, tag):
    require(math.isclose(observed, float(expected), abs_tol=1e-8),
            f'{tag} mismatch: {observed} vs {expected}')


def key(row):
    return tuple(row[k] for k in ('version', 'method', 'setting', 'seed'))


def check_tables():
    matrices = defaultdict(dict)
    for row in rows('results/confusion.csv'):
        mat = matrices[key(row)]
        cell = row['truth'], row['predicted']
        require(cell not in mat, 'Duplicate confusion cell')
        mat[cell] = int(row['count'])
    seeds = rows('results/seeds.csv')
    require(len(seeds) == len(matrices) == len(set(map(key, seeds))) == 578, 'Seed count')
    grouped = defaultdict(list)
    for row in seeds:
        k = key(row)
        mat = matrices[k]
        require(len(mat) == 9 and min(mat.values()) >= 0, str(k))
        f1 = []
        for c, expected in zip(LABELS, (134, 304, 97)):
            truth = sum(mat[c, x] for x in LABELS)
            predicted = sum(mat[x, c] for x in LABELS)
            require(truth == expected, f'{k} {c} class size')
            compare(mat[c, c]/truth, row[c+'_recall'], (k, c))
            f1.append(2*mat[c, c]/(truth+predicted))
        compare(mean(f1), row['macro_f1'], k)
        compare(sum(mat[c, c] for c in LABELS)/535, row['accuracy'], k)
        grouped[k[:3]].append(row)
    for row in rows('results/comparison.csv'):
        if not row['seed_count']:
            continue
        items = grouped[key({**row, 'seed': ''})[:3]]
        require(len(items) == int(float(row['seed_count'])), row['method'])
        for metric in ('accuracy', 'macro_f1', 'auc', 'AD_recall', 'MCI_recall', 'CN_recall'):
            values = [float(x[metric]) for x in items]
            compare(mean(values), row[metric+'_mean'], metric)
            if len(values) > 1:
                compare(stdev(values), row[metric+'_std'], metric)
    print('578 pooled confusion matrices checked against archived seed metrics.')
    for version, name, label in [('V11','PrimeKGL','PrimeKGL'), ('V11','DemRKGL','DemRKGL'),
                                  ('V10','Clinic','Clinical'), ('V10','AB','NeuroKGL'),
                                  ('V16','RAG','NeuroKGL-RAG')]:
        items = grouped[version, name, 'Full53']
        scores = [100*mean(float(x[m]) for x in items) for m in
                  ('accuracy', 'macro_f1', 'auc', 'AD_recall')]
        print(f'{label:15} accuracy {scores[0]:.2f}   macro F1 {scores[1]:.2f}'
              f'   AUC {scores[2]:.2f}   AD recall {scores[3]:.2f}')


def check_statistics():
    data = rows('results/paired_tests.csv')
    for family, expected in [('V14', 66), ('V15', 8), ('V16', 12)]:
        tests = sorted((r for r in data if r['family'] == family and r['holm']),
                       key=lambda r: float(r['p']))
        require(len(tests) == expected, family)
        adj = 0
        for j, row in enumerate(tests):
            adj = max(adj, min(1, (expected-j)*float(row['p'])))
            compare(adj, row['holm'], row['contrast'])
    print('86 Holm-adjusted p-values checked across three comparison families.')


def check_graph():
    paths = rows('knowledge/paths.csv')
    pairs = {(r['i'], r['j']) for r in paths}
    require((len(paths), len({r['bridge_id'] for r in paths}), len(pairs)) ==
            (509, 186, 61), 'Graph totals')
    records = json.loads((ROOT/'knowledge/evidence.json').read_text(encoding='utf-8'))
    require({(str(r['i']), str(r['j'])) for r in records} == pairs, 'Evidence endpoints')
    require(sum(len(r['sources']) for r in records) == 38, 'Citation count')
    require(sum('output' in r for r in records) == 27, 'Generation count')
    require(sum(r.get('tokens_in', 0)+r.get('tokens_out', 0) for r in records) == 6616,
            'Token count')
    print('509 paths, 186 bridges, 61 endpoint pairs and 27 evidence grades checked.')


if __name__ == '__main__':
    check_tables()
    check_statistics()
    check_graph()
