"""Optional path extraction from the original PrimeKG CSV and local MiniLM."""
import argparse
import csv
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

TERMS = ['Memory impairment', 'Cognitive impairment', 'Impairment of activities of daily living', 'Short attention span', 'Dysphasia', 'Apathy', 'Agitation', 'Irritability', 'Anxiety', 'Disinhibition', 'Sleep disturbance', 'Depressivity']
REG = ['Abnormal hippocampus morphology', 'Temporal cortical atrophy', 'Frontal cortical atrophy', 'Parietal cortical atrophy', 'Ventriculomegaly', 'Cerebral cortical atrophy', 'Abnormal cerebral white matter morphology']

def paths(kg):
    block = re.compile('alzheimer|dementia|cognitive impairment|cognitive decline|neurocognitive disorder|\\bmci\\b', re.I)
    nodes = defaultdict(set)
    names = {}
    with kg.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.reader((line for line in f if line.startswith('disease_phenotype_positive,'))):
            _, _, d, _, kind, dn, _, p, _, pt, pn, src = row
            if kind != 'disease' or pt != 'effect/phenotype' or src != 'HPO' or block.search(dn) or (d == '28780'):
                continue
            names[d] = dn
            nodes[d].add(pn)
    rows = []
    for d in sorted(nodes):
        ph = nodes[d]
        for i, u in enumerate(TERMS):
            if u not in ph:
                continue
            for j, v in enumerate(REG):
                if v in ph:
                    rows.append((i, j, u, d, names[d], v, len(ph)))
    return pd.DataFrame(rows, columns=['i', 'j', 'sign', 'bridge_id', 'bridge', 'roi_proxy', 'degree'])

def rebuild(kg, H, output):
    t0 = time.monotonic()
    table = paths(kg)
    t1 = time.monotonic()
    print('public_paths', len(table), table.bridge_id.nunique(), table.groupby('roi_proxy').size().to_dict())
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    net = AutoModel.from_pretrained(H, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval()
    tok = AutoTokenizer.from_pretrained(H, local_files_only=True)
    sentences = ['Adult onset progressive loss of memory and daily function in older people with structural brain changes.']
    sentences += [f'{r.sign} and {r.roi_proxy} are reported phenotypes of {r.bridge}.' for r in table.itertuples()]
    chunks = []
    tokens = 0
    with torch.inference_mode():
        for i in range(0, len(sentences), 64):
            z = tok(sentences[i:i + 64], return_tensors='pt', padding=True, truncation=True, max_length=128)
            mask = z['attention_mask'].unsqueeze(-1)
            tokens += int(mask.sum())
            em = (net(**z).last_hidden_state * mask).sum(1) / mask.sum(1)
            chunks.append(torch.nn.functional.normalize(em, dim=1).numpy())
    emb = np.concatenate(chunks)
    table['cosine'] = emb[1:] @ emb[0]
    table.to_csv(output, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kg", type=Path)
    parser.add_argument("minilm", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    rebuild(args.kg, args.minilm, args.output)
