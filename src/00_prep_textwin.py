"""Whole-window text embeddings: for each row t, embed the words in rows [t-3C+4, t+3] (same 3C rows covered by the C chunk features) as ONE string.
Stronger text baseline (contextual encoding of the entire current window). Saved to data/textwin_feats.pkl
as {story: {C: float32[nrows(from row0=-5), 768]}}; rows whose window starts before row -5 are clipped.
"""
import os, pickle, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('HF_HOME', f'{ROOT}/.hf')
from sentence_transformers import SentenceTransformer  # noqa: E402

Cs = [2, 4, 8]
txt = pickle.load(open(f'{ROOT}/data/text_feats.pkl', 'rb'))
model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2', device=sys.argv[1] if len(sys.argv) > 1 else 'cpu')
model.max_seq_length = 384
out = {}
for s, d in sorted(txt.items()):
    rows = d['words']; N = len(rows)
    out[s] = {}
    for C in Cs:
        texts = []
        for k in range(N):  # k = row index + 5 ; window end = row t+3 -> we store at index of t
            lo, hi = max(0, k - 3 * C + 4), min(N, k + 4)  # rows [t-3C+4, t+3]: same 3C rows as the chunk features
            texts.append(' '.join(sum(rows[lo:hi], [])))
        out[s][C] = model.encode(texts, batch_size=64, normalize_embeddings=True).astype(np.float32)
    print(s, flush=True)
pickle.dump(out, open(f'{ROOT}/data/textwin_feats.pkl', 'wb'))
