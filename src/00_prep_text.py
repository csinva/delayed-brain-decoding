"""Build per-story word->TR alignment and 3-TR chunk embeddings.

Alignment follows HuthLab/deep-fMRI-dataset: response row i of a story's
preprocessed .hf5 corresponds to audio time [2i+10, 2i+12) s
(simulated TRs start 10 s before sound; features trimmed [10:-5]; resp len = respdict-20).

We index text rows from -PRE (audio t >= 0) so text before the first response row is usable.
E[r] = embedding of words whose onset lies in rows [r-2, r] (a 6 s chunk).
Output: data/text_feats.npz-like pickle: {story: dict(row0=-PRE, words=list[list[str]], E=float32[nrows,768])}
"""
import json, os, pickle, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'third_party/huth_repo/encoding'))
from ridge_utils.textgrid import TextGrid  # noqa: E402

BAD = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp", "{br}", "{lg}", "{ls}", "{ns}", "{sp}", "sil", ""}
PRE = 5  # rows before row 0 that still have audio (audio 0..10 s)
CHUNK = 3


def story_words(story):
    tg = TextGrid(open(f'{ROOT}/data/TextGrids/{story}.TextGrid').read())
    tr = tg.tiers[1].make_simple_transcript()
    out = []
    for s, e, w in tr:
        w = w.lower().strip()
        if w.strip('{}').strip() in BAD:
            continue
        out.append((float(s), w))
    return out


def main():
    os.environ.setdefault('HF_HOME', f'{ROOT}/.hf')
    from sentence_transformers import SentenceTransformer
    rd = json.load(open(f'{ROOT}/data/respdict.json'))
    model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2', device=sys.argv[1] if len(sys.argv) > 1 else 'cpu')
    res = {}
    for story, n in sorted(rd.items()):
        nresp = n - 20
        words = story_words(story)
        rows = [[] for _ in range(nresp + PRE)]
        for s, w in words:
            r = int(np.floor((s - 10) / 2))  # row index
            if -PRE <= r < nresp:
                rows[r + PRE].append(w)
        texts = []
        for k in range(len(rows)):
            ws = sum(rows[max(0, k - CHUNK + 1):k + 1], [])
            texts.append(' '.join(ws))
        E = model.encode(texts, batch_size=128, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        res[story] = dict(row0=-PRE, nresp=nresp, words=rows, texts=texts, E=E)
        nw = sum(len(r) for r in rows)
        print(story, nresp, 'words', nw, 'empty chunks', sum(t == '' for t in texts), flush=True)
    pickle.dump(res, open(f'{ROOT}/data/text_feats.pkl', 'wb'))


if __name__ == '__main__':
    main()
