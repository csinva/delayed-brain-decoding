"""QA features in the style of QA-Emb (Benara et al. 2024, "Crafting interpretable embeddings by asking LLMs questions"):
for every 6 s chunk of every story (the same chunks as data/text_feats.pkl 'texts', rows [r-2, r]), an instruction LLM answers
yes/no questions; the feature is P(yes) from the logits of the two answer tokens. Used both as decoding targets
(averaged over long past windows, src/03_long_decode.py) and as part of the text baseline.

  HF_HOME=$PWD/.hf .venv/bin/python -I src/00_prep_qa.py --shard 0 --nshard 8 --device cuda:0   # x8, then
  .venv/bin/python -I src/00_prep_qa.py --merge                                               # -> data/qa_feats.pkl
"""
import argparse, os, pickle, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/data/qa'
MODEL = 'Qwen/Qwen2.5-3B-Instruct'
QUESTIONS = [
    'Does the text mention a specific place or location?',
    'Does the text mention a family member?',
    'Does the text mention a friend or romantic partner?',
    'Does the text describe a conversation or include quoted speech?',
    'Does the text describe a physical action or movement?',
    'Does the text describe travel or a journey?',
    'Does the text mention food or eating?',
    'Does the text mention a number or quantity?',
    'Does the text mention time, a date, or a time of day?',
    'Does the text describe an emotion or feeling?',
    'Does the text express fear, anxiety, or danger?',
    'Does the text express happiness or humor?',
    'Does the text express sadness or loss?',
    'Does the text express anger or conflict?',
    'Does the text mention the body or a body part?',
    'Does the text mention health, illness, or a hospital?',
    'Does the text mention death or dying?',
    'Does the text mention money, work, or a job?',
    'Does the text mention school or education?',
    'Does the text mention a building, room, or house?',
    'Does the text describe nature, weather, or the outdoors?',
    'Does the text mention an animal?',
    'Does the text mention a vehicle, car, or plane?',
    'Does the text mention technology, phones, or computers?',
    'Does the text mention music, art, or performance?',
    'Does the text mention religion or spirituality?',
    'Does the text mention law, police, or crime?',
    'Does the text mention politics, government, or war?',
    'Does the text describe something visual, such as colors or appearance?',
    'Does the text describe a sound or something heard?',
    'Does the text describe thinking, remembering, or deciding?',
    'Does the text describe a plan or something in the future?',
    'Does the text refer to something in the distant past?',
    'Does the text include a question?',
    'Does the text include a negation?',
    'Is the speaker talking about themselves (first person)?',
    'Does the text mention a group of people or a crowd?',
    'Does the text describe a surprise or an unexpected event?',
    'Does the text describe a problem or a difficulty?',
    'Does the text describe a romantic or intimate relationship?',
]


def prompts(tok, texts):
    out = []
    for t in texts:
        for q in QUESTIONS:
            msg = [{'role': 'system', 'content': 'You answer questions about a short excerpt of a spoken story with a single word: Yes or No.'},
                   {'role': 'user', 'content': f'Excerpt: "{t}"\nQuestion: {q}'}]
            out.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    return out


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(OUT, exist_ok=True)
    txt = pickle.load(open(f'{ROOT}/data/text_feats.pkl', 'rb'))
    stories = sorted(txt)[args.shard::args.nshard]
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(args.device).eval()
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ['Yes', 'yes', ' Yes']]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ['No', 'no', ' No']]
    t0, ntok = time.time(), 0
    for s in stories:
        f = f'{OUT}/{s}.npy'
        if os.path.exists(f):
            continue
        texts = txt[s]['texts']
        P = prompts(tok, [t if t.strip() else '...' for t in texts])
        probs = []
        with torch.inference_mode():
            for i in range(0, len(P), args.bs):
                enc = tok(P[i:i + args.bs], return_tensors='pt', padding=True).to(args.device)
                ntok += int(enc.attention_mask.sum())
                lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
                lp = torch.logsumexp(lg[:, yes], 1) - torch.logsumexp(lg[:, no], 1)
                probs.append(torch.sigmoid(lp).cpu().numpy())
        A = np.concatenate(probs).reshape(len(texts), len(QUESTIONS)).astype(np.float32)
        A[[not t.strip() for t in texts]] = 0  # silent chunks: no content
        np.save(f + '.tmp.npy', A); os.replace(f + '.tmp.npy', f)
        el = time.time() - t0
        print(f'{s}: {len(texts)} chunks, {ntok / el:.0f} tok/s, {2 * 3.1e9 * ntok / el / 1e12:.0f} TFLOP/s', flush=True)
    print('done', round(time.time() - t0), 'tokens', ntok)


def merge():
    txt = pickle.load(open(f'{ROOT}/data/text_feats.pkl', 'rb'))
    qa = {s: np.load(f'{OUT}/{s}.npy') for s in txt}
    for s in txt:
        assert qa[s].shape[0] == txt[s]['E'].shape[0]
    pickle.dump({'questions': QUESTIONS, 'A': qa}, open(f'{ROOT}/data/qa_feats.pkl', 'wb'))
    A = np.concatenate(list(qa.values()))
    for q, m in sorted(zip(QUESTIONS, A.mean(0)), key=lambda x: -x[1]):
        print(f'{m:.3f}  {q}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--bs', type=int, default=320)
    ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    merge() if a.merge else run(a)
