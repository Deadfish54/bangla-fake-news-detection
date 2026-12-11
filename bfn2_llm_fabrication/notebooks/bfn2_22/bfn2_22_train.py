# BFN2-22 KAGGLE VERSION (TEST RUN) - Does BanglaBERT still work when the website edges are cut off?
#                      And does training longer (up to 20 epochs) change the result?
#
# Three input versions, all trained on our CLEAN splits:
#   full : headline [SEP] content                      (same input as BFN2-20)
#   cut  : headline [SEP] content without first/last 60 characters
#   body : content without first/last 60 characters    (no headline)
# Seeds 42-46 (5 seeds). Up to 20 epochs, early stopping: stop when validation macro-F1
# has not improved for PATIENCE epochs; keep the best epoch (chosen on validation only).
# Every epoch is logged (validation AND original-test score) so we can show the curve.
# After each run: swap test on the edges the model actually reads.
#
# Resumable: if the PC turns off, run it again and finished runs are skipped.
try:
    import truststore; truststore.inject_into_ssl()
except Exception:
    pass
import os, re, glob, time, hashlib, unicodedata, random, warnings
os.environ['USE_HUB_KERNELS'] = 'NO'      # no optional online speed-up kernels (they hit the Hugging Face rate limit)
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')  # any op the Mac GPU lacks runs on CPU instead of crashing
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore')

# ---------------- settings ----------------
FAST_DEV_RUN = os.environ.get('BFN_FAST') == '1'   # 1 = tiny check run (a few minutes)
VARIANTS     = os.environ.get('BFN_VARIANTS', 'full,cut,body').split(',')
SEEDS        = [int(x) for x in os.environ.get('BFN_SEEDS', '44,45,46').split(',')]   # Mac does what is left: seeds 44 (body only, the others are done), 45, 46
MODEL_NAME   = 'csebuetnlp/banglabert'
MAX_LEN      = 256
MAX_EPOCHS   = int(os.environ.get('BFN_MAX_EPOCHS', '20'))
PATIENCE     = int(os.environ.get('BFN_PATIENCE', '3'))                # stop after 3 epochs without a better validation score
LR           = 2e-5
BATCH        = 16
WARMUP_FRAC  = 0.1
K            = 60               # edge length in characters
OUT          = os.environ.get('BFN_OUT', 'bfn2_22_kaggle_check' if FAST_DEV_RUN else 'bfn2_22_kaggle_out')
os.makedirs(OUT, exist_ok=True)

def find(name):
    hits = glob.glob(f'**/{name}', recursive=True)
    if not hits: raise FileNotFoundError(name)
    return hits[0]

def norm(s):
    s = '' if pd.isna(s) else str(s)
    s = unicodedata.normalize('NFC', s)
    s = s.replace('য়', 'য়').replace('ড়', 'ড়').replace('ঢ়', 'ঢ়')
    return re.sub(r'\s+', ' ', s).strip()

# ---------------- download the data if it is not here yet ----------------
import urllib.request
if not glob.glob('**/train_cleaned.csv', recursive=True):
    import py7zr
    os.makedirs('bfn2_data', exist_ok=True)
    for sp in ['train', 'val', 'test']:
        urllib.request.urlretrieve(f'https://github.com/Shibu4064/IndoNLP/raw/main/Datasets/{sp}_cleaned.7z', f'bfn2_data/{sp}.7z')
        with py7zr.SevenZipFile(f'bfn2_data/{sp}.7z', 'r') as z: z.extractall('bfn2_data')
    print('downloaded data', flush=True)
if not glob.glob('**/New_Test_Dataset.csv', recursive=True):
    urllib.request.urlretrieve('https://github.com/Shibu4064/IndoNLP/raw/main/New_Test_Dataset.csv', 'New_Test_Dataset.csv')

# ---------------- data (same cleaning as BFN2-20) ----------------
parts = []
for sp in ['train', 'val', 'test']:
    d = pd.read_csv(find(f'{sp}_cleaned.csv')); d['split'] = sp; parts.append(d)
raw = pd.concat(parts, ignore_index=True)
raw['h'] = raw.Headline.map(norm); raw['c'] = raw.Content.map(norm)
raw['y'] = (raw.Label != 3).astype(int)                # 1 = fake
raw['key'] = raw.c.map(lambda x: hashlib.md5(x.encode()).hexdigest())
ok = raw.c.str.len() > 50
g = raw[ok].groupby('key').agg(ys=('y', 'nunique'))
conflict = set(g[g.ys > 1].index)
clean = raw[ok & ~raw.key.isin(conflict)].copy()
clean['o'] = clean.split.map({'train': 0, 'val': 1, 'test': 2})
clean = clean.sort_values('o').drop_duplicates('key', keep='first').drop(columns='o')
orig = raw[raw.c.str.len() > 0].copy()
TR, VA, TE = (clean[clean.split == s].reset_index(drop=True) for s in ['train', 'val', 'test'])
OTE = orig[orig.split == 'test'].reset_index(drop=True)          # the authors' original test split
EXT = pd.read_csv(find('New_Test_Dataset.csv'))
EXT['h'] = EXT.Headline.map(norm); EXT['c'] = EXT.Content.map(norm); EXT['y'] = (EXT.Label == 0).astype(int)
if FAST_DEV_RUN:
    TR, VA, TE, OTE, EXT = (x.sample(min(len(x), n), random_state=0).reset_index(drop=True)
                            for x, n in [(TR, 600), (VA, 300), (TE, 300), (OTE, 300), (EXT, 100)])
    SEEDS, MAX_EPOCHS, PATIENCE = [42], 2, 1
print('clean train/val/test:', len(TR), len(VA), len(TE), '| original test:', len(OTE), '| external:', len(EXT))

def inp(d, v, c=None):
    """Text the model reads. c lets the swap test pass a modified body."""
    c = d.c if c is None else c
    if v == 'full': return (d.h + ' [SEP] ' + c).tolist()
    if v == 'cut':  return (d.h + ' [SEP] ' + c).tolist()
    return c.tolist()

def body(d, v):
    """The content part the model reads (edges already removed for cut/body)."""
    return d.c if v == 'full' else d.c.str[K:-K]

# ---------------- model ----------------
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
print('device', dev, flush=True)
if dev == 'cpu': print('WARNING: no Mac GPU found, this will be very slow', flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def collate(b):
    t, y = zip(*b)
    enc = tok(list(t), truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
    enc['labels'] = torch.tensor(y); return enc

@torch.no_grad()
def proba(model, texts, bs=64):
    if len(texts) == 0: return np.array([])
    model.eval(); out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        with torch.autocast('cuda', enabled=(dev == 'cuda')):
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def best_thr(y, p):
    ts = np.linspace(0.05, 0.95, 91)
    f = [f1_score(y, (p >= t).astype(int), average='macro') for t in ts]
    i = int(np.argmax(f)); return float(ts[i]), float(f[i])

mf1 = lambda y, p, t: round(100 * f1_score(y, (p >= t).astype(int), average='macro'), 2)

RES = f'{OUT}/results.csv'; EP = f'{OUT}/epochs.csv'; SW = f'{OUT}/swap.csv'
done = set()
if os.path.exists(RES):
    r0 = pd.read_csv(RES); done = set(zip(r0.variant, r0.seed))
    print('already finished, skipping:', sorted(done))

def append(path, rows):
    pd.DataFrame(rows).to_csv(path, mode='a', header=not os.path.exists(path), index=False)

# run order: every variant once (seed 42) first, so useful results arrive early
for s in SEEDS:
    for v in VARIANTS:
        if (v, s) in done: continue
        t_run = time.time()
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, use_kernels=False).to(dev)
        except TypeError:
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(dev)
        tr_texts = inp(TR, v, body(TR, v)); va_texts = inp(VA, v, body(VA, v)); ot_texts = inp(OTE, v, body(OTE, v))
        dl = DataLoader(list(zip(tr_texts, TR.y.tolist())), batch_size=BATCH, shuffle=True, collate_fn=collate)
        w = torch.tensor([1.0, (TR.y == 0).sum() / max((TR.y == 1).sum(), 1)], dtype=torch.float, device=dev)
        lossf = torch.nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        steps = MAX_EPOCHS * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * steps), steps)
        scaler = torch.amp.GradScaler('cuda', enabled=(dev == 'cuda'))
        best, best_ep, best_state, bad = -1, 0, None, 0
        for ep in range(1, MAX_EPOCHS + 1):
            model.train(); t0 = time.time(); tot = 0.0
            for b in dl:
                b = {k: x.to(dev) for k, x in b.items()}; y = b.pop('labels')
                with torch.autocast('cuda', enabled=(dev == 'cuda')):
                    loss = lossf(model(**b).logits.float(), y)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
                tot += loss.item()
            pv = proba(model, va_texts); thr, fval = best_thr(VA.y.values, pv)
            pot = proba(model, ot_texts)     # logged for the curve only; never used to choose anything
            row = {'variant': v, 'seed': s, 'epoch': ep, 'train_loss': round(tot / len(dl), 4),
                   'val_macroF1': round(100 * fval, 2), 'orig_test_macroF1': mf1(OTE.y, pot, thr),
                   'seconds': round(time.time() - t0)}
            append(EP, [row]); print(row, flush=True)
            if fval > best: best, best_ep, bad = fval, ep, 0; best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
            else: bad += 1
            if bad >= PATIENCE: print(f'early stop: no gain for {PATIENCE} epochs, best epoch {best_ep}', flush=True); break
        model.load_state_dict(best_state)
        pv = proba(model, va_texts); thr, _ = best_thr(VA.y.values, pv)
        pt = proba(model, inp(TE, v, body(TE, v)))
        pot = proba(model, ot_texts)
        pex = proba(model, inp(EXT, v, body(EXT, v)))

        # swap test on the edges the model actually reads (first/last 60 chars of ITS content)
        pred = (pt >= thr).astype(int)
        rl = TE[(TE.y == 0) & (pred == 0)].reset_index(drop=True)
        fk = TE[(TE.y == 1) & (pred == 1)].reset_index(drop=True)
        if len(rl) > 2000: rl = rl.sample(2000, random_state=0).reset_index(drop=True)
        def swapped(target, donor):
            d = donor.sample(len(target), replace=True, random_state=1).reset_index(drop=True)
            tb, db = body(target, v).reset_index(drop=True), body(d, v).reset_index(drop=True)
            return inp(target, v, db.str[:K] + tb.str[K:-K] + db.str[-K:])
        flip = lambda texts, to: round(100 * float(np.mean((proba(model, texts) >= thr).astype(int) == to)), 2)
        append(SW, [{'variant': v, 'seed': s, 'real_gets_fake_edges_%': flip(swapped(rl, fk), 1),
                     'control_real_gets_real_edges_%': flip(swapped(rl, rl), 1),
                     'fake_gets_real_edges_%': flip(swapped(fk, rl), 0),
                     'control_fake_gets_fake_edges_%': flip(swapped(fk, fk), 0),
                     'n_real': len(rl), 'n_fake': len(fk)}])

        append(RES, [{'variant': v, 'seed': s, 'best_epoch': best_ep, 'epochs_run': ep, 'threshold': thr,
                      'clean_test_macroF1': mf1(TE.y, pt, thr), 'orig_test_macroF1': mf1(OTE.y, pot, thr),
                      'external_macroF1': mf1(EXT.y, pex, thr), 'minutes': round((time.time() - t_run) / 60, 1)}])
        print(pd.read_csv(RES).tail(1).to_dict('records'), flush=True)
        print(pd.read_csv(SW).tail(1).to_dict('records'), flush=True)
        del model, best_state
        if dev == 'cuda': torch.cuda.empty_cache()
        if dev == 'mps': torch.mps.empty_cache()

print('\n==== SUMMARY ====')
r = pd.read_csv(RES)
print(r.groupby('variant')[['clean_test_macroF1', 'orig_test_macroF1', 'external_macroF1', 'best_epoch']].agg(['mean', 'std']).round(2))
print(pd.read_csv(SW).groupby('variant').mean(numeric_only=True).round(2))
print('ALL DONE')
