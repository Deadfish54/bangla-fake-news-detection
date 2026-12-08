import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# BFN2-20 · Clean data, shortcut probes and BanglaBERT fine-tuning (one notebook)

This single notebook replaces the earlier separate experiments. It:

1. loads the authors' BanFakeNews-2.0 splits (`train/val/test_cleaned.csv`);
2. **audits and cleans** them: removes articles whose identical text carries both a real and a fake label, exact duplicates, and val/test articles whose text is also in train;
3. runs **shortcut probes** (TF-IDF): full text vs only the first/last 60 characters vs surface statistics;
4. optionally applies our **fine-grained type labels** (`type_labels.csv`) to drop fake-labelled items that are not fake news (fact-check, appears genuine, not news);
5. **fine-tunes BanglaBERT** (3 seeds) with a plain PyTorch loop, picks the threshold on validation only, and reports test macro-F1;
6. runs **flip tests** on the fine-tuned model (website-signature swap, one COVID sentence).
7. trains a **fake-type classifier** on our 300 labels (5-fold) and
8. uses it to **predict a type for every fake article** in the dataset;
9. runs a **zero-shot LLM comparison** (Qwen2.5-7B-Instruct, 4-bit) including the same website-swap test.

Every BanglaBERT model is also scored on the authors' original test split and on their external 1,000-article set.

Settings are in the next cell. `FAST_DEV_RUN = True` checks that everything runs in a few minutes.""")

code("""import os, re, glob, json, time, hashlib, unicodedata, random, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score, classification_report
from scipy.sparse import hstack
warnings.filterwarnings('ignore')

# ---------------- settings ----------------
FAST_DEV_RUN   = False          # True = small samples, a few minutes, only to check the pipeline
DATA_VERSIONS  = ['original', 'clean']   # run both: authors' splits as released, and our cleaned splits
USE_TYPE_LABELS = True          # True = drop fake items we labelled factcheck / genuine / notnews (needs type_labels.csv)
MODEL_NAME     = 'csebuetnlp/banglabert'
SEEDS          = [43, 44]        # seed 42 already done in run 1 (results in our repo); these two complete the 3-seed table
RUN_LLM        = True            # section 9: zero-shot Qwen2.5-7B-Instruct (4-bit) comparison
LLM_NAME       = 'Qwen/Qwen2.5-7B-Instruct'
MAX_LEN        = 256
EPOCHS         = 3
LR             = 2e-5
BATCH          = 16
WARMUP_FRAC    = 0.1
OUT            = 'bfn2_20_out'
os.makedirs(OUT, exist_ok=True)
REAL, FAKE = 0, 1               # in this notebook y = 1 means fake""")

code("""def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'**/{name}', recursive=True)
    if not hits: raise FileNotFoundError(f'{name} not found: add the BanFakeNews-2.0 dataset as input')
    return hits[0]

# Not on Kaggle with the dataset attached? Download the authors' official splits from their GitHub (Shibu4064/IndoNLP)
# and our type labels from our repo.
if not glob.glob('/kaggle/input/**/train_cleaned.csv', recursive=True) and not glob.glob('**/train_cleaned.csv', recursive=True):
    import subprocess, urllib.request
    subprocess.run('pip -q install py7zr', shell=True)
    import py7zr
    os.makedirs('bfn2_data', exist_ok=True)
    for sp in ['train', 'val', 'test']:
        url = f'https://github.com/Shibu4064/IndoNLP/raw/main/Datasets/{sp}_cleaned.7z'
        urllib.request.urlretrieve(url, f'bfn2_data/{sp}.7z')
        with py7zr.SevenZipFile(f'bfn2_data/{sp}.7z', 'r') as z: z.extractall('bfn2_data')
    print('downloaded:', glob.glob('bfn2_data/**/*.csv', recursive=True))
if not glob.glob('**/New_Test_Dataset.csv', recursive=True) and not glob.glob('/kaggle/input/**/New_Test_Dataset.csv', recursive=True):
    import urllib.request
    urllib.request.urlretrieve('https://github.com/Shibu4064/IndoNLP/raw/main/New_Test_Dataset.csv', 'New_Test_Dataset.csv')
if not glob.glob('**/type_labels.csv', recursive=True) and not glob.glob('/kaggle/input/**/type_labels.csv', recursive=True):
    import urllib.request
    urllib.request.urlretrieve('https://raw.githubusercontent.com/Deadfish54/bangla-fake-news-detection/main/bfn2_llm_fabrication/labeling/type_labels.csv', 'type_labels.csv')

def norm(s):
    s = '' if pd.isna(s) else str(s)
    s = unicodedata.normalize('NFC', s)
    s = s.replace('\\u09af\\u09bc', '\\u09df').replace('\\u09a1\\u09bc', '\\u09dc').replace('\\u09a2\\u09bc', '\\u09dd')
    return re.sub(r'\\s+', ' ', s).strip()

parts = []
for sp in ['train', 'val', 'test']:
    d = pd.read_csv(find(f'{sp}_cleaned.csv'))
    d['split'] = sp
    parts.append(d)
raw = pd.concat(parts, ignore_index=True)
raw['h'] = raw.Headline.map(norm); raw['c'] = raw.Content.map(norm)
raw['y'] = (raw.Label != 3).astype(int)          # label 3 = authentic, 0/1/2 = fake (undocumented sub-labels)
raw['key'] = raw.c.map(lambda x: hashlib.md5(x.encode()).hexdigest())
print(raw.groupby('split').y.agg(['size', 'sum']).rename(columns={'sum': 'fake'}))
print('raw label values:', raw.Label.value_counts().sort_index().to_dict())""")

md("## 1 · Audit and cleaning")
code("""ok = raw.c.str.len() > 50
g = raw[ok].groupby('key').agg(n=('y', 'size'), ys=('y', 'nunique'), splits=('split', 'nunique'))
conflict_keys = set(g[g.ys > 1].index)
print(f'same text with BOTH labels: {len(conflict_keys):,} groups, {int(g[g.ys>1].n.sum()):,} rows')
print(f'duplicate groups crossing splits: {(g.splits > 1).sum():,}')
trk = set(raw[(raw.split == 'train') & ok].key)
for sp in ['val', 'test']:
    m = raw[(raw.split == sp) & ok]
    print(f'{sp}: {m.key.isin(trk).sum():,} of {len(m):,} rows also in train')

def make_clean(df):
    d = df[(df.c.str.len() > 50) & (~df.key.isin(conflict_keys))].copy()
    order = {'train': 0, 'val': 1, 'test': 2}
    d['o'] = d.split.map(order)
    d = d.sort_values('o').drop_duplicates('key', keep='first')   # a text stays only in its earliest split
    return d.drop(columns='o')

DATA = {'clean': make_clean(raw), 'original': raw[raw.c.str.len() > 0].copy()}
for v in DATA_VERSIONS:
    print(v, DATA[v].groupby('split').y.agg(['size', 'sum']).rename(columns={'sum': 'fake'}).to_dict())""")

md("## 2 · Optional: apply our fine-grained type labels")
code("""if USE_TYPE_LABELS:
    tl = pd.read_csv(find('type_labels.csv'))          # columns: key, type, g  (key = md5 of whitespace-normalised Content)
    data = DATA['clean']
    data['key_simple'] = data.Content.fillna('').map(lambda s: hashlib.md5(re.sub(r'\\s+', ' ', str(s)).strip().encode()).hexdigest())
    not_fake = set(tl[tl.type.isin(['factcheck', 'genuine', 'notnews'])].key)
    print('type labels matched in data:', data.key_simple.isin(set(tl.key)).sum(), 'of', len(tl))
    before = len(data)
    data = data[~(data.key_simple.isin(not_fake) & (data.y == 1))]
    print(f'dropped {before-len(data)} fake-labelled items that our labels say are not fake news')
    DATA['clean_typed'] = data; DATA_VERSIONS = DATA_VERSIONS + ['clean_typed']""")

md("## 3 · Shortcut probes (TF-IDF + logistic regression)")
code("""def splits(v):
    d = DATA[v]; TR, VA, TE = (d[d.split == s] for s in ['train', 'val', 'test'])
    if FAST_DEV_RUN: TR, VA, TE = TR.sample(800, random_state=0), VA.sample(400, random_state=0), TE.sample(400, random_state=0)
    return TR, VA, TE

def probe(fx, name, an='word', ng=(1, 2)):
    v = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=200000, sublinear_tf=True)
    m = LogisticRegression(max_iter=2000, C=4, class_weight='balanced').fit(v.fit_transform(fx(TR)), TR.y)
    p = m.predict(v.transform(fx(TE)))
    return {'probe': name, 'macroF1': round(100 * f1_score(TE.y, p, average='macro'), 1), 'fakeF1': round(100 * f1_score(TE.y, p), 1)}

def surface(d):
    c = d.c
    L = c.str.len() + 1
    return np.c_[np.log1p(c.str.len()), np.log1p(d.h.str.len()), c.str.count('।') / L * 1000,
                 c.str.count('[A-Za-z]') / L * 1000, c.str.count('[0-9০-৯]') / L * 1000, c.str.count('[?!]') / L * 1000]

allp = []
for v in DATA_VERSIONS:
  TR, VA, TE = splits(v)
  rows = [probe(lambda d: d.h + ' ' + d.c, 'full headline + content'),
          probe(lambda d: d.h + ' ' + d.c.str[60:-60], 'body without first/last 60 chars'),
          probe(lambda d: d.c.str[:60] + ' ' + d.c.str[-60:], 'ONLY first + last 60 chars', 'char_wb', (2, 4)),
          probe(lambda d: d.h, 'headline only')]
  gb = GradientBoostingClassifier().fit(surface(TR), TR.y); p = gb.predict(surface(TE))
  rows.append({'probe': '6 surface statistics only', 'macroF1': round(100 * f1_score(TE.y, p, average='macro'), 1), 'fakeF1': round(100 * f1_score(TE.y, p), 1)})
  for r in rows: r['data'] = v
  allp += rows
probes = pd.DataFrame(allp); probes.to_csv(f'{OUT}/probes.csv', index=False); probes""")

md("## 4 · Fine-tune BanglaBERT (3 seeds, threshold chosen on validation)")
code("""import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device', dev)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)

class DS(Dataset):
    def __init__(self, d): self.t = (d.h + ' [SEP] ' + d.c).tolist(); self.y = d.y.tolist()
    def __len__(self): return len(self.t)
    def __getitem__(self, i): return self.t[i], self.y[i]

def collate(b):
    t, y = zip(*b)
    enc = tok(list(t), truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt')
    enc['labels'] = torch.tensor(y)
    return enc

@torch.no_grad()
def predict_proba(model, texts, bs=64):
    if len(texts) == 0: return np.array([])
    model.eval(); out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        with torch.autocast(dev, enabled=(dev == 'cuda')):
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def best_threshold(y, p):
    ts = np.linspace(0.05, 0.95, 91)
    f = [f1_score(y, (p >= t).astype(int), average='macro') for t in ts]
    return float(ts[int(np.argmax(f))])

def run_seed(seed, TR, VA, TE):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(dev)
    dl = DataLoader(DS(TR), batch_size=BATCH, shuffle=True, collate_fn=collate)
    w = torch.tensor([1.0, (TR.y == 0).sum() / max((TR.y == 1).sum(), 1)], dtype=torch.float, device=dev)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(WARMUP_FRAC * steps), steps)
    scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    best, best_state = -1, None
    for ep in range(EPOCHS):
        model.train(); t0 = time.time()
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}; y = b.pop('labels')
            with torch.autocast(dev, enabled=(dev == 'cuda')):
                loss = lossf(model(**b).logits.float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        pv = predict_proba(model, (VA.h + ' [SEP] ' + VA.c).tolist())
        f = f1_score(VA.y, (pv >= 0.5).astype(int), average='macro')
        print(f'seed {seed} epoch {ep+1}: val macroF1 {100*f:.1f} ({time.time()-t0:.0f}s)')
        if f > best: best, best_state = f, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    pv = predict_proba(model, (VA.h + ' [SEP] ' + VA.c).tolist()); thr = best_threshold(VA.y.values, pv)
    pt = predict_proba(model, (TE.h + ' [SEP] ' + TE.c).tolist())
    res = {'seed': seed, 'threshold': thr,
           'test_macroF1': round(100 * f1_score(TE.y, (pt >= thr).astype(int), average='macro'), 2),
           'test_fakeF1': round(100 * f1_score(TE.y, (pt >= thr).astype(int)), 2)}
    return model, thr, pt, res

EXT = pd.read_csv(find('New_Test_Dataset.csv'))
EXT['h'] = EXT.Headline.map(norm); EXT['c'] = EXT.Content.map(norm); EXT['y'] = (EXT.Label == 0).astype(int)   # 0 = fake in this file
if FAST_DEV_RUN: EXT = EXT.sample(200, random_state=0)
print('external set:', len(EXT), 'rows,', int(EXT.y.sum()), 'fake')
if FAST_DEV_RUN: SEEDS, EPOCHS = SEEDS[:1], 1
results, MODELS, model = [], {}, None
for v in DATA_VERSIONS:
    TR, VA, TE = splits(v)
    for s in SEEDS:
        if model is not None: del model; torch.cuda.empty_cache()
        model, thr, pt, r = run_seed(s, TR, VA, TE); r['data'] = v; results.append(r); print(r)
        # cross-tests: same model on the ORIGINAL test split (the paper's test) and on the authors' external 1,000-article set
        tests = {'original test': splits('original')[2], 'external set': EXT} if v != 'original' else {'external set': EXT}
        for tn, T0 in tests.items():
            p0 = predict_proba(model, (T0.h + ' [SEP] ' + T0.c).tolist())
            results.append({'seed': s, 'threshold': thr, 'data': f'{v} -> {tn}',
                            'test_macroF1': round(100 * f1_score(T0.y, (p0 >= thr).astype(int), average='macro'), 2),
                            'test_fakeF1': round(100 * f1_score(T0.y, (p0 >= thr).astype(int)), 2)})
            print(results[-1])
        pd.DataFrame(results).to_csv(f'{OUT}/banglabert_results.csv', index=False)   # saved after every run
    MODELS[v] = (model.state_dict(), thr)
res = pd.DataFrame(results); res.to_csv(f'{OUT}/banglabert_results.csv', index=False)
print(res.groupby('data').test_macroF1.agg(['mean', 'std', 'count']))""")

md("## 5 · Flip tests on the fine-tuned model (last seed)")
code("""K = 60
covid = ' দেশে করোনা পরিস্থিতি নিয়ে স্বাস্থ্য অধিদপ্তর নতুন নির্দেশনা দিয়েছে। '
flood = ' দেশে বন্যা পরিস্থিতি নিয়ে দুর্যোগ অধিদপ্তর নতুন নির্দেশনা দিয়েছে। '

def swap(target, donor):
    if len(target) == 0 or len(donor) == 0: return []
    d = donor.sample(len(target), replace=True, random_state=1).reset_index(drop=True)
    return (target.h + ' [SEP] ' + d.c.str[:K] + target.c.str[K:-K] + d.c.str[-K:]).tolist()

def flip(texts, to, thr):
    if len(texts) == 0: return float('nan')
    return float(np.mean((predict_proba(model, texts) >= thr).astype(int) == to))

allflips = []
for v in DATA_VERSIONS:
    model.load_state_dict(MODELS[v][0]); thr = MODELS[v][1]
    TR, VA, TE = splits(v)
    pred = (predict_proba(model, (TE.h + ' [SEP] ' + TE.c).tolist()) >= thr).astype(int)
    fk = TE[(TE.y == 1) & (pred == 1)].reset_index(drop=True); rl = TE[(TE.y == 0) & (pred == 0)].reset_index(drop=True)
    if len(rl) > 2000: rl = rl.sample(2000, random_state=0).reset_index(drop=True)
    allflips.append(pd.DataFrame([
        {'data': v, 'test': 'fake gets a real article start/end', 'flip_%': 100 * flip(swap(fk, rl), 0, thr), 'n': len(fk)},
        {'data': v, 'test': 'control: fake gets another fake start/end', 'flip_%': 100 * flip(swap(fk, fk), 0, thr), 'n': len(fk)},
        {'data': v, 'test': 'real gets a fake article start/end', 'flip_%': 100 * flip(swap(rl, fk), 1, thr), 'n': len(rl)},
        {'data': v, 'test': 'control: real gets another real start/end', 'flip_%': 100 * flip(swap(rl, rl), 1, thr), 'n': len(rl)},
        {'data': v, 'test': 'real + one COVID sentence', 'flip_%': 100 * flip((rl.h + ' [SEP] ' + rl.c + covid).tolist(), 1, thr), 'n': len(rl)},
        {'data': v, 'test': 'real + same sentence about floods', 'flip_%': 100 * flip((rl.h + ' [SEP] ' + rl.c + flood).tolist(), 1, thr), 'n': len(rl)},
    ]).round(2))
flips = pd.concat(allflips); flips.to_csv(f'{OUT}/flips.csv', index=False); flips""")


md("""## 6 · What to run

Seeds 43 and 44 complete the 3-seed table (seed 42 is in our repo). One run covers both versions (original and clean); set `USE_TYPE_LABELS=True` to add a third version with the not-really-fake items removed. On Colab the data downloads by itself. All tables are saved in `bfn2_20_out/`.""")

md("""## 7 · Fake-type classifier on our labels (5-fold, BanglaBERT)

Uses `type_labels.csv` (300 labelled fake-class articles). Three classes: satire, not_fake (appears genuine + fact-check + not news), other_fake (clickbait + misleading + fabricated). Small data, so 5-fold cross-validation, 1 seed.""")
code("""from sklearn.model_selection import StratifiedKFold
tl = pd.read_csv(find('type_labels.csv'))
raw['key_simple'] = raw.Content.fillna('').map(lambda s: hashlib.md5(re.sub(r'\\s+', ' ', str(s)).strip().encode()).hexdigest())
T = raw.drop_duplicates('key_simple').merge(tl, left_on='key_simple', right_on='key')
classes = sorted(T.g.unique()); T['yy'] = T.g.map({c: i for i, c in enumerate(classes)})
print(T.g.value_counts())
preds = np.zeros(len(T), dtype=int)
for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(T, T.yy)):
    m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(classes), ignore_mismatched_sizes=True).to(dev)
    A = T.iloc[tr].assign(y=T.yy.iloc[tr].values); B = T.iloc[te]
    dl = DataLoader(DS(A), batch_size=BATCH, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-5, weight_decay=0.01)
    for ep in range(5):
        m.train()
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}; y = b.pop('labels')
            loss = torch.nn.functional.cross_entropy(m(**b).logits.float(), y)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        enc = tok((B.h + ' [SEP] ' + B.c).tolist(), truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        preds[te] = m(**enc).logits.argmax(-1).cpu().numpy()
    print('fold', fold, 'done'); del m; torch.cuda.empty_cache()
print(classification_report(T.yy, preds, target_names=classes, digits=3))
pd.DataFrame({'class': classes}).to_csv(f'{OUT}/type_classes.csv', index=False)""")

md("""## 8 · Label every fake article with the type classifier

Train the same classifier on all labelled items, then predict a type for every unique fake-labelled article in BanFakeNews-2.0. These are **model predictions**, not hand labels: use them for the overall picture, and the 300 read labels for the exact percentages.""")
code("""m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(classes), ignore_mismatched_sizes=True).to(dev)
A = T.assign(y=T.yy.values)
dl = DataLoader(DS(A), batch_size=BATCH, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(m.parameters(), lr=3e-5, weight_decay=0.01)
torch.manual_seed(0)
for ep in range(5):
    m.train()
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}; y = b.pop('labels')
        loss = torch.nn.functional.cross_entropy(m(**b).logits.float(), y)
        opt.zero_grad(); loss.backward(); opt.step()
m.eval()
F = raw[(raw.y == 1) & (raw.c.str.len() > 50)].drop_duplicates('key_simple').reset_index(drop=True)
if FAST_DEV_RUN: F = F.sample(300, random_state=0).reset_index(drop=True)
probs = []
with torch.no_grad():
    texts = (F.h + ' [SEP] ' + F.c).tolist()
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i+64], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        with torch.autocast(dev, enabled=(dev == 'cuda')):
            probs.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
probs = np.concatenate(probs)
F['pred_type'] = [classes[i] for i in probs.argmax(1)]
for i, c in enumerate(classes): F[f'p_{c}'] = probs[:, i].round(3)
F['labelled_by_hand'] = F.key_simple.isin(set(T.key_simple))
F[['split', 'Label', 'Headline', 'pred_type', 'labelled_by_hand'] + [f'p_{c}' for c in classes]].to_csv(f'{OUT}/type_predictions_all_fake.csv', index=False)
share = pd.crosstab(F.Label, F.pred_type, margins=True, normalize='index').mul(100).round(1)
print('unique fake articles:', len(F)); print(share)
share.to_csv(f'{OUT}/type_predictions_share.csv')
del m; torch.cuda.empty_cache()""")

md("""## 9 · Zero-shot LLM comparison (Qwen2.5-7B-Instruct, 4-bit)

No training. The LLM reads each article and answers FAKE or REAL; we score P(FAKE) from its next-token probabilities.
Three tests: (a) 1,000 clean test articles (500 fake, 500 real), (b) the 300 typed articles: how often each type is called fake,
(c) the website swap: real articles the LLM calls real, given a fake article's first/last 60 characters. Does the LLM fall for the shortcut like BanglaBERT?""")
code("""if RUN_LLM:
    import subprocess; subprocess.run('pip -q install -U bitsandbytes accelerate', shell=True)
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if 'model' in globals(): del model
    torch.cuda.empty_cache()
    ltok = AutoTokenizer.from_pretrained(LLM_NAME); ltok.padding_side = 'left'
    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, device_map='auto',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type='nf4'))
    llm.eval()
    FAKE_ID = ltok.encode('FAKE', add_special_tokens=False)[0]; REAL_ID = ltok.encode('REAL', add_special_tokens=False)[0]

    def prompt(h, c):
        msg = [{'role': 'system', 'content': 'You are a careful fact-checker for Bangla news.'},
               {'role': 'user', 'content': 'Is the following Bangla news article fake news or real news? '
                'Answer with exactly one word: FAKE or REAL.\\n\\nHeadline: ' + h + '\\nArticle: ' + c[:1000]}]
        return ltok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def llm_pfake(h_list, c_list, bs=4):
        out = []
        for i in range(0, len(h_list), bs):
            enc = ltok([prompt(h, c) for h, c in zip(h_list[i:i+bs], c_list[i:i+bs])], return_tensors='pt', padding=True).to(llm.device)
            lg = llm(**enc).logits[:, -1, :].float()
            out.append(torch.softmax(lg[:, [FAKE_ID, REAL_ID]], -1)[:, 0].cpu().numpy())
        return np.concatenate(out)

    t0 = time.time(); n = 50 if FAST_DEV_RUN else 500
    TE = splits('clean')[2]
    S = pd.concat([TE[TE.y == 1].sample(min(n, (TE.y == 1).sum()), random_state=0), TE[TE.y == 0].sample(n, random_state=0)])
    S['p'] = llm_pfake(S.h.tolist(), S.c.tolist())
    llm_rows = [{'test': 'clean test, 1,000 balanced', 'threshold': 0.5,
                 'macroF1': round(100 * f1_score(S.y, (S.p >= 0.5).astype(int), average='macro'), 1),
                 'fakeF1': round(100 * f1_score(S.y, (S.p >= 0.5).astype(int)), 1), 'n': len(S)}]
    tb = best_threshold(S.y.values, S.p.values)
    llm_rows.append({'test': 'clean test, best threshold (optimistic)', 'threshold': tb,
                     'macroF1': round(100 * f1_score(S.y, (S.p >= tb).astype(int), average='macro'), 1),
                     'fakeF1': round(100 * f1_score(S.y, (S.p >= tb).astype(int)), 1), 'n': len(S)})
    print(llm_rows, f'{time.time()-t0:.0f}s')
    # (b) typed articles
    TT = T.copy(); TT['p'] = llm_pfake(TT.h.tolist(), TT.c.tolist())
    by_type = TT.groupby('type').p.agg(called_fake_pct=lambda x: round(100 * (x >= 0.5).mean(), 1), n='size')
    print(by_type); by_type.to_csv(f'{OUT}/llm_by_type.csv')
    # (c) website swap on real articles the LLM calls real
    rl = S[(S.y == 0) & (S.p < 0.5)].reset_index(drop=True); fk = S[S.y == 1].reset_index(drop=True)
    if len(rl) > 300: rl = rl.sample(300, random_state=0).reset_index(drop=True)
    def swapc(target, donor):
        d = donor.sample(len(target), replace=True, random_state=1).reset_index(drop=True)
        return (d.c.str[:K] + target.c.str[K:-K] + d.c.str[-K:]).tolist()
    for name, donor in [('real gets a fake article start/end', fk), ('control: real gets another real start/end', rl)]:
        p = llm_pfake(rl.h.tolist(), swapc(rl, donor))
        llm_rows.append({'test': 'flip: ' + name, 'threshold': 0.5, 'macroF1': None, 'fakeF1': None,
                         'flip_%': round(100 * (p >= 0.5).mean(), 2), 'n': len(rl)})
    llm_res = pd.DataFrame(llm_rows); llm_res.to_csv(f'{OUT}/llm_zero_shot.csv', index=False)
    S[['split', 'Label', 'y', 'p']].to_csv(f'{OUT}/llm_clean_test_scores.csv', index=False)
    print(llm_res, f'total {time.time()-t0:.0f}s')""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '/home/claude/bangla-fake-news-detection/bfn2_llm_fabrication/notebooks/BFN2_20_clean_finetune.ipynb')
print('written')
