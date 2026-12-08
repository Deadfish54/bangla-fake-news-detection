import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s)); code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# BFN2-21 · Fine-grained fake-type classifier (7 types) with borrowed datasets

Extra run next to BFN2-20. Goal: a model that sorts fake-labelled news into the **fine types** (satire, clickbait, misleading, fabricated, fact-check, genuine, not news), not only 3 groups.

Our own 300 hand-checked labels have very few clickbait (6) and fabricated (4) examples, so we **borrow labelled data** from two public Bangla datasets:

* **BanFakeNews (2020, LREC)**: its labelled fake articles carry a type: clickbait, satire or misleading.
* **BanglaBait (RANLP 2023)**: 15k news articles, clickbait or not, each labelled by three linguists.

Rules:
1. Our 300 labels are the **gold test**. Borrowed data is only ever used for **training**; any borrowed article whose text equals one of our gold articles is removed.
2. 5-fold cross-validation on the gold set, run twice: **gold only** vs **gold + borrowed**, so the effect of the borrowed data is measured, not assumed.
3. Outside tests: the model is also scored on BanglaBait's own test split (can it find clickbait?) and on held-out BanFakeNews-2020 fakes.
4. Finally the gold + borrowed model predicts a fine type for every fake article in BanFakeNews-2.0 (**model predictions**, not hand labels).

`unsure` (1 article) is not a type, so it is left out. Fabricated / fact-check / not news have no borrowed data and few gold examples: expect weak scores there, and report them honestly.""")

code("""import os, re, glob, json, time, hashlib, unicodedata, random, warnings, subprocess, urllib.request
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
warnings.filterwarnings('ignore')

FAST_DEV_RUN = False
MODEL_NAME   = 'csebuetnlp/banglabert'
MAX_LEN, BATCH, EPOCHS, LR = 256, 16, 3, 3e-5
CAP_BAIT     = 1500            # max BanglaBait articles per class used for training
OUT = 'bfn2_21_out'; os.makedirs(OUT, exist_ok=True)
TYPES = ['satire', 'clickbait', 'misleading', 'fabricated', 'factcheck', 'genuine', 'notnews']
GROUP = {'satire': 'satire', 'clickbait': 'deceptive fake', 'misleading': 'deceptive fake', 'fabricated': 'deceptive fake',
         'factcheck': 'mislabeled non-fake', 'genuine': 'mislabeled non-fake', 'notnews': 'mislabeled non-fake'}

def norm(s):
    s = '' if pd.isna(s) else str(s)
    s = unicodedata.normalize('NFC', s)
    s = s.replace('\\u09af\\u09bc', '\\u09df').replace('\\u09a1\\u09bc', '\\u09dc').replace('\\u09a2\\u09bc', '\\u09dd')
    return re.sub(r'\\s+', ' ', s).strip()
ksimple = lambda s: hashlib.md5(re.sub(r'\\s+', ' ', '' if pd.isna(s) else str(s)).strip().encode()).hexdigest()
knorm = lambda s: hashlib.md5(norm(s).encode()).hexdigest()""")

md("## 1 · BanFakeNews-2.0 and our gold type labels")
code("""def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(f'**/{name}', recursive=True)
    return hits[0] if hits else None
if not find('train_cleaned.csv'):
    subprocess.run('pip -q install py7zr', shell=True); import py7zr
    os.makedirs('bfn2_data', exist_ok=True)
    for sp in ['train', 'val', 'test']:
        urllib.request.urlretrieve(f'https://github.com/Shibu4064/IndoNLP/raw/main/Datasets/{sp}_cleaned.7z', f'bfn2_data/{sp}.7z')
        with py7zr.SevenZipFile(f'bfn2_data/{sp}.7z', 'r') as z: z.extractall('bfn2_data')
if not find('type_labels.csv'):
    base = 'https://raw.githubusercontent.com/Deadfish54/bangla-fake-news-detection/main/bfn2_llm_fabrication/labeling/'
    urllib.request.urlretrieve(base + 'type_labels.csv', 'type_labels.csv')
raw = pd.concat([pd.read_csv(find(f'{sp}_cleaned.csv')).assign(split=sp) for sp in ['train', 'val', 'test']], ignore_index=True)
raw['h'] = raw.Headline.map(norm); raw['c'] = raw.Content.map(norm); raw['ks'] = raw.Content.map(ksimple); raw['kn'] = raw.Content.map(knorm)
tl = pd.read_csv(find('type_labels.csv'))                      # key (md5 of whitespace-normalised Content), type, g
G = raw.drop_duplicates('ks').merge(tl, left_on='ks', right_on='key')
G = G[G.type.isin(TYPES)].reset_index(drop=True)
print('gold articles:', len(G)); print(G.type.value_counts())""")

md("## 2 · Borrowed data: BanFakeNews-2020 (typed fakes) and BanglaBait (clickbait)")
code("""subprocess.run('pip -q install kagglehub', shell=True)
import kagglehub
def kaggle_csvs(slug):
    try:
        p = kagglehub.dataset_download(slug); fs = glob.glob(p + '/**/*.csv', recursive=True)
        print(slug, '->', [os.path.basename(f) for f in fs]); return fs
    except Exception as e:
        print('could not download', slug, e); return []

# --- BanFakeNews 2020: find the file that has a fake-type column ---
B20 = []
for f in kaggle_csvs('cryptexcode/banfakenews'):
    d = pd.read_csv(f, low_memory=False)
    tcol = [c for c in d.columns if re.sub(r'[^a-z]', '', c.lower()) in ('ftype', 'faketype', 'type')]
    if not tcol: continue
    hcol = [c for c in d.columns if c.lower() in ('headline', 'title')][0]; ccol = [c for c in d.columns if c.lower() in ('content', 'article')][0]
    t = d[tcol[0]].astype(str).str.lower()
    lab = np.where(t.str.contains('click'), 'clickbait', np.where(t.str.contains('satir|parod'), 'satire',
                   np.where(t.str.contains('mislead|false'), 'misleading', None)))
    B20.append(pd.DataFrame({'Headline': d[hcol], 'Content': d[ccol], 'type': lab, 'src': 'banfakenews2020'}).dropna(subset=['type']))
B20 = pd.concat(B20, ignore_index=True) if B20 else pd.DataFrame(columns=['Headline', 'Content', 'type', 'src'])
print('BanFakeNews-2020 typed fakes:', B20.type.value_counts().to_dict())

# --- BanglaBait: train/dev/test with title, content, label (1 = clickbait) ---
BB = {}
for f in kaggle_csvs('motaharmahtab/banglabait-bangla-clickbait-dataset'):
    n = os.path.basename(f).lower()
    if 'unlabel' in n: continue
    d = pd.read_csv(f, low_memory=False)
    if not {'title', 'content', 'label'} <= set(d.columns): continue
    sp = 'test' if 'test' in n else ('dev' if 'dev' in n or 'val' in n else 'train')
    BB[sp] = pd.DataFrame({'Headline': d.title, 'Content': d.content, 'label': d.label.astype(int)})
print({k: v.label.value_counts().to_dict() for k, v in BB.items()})

def prep(d):
    d = d.copy(); d['h'] = d.Headline.map(norm); d['c'] = d.Content.map(norm); d['kn'] = d.Content.map(knorm)
    return d[d.c.str.len() > 50]
B20 = prep(B20) if len(B20) else B20
gold_keys = set(G.kn)
if len(B20):
    before = len(B20); B20 = B20[~B20.kn.isin(gold_keys)].drop_duplicates('kn')
    print(f'BanFakeNews-2020: removed {before-len(B20)} articles that are also in our gold set or duplicated')
    B20_tr, B20_te = train_test_split(B20, test_size=0.2, stratify=B20.type, random_state=0)
else:
    B20_tr = B20_te = B20
bait_tr = pd.DataFrame()
if 'train' in BB:
    t = prep(BB['train']); t = t[~t.kn.isin(gold_keys)]
    t = pd.concat([g.sample(min(CAP_BAIT, len(g)), random_state=0) for _, g in t.groupby('label')])
    bait_tr = t.assign(type=np.where(t.label == 1, 'clickbait', 'genuine'), src='banglabait')
bait_te = prep(BB['test']) if 'test' in BB else pd.DataFrame()
if FAST_DEV_RUN:
    B20_tr = B20_tr.groupby('type').head(30); bait_tr = bait_tr.groupby('type').head(30) if len(bait_tr) else bait_tr
    B20_te = B20_te.head(60); bait_te = bait_te.groupby('label').head(40) if len(bait_te) else bait_te
EXTRA = pd.concat([x[['h', 'c', 'type', 'src']] for x in [B20_tr, bait_tr] if len(x)], ignore_index=True)
print('borrowed training articles:', len(EXTRA)); print(pd.crosstab(EXTRA.type, EXTRA.src) if len(EXTRA) else 'none')
pd.DataFrame({'source': ['gold'] + list(EXTRA.src.unique()),
              'n': [len(G)] + [int((EXTRA.src == s).sum()) for s in EXTRA.src.unique()]}).to_csv(f'{OUT}/data_used.csv', index=False)""")

md("## 3 · Model and training loop (BanglaBERT, class-weighted)")
code("""import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
TI = {t: i for i, t in enumerate(TYPES)}

def collate(b):
    t, y = zip(*b)
    enc = tok(list(t), truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt'); enc['labels'] = torch.tensor(y); return enc

def train(df, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(TYPES), ignore_mismatched_sizes=True).to(dev)
    y = df.type.map(TI).values
    cnt = np.bincount(y, minlength=len(TYPES)).astype(float)
    w = torch.tensor(np.where(cnt > 0, (cnt.sum() / np.maximum(cnt, 1) / len(TYPES)) ** 0.5, 0.0), dtype=torch.float, device=dev)
    dl = DataLoader(list(zip((df.h + ' [SEP] ' + df.c).tolist(), y)), batch_size=BATCH, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01); steps = EPOCHS * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    for ep in range(1 if FAST_DEV_RUN else EPOCHS):
        m.train()
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}; yy = b.pop('labels')
            with torch.autocast(dev, enabled=(dev == 'cuda')):
                loss = torch.nn.functional.cross_entropy(m(**b).logits.float(), yy, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
    return m

@torch.no_grad()
def predict(m, df, bs=64):
    m.eval(); out = []; texts = (df.h + ' [SEP] ' + df.c).tolist()
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        with torch.autocast(dev, enabled=(dev == 'cuda')):
            out.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(TYPES)))""")

md("## 4 · 5-fold test on our gold labels: gold only vs gold + borrowed data")
code("""skf_y = G.type.where(G.type.map(G.type.value_counts()) >= 5, 'rare')       # stratify; types with <5 items grouped
reports, allpred = [], {}
for setting in ['gold only', 'gold + borrowed']:
    pred = np.empty(len(G), dtype=object); t0 = time.time()
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(G, skf_y)):
        TR = G.iloc[tr][['h', 'c', 'type']]
        if setting == 'gold + borrowed' and len(EXTRA): TR = pd.concat([TR, EXTRA[['h', 'c', 'type']]], ignore_index=True)
        m = train(TR); p = predict(m, G.iloc[te]); pred[te] = [TYPES[i] for i in p.argmax(1)]
        del m; torch.cuda.empty_cache(); print(setting, 'fold', fold, f'{time.time()-t0:.0f}s')
    allpred[setting] = pred
    rep = classification_report(G.type, pred, labels=TYPES, digits=3, zero_division=0, output_dict=True)
    print(f'\\n=== {setting}: 7 fine types ==='); print(classification_report(G.type, pred, labels=TYPES, digits=3, zero_division=0))
    g_true, g_pred = G.type.map(GROUP), pd.Series(pred).map(GROUP)
    print(f'=== {setting}: collapsed to 3 groups ==='); print(classification_report(g_true, g_pred, digits=3, zero_division=0))
    for t in TYPES + ['macro avg']:
        reports.append({'setting': setting, 'class': t, 'precision': round(rep[t]['precision'], 3), 'recall': round(rep[t]['recall'], 3),
                        'f1': round(rep[t]['f1-score'], 3), 'support': int(rep[t]['support'])})
    reports.append({'setting': setting, 'class': '3-group macro F1', 'f1': round(f1_score(g_true, g_pred, average='macro'), 3)})
    reports.append({'setting': setting, 'class': '7-type accuracy', 'f1': round(accuracy_score(G.type, pred), 3)})
R = pd.DataFrame(reports); R.to_csv(f'{OUT}/gold_cv_report.csv', index=False)
pd.DataFrame({'item_type': G.type, **{k: v for k, v in allpred.items()}}).to_csv(f'{OUT}/gold_cv_predictions.csv', index=False)
print(R.pivot(index='class', columns='setting', values='f1'))""")

md("## 5 · Final model (all gold + borrowed): outside tests, then predict every fake article")
code("""TRALL = pd.concat([G[['h', 'c', 'type']]] + ([EXTRA[['h', 'c', 'type']]] if len(EXTRA) else []), ignore_index=True)
M = train(TRALL); outside = []
if len(bait_te):
    p = predict(M, bait_te); is_cb = (p.argmax(1) == TI['clickbait']).astype(int)
    outside.append({'test': 'BanglaBait test split: clickbait vs not', 'n': len(bait_te),
                    'clickbait F1': round(f1_score(bait_te.label, is_cb), 3), 'macro F1': round(f1_score(bait_te.label, is_cb, average='macro'), 3),
                    'accuracy': round(accuracy_score(bait_te.label, is_cb), 3)})
if len(B20_te):
    p = predict(M, B20_te); pt = [TYPES[i] for i in p.argmax(1)]
    outside.append({'test': 'BanFakeNews-2020 held-out fakes: clickbait / satire / misleading', 'n': len(B20_te),
                    'macro F1': round(f1_score(B20_te.type, pt, labels=['clickbait', 'satire', 'misleading'], average='macro'), 3),
                    'accuracy': round(accuracy_score(B20_te.type, pt), 3)})
    print(classification_report(B20_te.type, pt, labels=['clickbait', 'satire', 'misleading'], digits=3, zero_division=0))
O = pd.DataFrame(outside); O.to_csv(f'{OUT}/outside_tests.csv', index=False); print(O.to_string())

F = raw[(raw.Label != 3) & (raw.c.str.len() > 50)].drop_duplicates('ks').reset_index(drop=True)
if FAST_DEV_RUN: F = F.sample(300, random_state=0).reset_index(drop=True)
P = predict(M, F)
F['pred_type'] = [TYPES[i] for i in P.argmax(1)]; F['pred_group'] = F.pred_type.map(GROUP); F['confidence'] = P.max(1).round(3)
F['in_gold'] = F.ks.isin(set(G.ks))
F[['split', 'Label', 'Headline', 'pred_type', 'pred_group', 'confidence', 'in_gold']].to_csv(f'{OUT}/fine_type_predictions_all_fake.csv', index=False)
S = pd.DataFrame({'pred_type': F.pred_type.value_counts(), 'percent': F.pred_type.value_counts(normalize=True).mul(100).round(1)})
print('unique fake articles:', len(F)); print(S); S.to_csv(f'{OUT}/fine_type_share_all_fake.csv')
print(pd.crosstab(F.Label, F.pred_type, normalize='index').mul(100).round(1))""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '/home/claude/bangla-fake-news-detection/bfn2_llm_fabrication/notebooks/BFN2_21_fine_types.ipynb')
print('written')
