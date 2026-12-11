import os, re, glob, json, time, hashlib, unicodedata, random, warnings, subprocess, urllib.request
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
warnings.filterwarnings('ignore')

FAST_DEV_RUN = os.environ.get('BFN_FAST') == '1'
MODEL_NAME   = 'csebuetnlp/banglabert'
MAX_LEN, BATCH, EPOCHS, LR = 256, 16, 3, 3e-5
CAP_BAIT     = 1500            # max BanglaBait articles per class used for training
OUT = 'bfn2_23_check' if FAST_DEV_RUN else 'bfn2_23_out'; os.makedirs(OUT, exist_ok=True)
TYPES = ['satire', 'clickbait', 'misleading', 'fabricated', 'factcheck', 'genuine', 'notnews']
GROUP = {'satire': 'satire', 'clickbait': 'deceptive fake', 'misleading': 'deceptive fake', 'fabricated': 'deceptive fake',
         'factcheck': 'mislabeled non-fake', 'genuine': 'mislabeled non-fake', 'notnews': 'mislabeled non-fake'}

def norm(s):
    s = '' if pd.isna(s) else str(s)
    s = unicodedata.normalize('NFC', s)
    s = s.replace('\\u09af\\u09bc', '\\u09df').replace('\\u09a1\\u09bc', '\\u09dc').replace('\\u09a2\\u09bc', '\\u09dd')
    return re.sub(r'\\s+', ' ', s).strip()
ksimple = lambda s: hashlib.md5(re.sub(r'\\s+', ' ', '' if pd.isna(s) else str(s)).strip().encode()).hexdigest()
knorm = lambda s: hashlib.md5(norm(s).encode()).hexdigest()
def find(name):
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
print('gold articles:', len(G)); print(G.type.value_counts())
subprocess.run('pip -q install kagglehub', shell=True)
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
              'n': [len(G)] + [int((EXTRA.src == s).sum()) for s in EXTRA.src.unique()]}).to_csv(f'{OUT}/data_used.csv', index=False)

# ---------------- BFN2-23: do more epochs help the TYPE classifiers? ----------------
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
GROUPS = ['satire', 'mislabeled non-fake', 'deceptive fake']
SEEDS = [0, 1, 2]; MAX_EPOCHS = 20; PATIENCE = 3
if FAST_DEV_RUN: SEEDS, MAX_EPOCHS = [0], 2

def collate(b):
    t, y = zip(*b)
    enc = tok(list(t), truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt'); enc['labels'] = torch.tensor(y); return enc

@torch.no_grad()
def predict(m, texts, bs=64):
    m.eval(); out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], truncation=True, max_length=MAX_LEN, padding=True, return_tensors='pt').to(dev)
        with torch.autocast(dev, enabled=(dev == 'cuda')):
            out.append(torch.softmax(m(**enc).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)

def train(texts, y, labels, seed, epochs, val=None, test=None, log=None):
    """epochs = fixed number when val is None; otherwise the maximum, with early stopping on val macro-F1."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels), ignore_mismatched_sizes=True).to(dev)
    cnt = np.bincount(y, minlength=len(labels)).astype(float)
    w = torch.tensor(np.where(cnt > 0, (cnt.sum() / np.maximum(cnt, 1) / len(labels)) ** 0.5, 0.0), dtype=torch.float, device=dev)
    dl = DataLoader(list(zip(texts, y)), batch_size=BATCH, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01); steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps); scaler = torch.amp.GradScaler(enabled=(dev == 'cuda'))
    best, best_ep, best_state, bad = -1, 0, None, 0
    for ep in range(1, epochs + 1):
        m.train()
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}; yy = b.pop('labels')
            with torch.autocast(dev, enabled=(dev == 'cuda')):
                loss = torch.nn.functional.cross_entropy(m(**b).logits.float(), yy, weight=w)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        if val is not None:
            vt, vy = val
            vf = f1_score(vy, predict(m, vt).argmax(1), average='macro', labels=sorted(set(vy)))
            if log is not None:
                tt, ty = test   # logged for the curve only; never used to choose anything
                log.append({'epoch': ep, 'val_macroF1': round(100 * vf, 2), 'test_acc': round(100 * accuracy_score(ty, predict(m, tt).argmax(1)), 2)})
            if vf > best: best, best_ep, bad = vf, ep, 0; best_state = {k: x.detach().cpu().clone() for k, x in m.state_dict().items()}
            else: bad += 1
            if bad >= PATIENCE: break
    if best_state is not None: m.load_state_dict(best_state)
    return m, best_ep

TXT = lambda d: (d.h + ' [SEP] ' + d.c).tolist()
skf_y = G.type.where(G.type.map(G.type.value_counts()) >= 5, 'rare')
G['grp'] = G.type.map(GROUP)
SETTINGS = [  # name, label set, label column, use borrowed data, old fixed epochs
    ('3-type, gold only', GROUPS, 'grp', False, 5),
    ('7-type, gold only', TYPES, 'type', False, 3),
    ('7-type, gold + borrowed', TYPES, 'type', True, 3),
]
rows, curves = [], []
for name, labels, col, borrow, fixed in SETTINGS:
    LI = {t: i for i, t in enumerate(labels)}
    for seed in SEEDS:
        for mode in ['fixed', 'early stop']:
            pred = np.empty(len(G), dtype=object); eps = []; t0 = time.time()
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(G, skf_y)):
                TRg = G.iloc[tr]; TE = G.iloc[te]
                if mode == 'early stop':   # hold out 20% of the gold training part as validation (gold only, like the test)
                    sy = skf_y.iloc[tr]
                    TRg, VA = train_test_split(TRg, test_size=0.2, stratify=sy, random_state=seed)
                TR = pd.concat([TRg[['h', 'c', col]], EXTRA.assign(**{col: EXTRA.type.map(GROUP) if col == 'grp' else EXTRA.type})[['h', 'c', col]]], ignore_index=True) if (borrow and len(EXTRA)) else TRg[['h', 'c', col]]
                y = TR[col].map(LI).values
                if mode == 'fixed':
                    m, be = train(TXT(TR), y, labels, seed, fixed); be = fixed
                else:
                    log = []
                    m, be = train(TXT(TR), y, labels, seed, MAX_EPOCHS, val=(TXT(VA), VA[col].map(LI).values), test=(TXT(TE), TE[col].map(LI).values), log=log)
                    curves += [dict(setting=name, seed=seed, fold=fold, **r) for r in log]
                p = predict(m, TXT(TE)); pred[te] = [labels[i] for i in p.argmax(1)]; eps.append(be)
                del m; torch.cuda.empty_cache()
            true = G[col].values
            r = {'setting': name, 'seed': seed, 'mode': mode, 'epochs (per fold)': ' '.join(map(str, eps)),
                 'accuracy': round(100 * accuracy_score(true, pred), 2), 'macro F1': round(100 * f1_score(true, pred, average='macro', labels=labels, zero_division=0), 2)}
            for t in labels: r[f'F1 {t}'] = round(100 * f1_score(true, pred, labels=[t], average='macro', zero_division=0), 1)
            if col == 'type':
                gt, gp = G.grp.values, pd.Series(pred).map(GROUP).values
                r['3-group accuracy'] = round(100 * accuracy_score(gt, gp), 2); r['3-group macro F1'] = round(100 * f1_score(gt, gp, average='macro'), 2)
            rows.append(r); print(r, f'{time.time()-t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(f'{OUT}/type_epoch_results.csv', index=False); pd.DataFrame(curves).to_csv(f'{OUT}/type_epoch_curves.csv', index=False)

R = pd.DataFrame(rows)
print('\n==== SUMMARY (mean over seeds) ====')
print(R.groupby(['setting', 'mode'])[['accuracy', 'macro F1']].agg(['mean', 'std']).round(2).to_string())
print('ALL DONE')
