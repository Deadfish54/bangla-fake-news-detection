# Keyword rule on the authors' external test set (New_Test_Dataset.csv, Label 0 = fake).
import pandas as pd, unicodedata
from sklearn.metrics import f1_score
def n(s):
    s = unicodedata.normalize('NFC', str(s))
    return s.replace('য়', 'য়').replace('ড়', 'ড়').replace('ঢ়', 'ঢ়')
E = pd.read_csv('New_Test_Dataset.csv'); y = (E.Label == 0).astype(int)
t = (E.Headline.fillna('') + ' ' + E.Content.fillna('')).map(n)
words = [n(w) for w in ['ভুয়া', 'ভুয়ো', 'গুজব', 'মিথ্যা', 'বিভ্রান্তিকর', 'ফ্যাক্টচেক', 'সত্যতা']]
pred = t.apply(lambda s: int(any(w in s for w in words)))
print('macro-F1', round(100 * f1_score(y, pred, average='macro'), 1))   # 87.3
