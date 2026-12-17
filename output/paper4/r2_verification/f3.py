import pandas as pd,numpy as np,random,re,html
from f2 import *
m=pd.read_csv('myexpo.csv'); ok=m[m.ok]
print(ok[['l1','l7','n']].describe().round(0))
print('short i1<8000',(ok.l1<8000).sum(),'short i7<8000',(ok.l7<8000).sum())
random.seed(11)
def txt(c):
    d=doc(c); return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',open(D+d[2],encoding='utf-8',errors='ignore').read())))
for c in random.sample(list(ok.cik),15):
    t=txt(c); a=sect(t,I1,S1); b=sect(t,I7,S7)
    r=ok[ok.cik==c].iloc[0]
    print(f'--{c} l1={len(a)} l7={len(b)} expo={r.exposure:.4f} n={r.n}\n  I1:{a[:110]!r} ... {a[-90:]!r}\n  I7:{b[:110]!r} ... {b[-90:]!r}')
