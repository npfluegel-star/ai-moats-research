import pandas as pd,numpy as np,re,html
from f2 import doc,D,I1,S1,I7,S7,AI,samp
def isheading(t,pos):
    pre=t[max(0,pos-40):pos].rstrip()
    if pre=='' : return True
    if pre.lower().endswith('table of contents'): return True
    ch=pre[-1]
    return not (ch.islower() or ch in ',“"‘\'(' ) # preceded by lowercase word/quote/comma = cross-reference
def sect2(t,start,stop):
    for m in re.finditer(start,t,flags=re.I):
        if not isheading(t,m.start()): continue
        for e in re.finditer(stop,t[m.end():],flags=re.I):
            if isheading(t,m.end()+e.start()):
                L=m.end()+e.start()-m.start()
                if L>=3000: return t[m.start():m.start()+L]
                break
    return ''
rows=[]
for c in samp.cik:
    d=doc(c)
    if d is None: rows.append(dict(cik=c,ok=False,exposure=np.nan)); continue
    t=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',open(D+d[2],encoding='utf-8',errors='ignore').read())))
    a=sect2(t,I1,S1); b=sect2(t,I7,S7); ok=len(a)>=3000 and len(b)>=3000
    sent=[x for x in re.split(r'(?<=[.!?])\s+',a+' '+b) if len(x)>30] if ok else []
    rows.append(dict(cik=c,ok=ok,exposure=(sum(bool(AI.search(x)) for x in sent)/len(sent)) if sent else np.nan,n=len(sent),l1=len(a),l7=len(b)))
e=pd.DataFrame(rows); e.to_csv('myexpo_alt.csv',index=False)
o=pd.read_csv('myexpo.csv'); m=o.merge(e,on='cik',suffixes=('_o','_a'))
print('alt pass',e.ok.sum(),'orig',o.ok.sum(), 'both',(m.ok_o&m.ok_a).sum())
b=m[m.ok_o&m.ok_a]; print('corr exposure',b.exposure_o.corr(b.exposure_a),'spearman',b.exposure_o.corr(b.exposure_a,method='spearman'),'changed',(b.n_o!=b.n_a).sum(),'high-flag flips',((b.exposure_o>b.exposure_o.median())!=(b.exposure_a>b.exposure_a.median())).sum())
