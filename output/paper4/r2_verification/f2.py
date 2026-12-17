import json,os,re,html,glob,pandas as pd,numpy as np
D='<repo>/data/raw/2026-12-12/q4_filings/'
rep=pd.read_csv('<repo>/data/paper4/q4f_exposure.csv')
samp=pd.read_csv('<repo>/data/paper4/q4f_sample.csv')
AI=re.compile(r"\b(artificial intelligence|AI|A\.I\.|machine learning|LLMs?|large language models?|generative|GenAI|foundation models?|ChatGPT|GPT)\b")
def sect(t,start,stop):
    # first heading occurrence whose text runs >=3000 chars before the next stop heading
    for m in re.finditer(start,t,flags=re.I):
        e=re.search(stop,t[m.end():],flags=re.I)
        if not e: continue
        L=m.end()+e.start()-m.start()
        if L>=3000: return t[m.start():m.start()+L]
    return ''
I1=r"item\s*1\s*\.?\s*(?:—|-|–|:)?\s*business"; S1=r"item\s*1a\s*\.?"
I7=r"item\s*7\s*\.?\s*(?:—|-|–|:)?\s*management"; S7=r"item\s*7a\s*\.?|item\s*8\s*\.?"
def doc(c):
    s=json.load(open(D+f'sub_{c}.json')); rec=s['filings']['recent']
    f=pd.DataFrame({k:rec.get(k,[]) for k in ('form','filingDate','accessionNumber','primaryDocument')})
    f=f[(f.form=='10-K')&f.filingDate.str.startswith('2023')].sort_values('filingDate')
    if f.empty: return None
    a=f.iloc[0]; return a.filingDate,a.primaryDocument,f'tenk_{c}_{a.accessionNumber.replace("-","")}.htm'
def expo(c):
    d=doc(c)
    if d is None: return dict(cik=c,ok=False,exposure=np.nan,n=0,l1=0,l7=0,doc=None)
    p=D+d[2]
    if not os.path.exists(p): return dict(cik=c,ok=False,exposure=np.nan,n=0,l1=-1,l7=-1,doc='MISSING')
    t=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',open(p,encoding='utf-8',errors='ignore').read())))
    a=sect(t,I1,S1); b=sect(t,I7,S7); ok=len(a)>=3000 and len(b)>=3000
    sent=[x for x in re.split(r'(?<=[.!?])\s+',a+' '+b) if len(x)>30] if ok else []
    return dict(cik=c,ok=ok,exposure=(sum(bool(AI.search(x)) for x in sent)/len(sent)) if sent else np.nan,n=len(sent),l1=len(a),l7=len(b),doc=d[0]+' '+d[1])
if __name__=='__main__':
    mine=pd.DataFrame([expo(c) for c in samp.cik]); mine.to_csv('myexpo.csv',index=False)
    m=rep.merge(mine,on='cik',suffixes=('_r','_m'))
    print('pass reported',rep.ok.sum(),'mine',mine.ok.sum(),'docs missing',(mine.doc=='MISSING').sum(),'no 2023 10-K',mine.doc.isna().sum())
    print('ok mismatch',(m.ok_r!=m.ok_m).sum())
    both=m[m.ok_r&m.ok_m]; print('exposure max abs diff',(both.exposure_r-both.exposure_m).abs().max(),'n_sent diff',(both.n_sent-both.n).abs().max(), 'len diffs',(both.len_i1-both.l1).abs().max(),(both.len_i7-both.l7).abs().max())
    print(m[m.ok_r!=m.ok_m][['cik','ok_r','ok_m','len_i1','l1','len_i7','l7']])
    print('median mine',mine[mine.ok].exposure.median())
