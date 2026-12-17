import re,html,glob,json,pandas as pd,numpy as np,warnings
warnings.filterwarnings('ignore')
R='<repo>/data/raw/2026-12-12/q4_filings/'
D='<repo>/data/paper4/'
ex=pd.read_csv(D+'q4_exposure.csv')
AIRE=re.compile(r"\b(artificial intelligence|AI|A\.I\.|machine learning|LLMs?|large language models?|generative|GenAI|foundation models?|ChatGPT|GPT)\b")
def text(cik,docname):
    acc=[f for f in glob.glob(R+f'tenk_{cik}_*.htm')]
    raw=open(acc[0],encoding='utf-8',errors='ignore').read()
    t=html.unescape(re.sub(r'<(script|style)[^>]*>.*?</\1>',' ',raw,flags=re.S|re.I)); t=re.sub(r'<[^>]+>',' ',t)
    return re.sub(r'\s+',' ',t.replace('\xa0',' '))
def heads(t,pat):
    return [m.start() for m in re.finditer(pat,t,flags=re.I)]
def sect(t,sp,ep):
    """take each start heading, end at the NEXT end heading after it (first one); choose longest segment with <400k; flag toc if < 3000"""
    S=heads(t,sp);E=heads(t,ep); best=(0,None,None)
    for s in S:
        e=next((x for x in E if x>s+50),None)
        if e is None: continue
        if e-s>best[0]: best=(e-s,s,e)
    return best
def sents(seg): return [x for x in re.split(r'(?<=[.!?])\s+',seg) if len(x)>30]
def mine(cik):
    t=text(cik,None)
    b=sect(t,r'item\s*1\.?\s*(?:[-–—:.]\s*)?business',r'item\s*1a\.?\s*(?:[-–—:.]\s*)?risk\s+factors')
    m=sect(t,r'item\s*7\.?\s*(?:[-–—:.]\s*)?management',r'item\s*7a\.?\s*(?:[-–—:.]\s*)?quantitative')
    segs=[t[b[1]:b[2]] if b[1] is not None else '', t[m[1]:m[2]] if m[1] is not None else '']
    ss=[x for s in segs for x in sents(s)]
    h=sum(bool(AIRE.search(x)) for x in ss)
    return dict(cik=cik,my_exp=h/len(ss) if ss else np.nan,my_n=len(ss),biz_len=b[0],mda_len=m[0],tlen=len(t))
if __name__=='__main__':
    sc=ex[ex.exposure.notna()]
    import random; random.seed(5)
    pick=list(sc.sort_values('exposure',ascending=False).head(3).cik)+random.sample(list(sc.cik),7)
    rows=[mine(c) for c in pick]
    d=pd.DataFrame(rows).merge(ex,on='cik'); print(d.to_string())
    d.to_csv('ex10.csv',index=False)
