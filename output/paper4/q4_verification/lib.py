import json,pandas as pd,numpy as np
R='<repo>/data/raw/2026-12-12/q4_filings/'
REV=["Revenues","RevenueFromContractWithCustomerExcludingAssessedTax","RevenueFromContractWithCustomerIncludingAssessedTax","SalesRevenueNet"]
COGS=["CostOfRevenue","CostOfGoodsAndServicesSold","CostOfServices"]
def facts(c): return json.load(open(R+f'facts_{c}.json'))['facts'].get('us-gaap',{})
def raw(f,tag):
    u=f.get(tag,{}).get('units',{}).get('USD',[])
    if not u: return None
    x=pd.DataFrame(u)
    if 'start' not in x: return None
    x=x[x.start.notna()].copy()
    x['start']=pd.to_datetime(x.start);x['end']=pd.to_datetime(x.end);x['days']=(x.end-x.start).dt.days
    x['filed']=pd.to_datetime(x.filed)
    return x
def qser(x, restated='latest'):
    """quarterly series incl derived Q4. returns Series indexed by end."""
    if x is None or x.empty: return pd.Series(dtype=float)
    x=x.sort_values('filed')
    keep='last' if restated=='latest' else 'first'
    x=x.drop_duplicates(['start','end'],keep=keep)
    q=x[x.days.between(75,105)].drop_duplicates('end',keep=keep).set_index('end').val.astype(float)
    out=q.copy()
    for _,a in x[x.days.between(350,380)].iterrows():
        if a.end in out.index: continue
        ins=q[(q.index>a.start+pd.Timedelta(days=30))&(q.index<a.end-pd.Timedelta(days=30))]
        if len(ins)==3: out.loc[a.end]=a.val-ins.sum()
    return out.sort_index()
def merged(f,tags):
    """first tag with data, as the study; and union variant"""
    s=[qser(raw(f,t)) for t in tags]
    first=next((v for v in s if len(v)),pd.Series(dtype=float))
    uni=pd.Series(dtype=float)
    for v in s: uni=uni.combine_first(v)
    return first,uni
def maxrun(idx,lo='2023-01-01',hi='2026-09-30'):
    idx=sorted(i for i in idx if pd.Timestamp(lo)<=i<=pd.Timestamp(hi))
    if not idx: return 0
    b=r=1
    for a,c in zip(idx,idx[1:]):
        r=r+1 if (c-a).days<=100 else 1; b=max(b,r)
    return b
def gm(c,mode='first'):
    f=facts(c)
    rf,ru=merged(f,REV); cf,cu=merged(f,COGS); gf,gu=merged(f,['GrossProfit'])
    rev,cg,gp=(rf,cf,gf) if mode=='first' else (ru,cu,gu)
    if len(gp)==0 and len(cg): gp=rev-cg
    elif len(gp) and len(cg): gp=gp.combine_first(rev-cg)
    return gp,rev
_gm_old=gm
def gm(c,mode='first'):
    if mode!='strict': return _gm_old(c,mode)
    f=facts(c); rf,_=merged(f,REV); cf,_=merged(f,COGS); gf,_=merged(f,['GrossProfit'])
    if len(rf)==0: return None,None
    gp=gf if len(gf) else (rf-cf if len(cf) else None)
    return gp,rf
