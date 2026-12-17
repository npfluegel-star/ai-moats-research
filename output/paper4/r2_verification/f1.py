import json,glob,os,re,pandas as pd,numpy as np
D='<repo>/data/raw/2026-12-12/q4_filings/'
REV=["Revenues","RevenueFromContractWithCustomerExcludingAssessedTax","RevenueFromContractWithCustomerIncludingAssessedTax","SalesRevenueNet"]
COG=["CostOfRevenue","CostOfGoodsAndServicesSold","CostOfServices"]
def facts(c):
    p=D+f'facts_{c}.json'
    if not os.path.exists(p): return None
    return json.load(open(p)).get('facts',{})
def qtr(f,tag):
    u=f.get('us-gaap',{}).get(tag,{}).get('units',{}).get('USD',[])
    rows=[(r['start'],r['end'],r['val'],r.get('filed','')) for r in u if r.get('start') and r.get('end')]
    if not rows: return None
    x=pd.DataFrame(rows,columns=['s','e','v','fl']); x['s']=pd.to_datetime(x.s); x['e']=pd.to_datetime(x.e)
    x['n']=(x.e-x.s).dt.days
    x=x.sort_values('fl',kind='stable').drop_duplicates(['s','e'],keep='last')
    q=x[(x.n>=80)&(x.n<=100)].set_index('e').v; q=q[~q.index.duplicated(keep='last')].copy()
    for r in x[(x.n>=350)&(x.n<=380)].itertuples():
        ins=q[(q.index>r.s)&(q.index<r.e-pd.Timedelta(days=20))]
        if len(ins)==3 and r.e not in q.index: q.loc[r.e]=r.v-ins.sum()
    return q.sort_index() if len(q) else None
def union(f,tags):
    o=None
    for t in tags:
        q=qtr(f,t)
        if q is None: continue
        o=q if o is None else o.combine_first(q)
    return o
def gmparts(c):
    f=facts(c)
    if f is None: return None
    rev=union(f,REV)
    if rev is None: return None
    gp=qtr(f,'GrossProfit'); cg=union(f,COG)
    alt=None if cg is None else rev-cg
    if gp is None: gp=alt
    elif alt is not None: gp=gp.combine_first(alt)
    if gp is None: return None
    return gp,rev
def maxrun(idx):
    idx=sorted(i for i in idx if pd.Timestamp('2023-01-01')<=i<=pd.Timestamp('2026-09-30'))
    if not idx: return 0
    b=r=1
    for a,c in zip(idx,idx[1:]):
        r=r+1 if (c-a).days<=100 else 1; b=max(b,r)
    return b
if __name__=='__main__':
    rows=[];missing=0
    for p in sorted(glob.glob(D+'sub_*.json')):
        s=json.load(open(p)); sic=str(s.get('sic') or '')
        if sic.isdigit() and 7370<=int(sic)<=7379:
            c=int(os.path.basename(p)[4:-5]); g=gmparts(c)
            if facts(c) is None: missing+=1
            n=0 if g is None else maxrun(set(g[0].dropna().index)&set(g[1].dropna().index))
            rows.append((c,s.get('name'),int(sic),n))
    d=pd.DataFrame(rows,columns=['cik','name','sic','n']); print(len(d),'SIC filers; facts missing',missing)
    mine=set(d[d.n>=8].cik); print('mine',len(mine))
    rep=pd.read_csv('<repo>/data/paper4/q4f_sample.csv'); R=set(rep.cik)
    print('reported',len(R),'only mine',sorted(mine-R),'only rep',sorted(R-mine))
    m=d.merge(rep,on='cik'); print('max_consec mismatches',(m.n!=m.max_consec_q).sum())
    d.to_csv('mysample_all.csv',index=False)
