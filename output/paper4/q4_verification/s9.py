from lib import *
import lib
D='<repo>/data/paper4/'
samp=pd.read_csv(D+'q4_sample.csv')
tot=der=negrev=dropgm=0; dq=[]; negq=[]; tot_obs=0
for c in samp.cik:
    f=facts(c)
    rtag=next((t for t in REV if len(qser(raw(f,t)))),None)
    x=raw(f,rtag); q_all=qser(x); 
    xs=x.sort_values('filed').drop_duplicates(['start','end'],keep='last')
    direct=set(xs[xs.days.between(75,105)].end)
    derived=[e for e in q_all.index if e not in direct and e>=pd.Timestamp('2023-01-01')]
    g=gm(c,'strict'); gp,rev=g
    if gp is None: continue
    gmv=(gp/rev).dropna(); gmv=gmv[(gmv.index>='2023-01-01')&(gmv.index<='2026-09-30')]
    tot_obs+=len(gmv); 
    dd=[e for e in derived if e in gmv.index]; der+=len(dd)
    negrev+=int((rev[[e for e in rev.index if e>=pd.Timestamp('2023-01-01')]]<=0).sum())
    dropgm+=int((~gmv.between(-1,1)).sum())
    for e in dd:
        if not (-1<=gmv[e]<=1): dq.append((c,e.date(),round(gmv[e],2)))
print('obs',tot_obs,'derived-Q4 obs',der,'rev<=0',negrev,'|gm|>1 dropped',dropgm); print('derived out-of-range',dq[:15],len(dq))
# restatement: compare annual first-filed vs latest for derived Q4
nd=0;big=[]
for c in samp.cik:
    f=facts(c)
    for t in ['GrossProfit']+REV:
        x=raw(f,t)
        if x is None: continue
        a=x[x.days.between(350,380)&(x.end>='2023-01-01')]
        for e,g in a.groupby('end'):
            v=g.sort_values('filed').val
            if v.nunique()>1 and abs(v.iloc[-1]/v.iloc[0]-1)>0.02: big.append((c,t,e.date(),v.iloc[0],v.iloc[-1]))
print('annual values restated >2%:',len(big)); print(big[:10])
# alt: derive with first-filed values
def alt_gm(c):
    f=facts(c)
    def S(tags):
        for t in tags:
            s=qser(raw(f,t),restated='first')
            if len(s): return s
        return pd.Series(dtype=float)
    r=S(REV); g=S(['GrossProfit']); 
    if len(g)==0:
        cg=S(COGS); g=r-cg if len(cg) else g
    return (g/r).dropna()
diffs=[]
for c in samp.cik:
    a=alt_gm(c); gp,rev=gm(c,'strict')
    if gp is None or not len(a): continue
    b=(gp/rev).dropna(); j=pd.concat([a,b],axis=1,keys=['a','b']).dropna(); j=j[j.index>='2023-01-01']
    d=(j.a-j.b).abs(); diffs+= [(c,i.date(),v) for i,v in d.items() if v>0.01]
print('GM obs differing >1pp between first-filed vs latest-filed vintages:',len(diffs)); print(diffs[:10])
