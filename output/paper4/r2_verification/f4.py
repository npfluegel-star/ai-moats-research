import pandas as pd,numpy as np,statsmodels.formula.api as smf,sys
from f1 import *
R='<repo>/'
def price_index():
    t=pd.read_csv(R+'data/paper3/q4b_tier_panel.csv',parse_dates=['month'])
    m=smf.ols('lp ~ C(tier) + C(ms)',t.assign(ms=t.month.dt.strftime('%Y-%m-%d'))).fit()
    eff={pd.Timestamp(k.split('[T.')[1].rstrip(']')):v for k,v in m.params.items() if k.startswith('C(ms)')}
    eff[t.month.min()]=0.0
    s=pd.Series(eff).sort_index(); return s.groupby(s.index.to_period('Q')).mean(), t
def panel(expo):
    samp=pd.read_csv(R+'data/paper4/q4f_sample.csv'); lp,_=price_index(); rows=[]
    for c in samp.cik:
        g=gmparts(c)
        if g is None: continue
        gm=(g[0]/g[1]).dropna(); gm=gm[(gm.index>='2023-01-01')&(gm.index<='2026-09-30')&(gm>=-1)&(gm<=1)]
        d=pd.DataFrame({'end':gm.index,'gm':gm.values}).sort_values('end').reset_index(drop=True)
        d['q']=(d.end-pd.Timedelta(days=45)).dt.to_period('Q'); d['lp']=d.q.map(lp)
        gap=d.end.diff().dt.days>100
        d['dgm']=d.gm.diff(); d['dlp']=d.lp.diff(); d.loc[gap,['dgm','dlp']]=np.nan
        d['cik']=c; rows.append(d)
    p=pd.concat(rows).dropna(subset=['dgm','dlp'])
    e=expo[expo.ok & expo.exposure.notna()][['cik','exposure']]
    p=p.merge(e,on='cik'); 
    lo,hi=p.dgm.quantile([.01,.99]); p['dgm']=p.dgm.clip(lo,hi)
    med=e[e.cik.isin(p.cik)].exposure.median()
    p['hi']=(p.exposure>med).astype(float); p['xh']=p.hi*p.dlp
    rk=p.groupby('cik').exposure.first().rank(pct=True); p['xr']=p.cik.map(rk)*p.dlp
    p['qs']=p.q.astype(str); return p,med
def wild(p,x,B=1999,seed=1):
    f=f'dgm ~ C(cik) + C(qs) + {x}'; codes=pd.factorize(p.cik)[0]
    m=smf.ols(f,p).fit(cov_type='cluster',cov_kwds={'groups':codes}); t0=m.params[x]/m.bse[x]
    r0=smf.ols(f'dgm ~ C(cik) + C(qs)',p).fit(); rng=np.random.default_rng(seed); G=codes.max()+1; tb=[]
    for _ in range(B):
        w=rng.choice([-1.,1.],G)[codes]
        mb=smf.ols(f,p.assign(dgm=r0.fittedvalues+r0.resid*w)).fit(cov_type='cluster',cov_kwds={'groups':codes}); tb.append(mb.params[x]/mb.bse[x])
    return dict(c=m.params[x],se=m.bse[x],pcl=m.pvalues[x],pwild=(np.abs(tb)>=abs(t0)).mean(),n=len(p),firms=p.cik.nunique())
if __name__=='__main__':
    expo=pd.read_csv('myexpo.csv'); p,med=panel(expo); print('median',med)
    print(wild(p,'xh')); print(wild(p,'xr'))
    p.to_pickle('panel.pkl')
    # row-shuffle: permute exposure labels across firms (firm-level), 500 draws
    rng=np.random.default_rng(3); firms=p.cik.unique(); h=p.groupby('cik').hi.first(); dr=[]
    for _ in range(500):
        pm=dict(zip(firms,rng.permutation(h.reindex(firms).values)))
        dr.append(smf.ols('dgm ~ C(cik) + C(qs) + xh',p.assign(xh=p.cik.map(pm)*p.dlp)).fit().params['xh'])
    dr=np.array(dr); c=smf.ols('dgm ~ C(cik)+C(qs)+xh',p).fit().params['xh']
    print('shuffle sd',dr.std(),'pct below c',(dr<c).mean()*100,'two-sided',(abs(dr)>=abs(c)).mean())
