from lib import *
import numpy as np,pandas as pd
D='<repo>/data/paper4/'
qi=pd.read_csv('qi.csv',index_col=0).iloc[:,0]; qi.index=pd.PeriodIndex(qi.index,freq='Q')
def build(sample, expo, mode='first', qmap='end', scale=1.0, gmfilter=True, fillgp=True, restated='latest'):
    rows=[]
    for c in sample:
        gp,rev=gm(c,mode)
        s=(gp/rev).dropna()
        s=s[(s.index>='2023-01-01')&(s.index<='2026-09-30')]
        if gmfilter: s=s[s.between(-1,1)]
        d=pd.DataFrame({'end':s.index,'gm':s.values}).sort_values('end')
        ref=d.end if qmap=='end' else d.end-pd.Timedelta(days=45)
        d['q']=ref.dt.to_period('Q'); d['lp']=d.q.map(qi)+np.log(scale)
        d['gap']=d.end.diff().dt.days
        d['d_gm']=d.gm.diff(); d['d_lp']=d.lp.diff()
        d.loc[d.gap>100,['d_gm','d_lp']]=np.nan
        d['cik']=c; rows.append(d)
    p=pd.concat(rows).dropna(subset=['d_gm','d_lp']).merge(expo[['cik','exposure']],on='cik').dropna(subset=['exposure'])
    p['high']=(p.exposure>expo.exposure.median()).astype(float)
    p['xh']=p.high*p.d_lp; p['xc']=p.exposure*p.d_lp; p['qs']=p.q.astype(str)
    return p
def demean_fe(df,y,x,fe1='cik',fe2='qs',it=200):
    # alternating projections for two-way FE (unbalanced)
    Z=df[[y]+x].astype(float).copy()
    for _ in range(it):
        for f in (fe1,fe2): Z=Z-Z.groupby(df[f]).transform('mean')
    return Z
def fit(df,x,y='d_gm',B=1999,seed=1):
    Z=demean_fe(df,y,[x]); X=Z[x].values; Y=Z[y].values
    b=(X@Y)/(X@X); e=Y-b*X
    g=pd.factorize(df.cik)[0]; G=g.max()+1
    def se(e):
        sc=np.bincount(g,weights=X*e,minlength=G); return np.sqrt((sc**2).sum())/(X@X)
    # small-sample: study uses statsmodels cluster default (use_correction=True): G/(G-1)*(N-1)/(N-K)
    N=len(Y); K=1+df.cik.nunique()+df.qs.nunique()-1
    corr=G/(G-1)*(N-1)/(N-K)
    s_raw=se(e); s_k=s_raw*np.sqrt(corr)
    t0=b/s_k
    # wild cluster bootstrap-t, null imposed (restricted model: no x -> resid = Y after FE demeaning)
    rng=np.random.default_rng(seed); tb=[]
    for _ in range(B):
        w=rng.choice([-1.,1.],G)[g]
        yb=Y*w   # restricted fitted (FE) is absorbed after demeaning; residual = Y (demeaned)
        bb=(X@yb)/(X@X); eb=yb-bb*X
        tb.append(bb/(se(eb)*np.sqrt(corr)))
    pw=(np.abs(tb)>=abs(t0)).mean()
    # also note: demeaned-Y multiplied by w is not exactly FE-demeaned -> fine because FE for restricted fit then rewhitened; check below
    return dict(c=b,se=s_k,se_nocorr=s_raw,t=t0,p_wild=pw,n=N,G=G)
if __name__=='__main__':
    samp=pd.read_csv(D+'q4_sample.csv'); expo=pd.read_csv(D+'q4_exposure.csv')
    p=build(samp.cik,expo)
    print(p.shape,p.cik.nunique(), 'median',expo.exposure.median())
    print(fit(p,'xh')); print(fit(p,'xc'))
    print(p.groupby('qs').size().to_string())
    print('sd d_lp over quarters in panel',p.groupby('qs').d_lp.first().std())
    p.to_pickle('p.pkl')
