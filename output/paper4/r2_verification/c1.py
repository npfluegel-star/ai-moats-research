import pandas as pd, numpy as np
R='<repo>/data/raw/'
F=R+'2026-12-12/fred/RAMPAI%s.csv'
s={}
for k in ['ALL','ANTHROPIC','OPENAI','XAI']:
    x=pd.read_csv(F%k); s[k]=pd.Series(x.iloc[:,1].values,index=pd.to_datetime(x.iloc[:,0]))
d=pd.DataFrame(s); print(len(d), d.isna().sum().to_dict(), d.index[0],d.index[-1])
d=d.dropna()
ov=d.ANTHROPIC+d.OPENAI-d.ALL
print(d.iloc[-1].to_dict(), ov.iloc[-1], ov.iloc[-1]/d.ALL.iloc[-1], ov.iloc[-1]/d.ANTHROPIC.iloc[-1])
# trend by manual OLS + HAC(3) Bartlett
t=np.array([(i-d.index[0]).days/365.25 for i in d.index]); X=np.c_[np.ones(len(t)),t]; y=ov.values
b=np.linalg.solve(X.T@X,X.T@y); u=y-X@b; n=len(y)
S=(X*u[:,None]).T@(X*u[:,None])
for l in (1,2,3):
    w=1-l/4; G=(X[l:]*u[l:,None]).T@(X[:-l]*u[:-l,None]); S+=w*(G+G.T)
Xi=np.linalg.inv(X.T@X); V=Xi@S@Xi; print('trend',b[1],np.sqrt(V[1,1]))
# events
e=pd.read_csv(R+'2026-12-10/benchmark_data/epoch_capabilities_index/eci_scores.csv')
e['date']=pd.to_datetime(e.date,errors='coerce'); e=e.dropna(subset=['date','eci']).sort_values(['date','eci'])
print(len(e), e.Organization.value_counts().head(8).to_dict())
def lab(o):
    o=str(o)
    return 'ANTHROPIC' if 'Anthropic' in o else 'OPENAI' if 'OpenAI' in o else 'XAI' if 'xAI' in o else 'OTHER'
# record frontier path
best=-1;hold=None;path=[];
for _,r in e.iterrows():
    if r.eci>best:
        best=r.eci; L=lab(r.Organization); path.append((r.date.date(),r.Model,r.Organization,r.eci,L)); 
for p in path: print(p)
# events
ev=[];prev=None
for p in path:
    if p[4]!='OTHER' and p[4]!=prev: ev.append((p[4],pd.Timestamp(p[0]).to_period('M').to_timestamp()))
    prev=p[4]
print(len(ev))
lo=d.index[0];hi=d.index[-1]-pd.DateOffset(months=2)
ev2=[x for x in ev if lo<=x[1]<=hi]; print(ev2)
# alt: strict streak: only count lab taking from a different lab (same) vs lab taking frontier for first time ever
# alt tie handling: same-date models sorted by name vs eci
ch={L:(d[L].shift(-2)-d[L].shift(1)) for L in ['ANTHROPIC','OPENAI','XAI']}
base={L:ch[L].mean() for L in ch}
obs=np.mean([ch[L][m]-base[L] for L,m in ev2]); print('obs',obs)
rng=np.random.default_rng(1); valid=[x for x in d.index if pd.notna(ch['ANTHROPIC'][x])]; print(len(valid))
nl=[]
for _ in range(20000):
    ms=rng.choice(valid,len(ev2)); nl.append(np.mean([ch[L][m]-base[L] for (L,_),m in zip(ev2,ms)]))
nl=np.array(nl); print('p>=',(nl>=obs).mean(),'two-sided',(abs(nl)>=abs(obs)).mean(), 'null sd',nl.std())
# per-event
for L,m in ev2: print(L,m.date(),ch[L][m]-base[L], 'base',base[L])
# alt: [0,+2] = v(t+2)-v(t)
ch2={L:(d[L].shift(-2)-d[L]) for L in ['ANTHROPIC','OPENAI','XAI']}
b2={L:ch2[L].mean() for L in ch2}
o2=np.mean([ch2[L][m]-b2[L] for L,m in ev2]); print('alt 2mo change',o2)
# alt: events defined as own-lab first-ever or per different holder incl. OTHER-> counted (reported) vs only-lab-to-lab
print('--- sensitivity: drop the two re-takes after Google (2025-04, 2025-12)')
ev3=[x for x in ev2 if x[1] not in (pd.Timestamp('2025-04-01'),pd.Timestamp('2025-12-01'))]
obs3=np.mean([ch[L][m]-base[L] for L,m in ev3]); 
nl=[]
for _ in range(20000):
    ms=rng.choice(valid,len(ev3)); nl.append(np.mean([ch[L][m]-base[L] for (L,_),m in zip(ev3,ms)]))
print(len(ev3),obs3,(np.array(nl)>=obs3).mean())
