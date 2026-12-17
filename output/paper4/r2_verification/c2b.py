import pandas as pd, numpy as np, re, random
R='<repo>/data/raw/2026-12-10/'
d=pd.read_pickle('or.pkl')
mm=pd.read_csv(R+'benchmark_data/model_metadata.csv'); print(mm.shape, mm.model_version.notna().sum(), mm.date.notna().sum())
mm=mm.dropna(subset=['model_version']); mm['dt']=pd.to_datetime(mm.date,errors='coerce')
print(mm.model_version.duplicated().sum(), mm.model_version.str.lower().duplicated().sum())
mdl={}
for v,t in zip(mm.model_version.str.lower(),mm.dt): mdl.setdefault(v,t)
def rel_rep(s):
    m=re.search(r'(20\d{6})$',s)
    if m: return pd.to_datetime(m.group(1),format='%Y%m%d',errors='coerce'),'suffix'
    t=mdl.get(s.split('/')[-1].lower(),pd.NaT); return t,('meta' if pd.notna(t) else 'none')
def rel_fix(s):
    m=re.search(r'(20\d{6})(?::\w+)?$',s)
    if m: return pd.to_datetime(m.group(1),format='%Y%m%d',errors='coerce'),'suffix'
    t=mdl.get(s.split('/')[-1].lower(),pd.NaT); return t,('meta' if pd.notna(t) else 'none')
sl=pd.Series(d.model_permaslug.unique())
A=sl.map(rel_rep); B=sl.map(rel_fix)
src=pd.DataFrame({'s':sl,'ra':[a[0] for a in A],'sa':[a[1] for a in A],'rb':[b[0] for b in B],'sb':[b[1] for b in B]})
print(src.sa.value_counts().to_dict(), src.sb.value_counts().to_dict())
print(src[src.sa=='meta'])
print(src[src.sa=='none'].s.tolist())
def metrics(col):
    dd=d.merge(src[['s',col]],left_on='model_permaslug',right_on='s'); dd['lab']=dd.model_permaslug.str.split('/').str[0]
    cov=[];rec=[];hh=[];tn=[];prev=None
    for t,x in dd.groupby('date'):
        k=x.dropna(subset=[col]); cov.append(k.total_tokens.sum()/x.total_tokens.sum())
        age=(t-k[col]).dt.days; rec.append(k[age.between(0,90)].total_tokens.sum()/k.total_tokens.sum())
        sh=x.groupby('lab').total_tokens.sum()/x.total_tokens.sum(); hh.append((sh**2).sum())
        top=set(x.sort_values('total_tokens',ascending=False).model_permaslug.head(10))
        if prev is not None: tn.append(len(top-prev)/10)
        prev=top
    # rec among all tokens (unknown treated as not recent)
    return np.mean(cov),np.mean(rec),np.min(rec),np.max(rec),np.mean(hh),np.mean(tn)
print('reported rule',metrics('ra')); print('fix :free',metrics('rb'))
# negative ages (release after date)?
dd=d.merge(src[['s','ra','rb']],left_on='model_permaslug',right_on='s'); dd['age']=(dd.date-dd.rb).dt.days
print('neg age rows',(dd.age<0).sum(), dd[dd.age<0].total_tokens.sum()/dd.total_tokens.sum())
print(dd[dd.age<0][['date','model_permaslug','rb']].drop_duplicates('model_permaslug').head(10))
print('ancient (>1y) token share', dd[dd.age>365].total_tokens.sum()/dd.total_tokens.sum(), dd[dd.age>365].model_permaslug.unique()[:10])
# rec share of all tokens (unknown=not recent)
import sys
# random 15 slugs
random.seed(5); pick=random.sample(list(sl),15)
for s in pick: print(s, src[src.s==s][['ra','sa','rb','sb']].values.tolist()[0])
# top-token unknown
u=dd[dd.ra.isna()].groupby('model_permaslug').total_tokens.sum().sort_values(ascending=False)/dd.total_tokens.sum(); print(u.head(12))
# the one dup w/ differing tokens
raw=pd.concat([pd.read_csv(f) for f in sorted(__import__('glob').glob(R+'openrouter/rankings-daily_*.csv'))])
g=raw.groupby(['date','model_permaslug']).total_tokens.agg(['nunique','min','max','size']); print(g[g['nunique']>1])
