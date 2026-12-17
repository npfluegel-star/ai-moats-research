import pandas as pd, numpy as np, glob, re
R='<repo>/data/raw/2026-12-10/'
fs=sorted(glob.glob(R+'openrouter/rankings-daily_*.csv'))
raw=pd.concat([pd.read_csv(f).assign(f=f[-14:-4]) for f in fs]); print(len(raw))
raw['date']=pd.to_datetime(raw.date)
print(raw.groupby('f').date.agg(['min','max','nunique','size']))
dup=raw.duplicated(['date','model_permaslug'],keep=False); print('dups',dup.sum(), raw[dup].groupby('f').size().to_dict())
if dup.sum():
    g=raw[dup].groupby(['date','model_permaslug']).total_tokens.nunique(); print('dup w/ differing tokens',(g>1).sum())
d=raw.drop_duplicates(['date','model_permaslug'])
print(d.groupby('date').size().describe(), d.date.nunique(), (d.date.max()-d.date.min()).days+1)
# per-day share sum
ss=d.groupby('date').share_of_daily_tokens.sum(); print('share sum',ss.describe()[['min','mean','max']].to_dict())
# are shares relative to full market? total implied
d['tot']=d.total_tokens/d.share_of_daily_tokens
print(d.groupby('date').tot.agg(lambda x:x.max()/x.min()).max())
# slug types
sl=d.model_permaslug.unique(); print(len(sl))
print('suffix date', sum(bool(re.search(r'20\d{6}$',s)) for s in sl), 'suffix date then :free', sum(bool(re.search(r'20\d{6}:\w+$',s)) for s in sl), 'any 8digits',sum(bool(re.search(r'20\d{6}',s)) for s in sl))
print([s for s in sl if not re.search(r'20\d{6}',s)][:60])
print([s for s in sl if re.search(r'20\d{6}:',s)][:10])
d.to_pickle('or.pkl')
