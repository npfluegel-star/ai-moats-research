import json,pandas as pd
from lib import *
cand=json.load(open('cand.json'))
rows=[]
for c in cand:
    r={'cik':c}
    for m in ('first','union'):
        gp,rev=gm(c,m); r['n_'+m]=maxrun(set(gp.dropna().index)&set(rev.dropna().index))
    rows.append(r)
d=pd.DataFrame(rows)
st=pd.read_csv('<repo>/data/paper4/q4_sample.csv')
d=d.merge(st[['cik','max_consec_q']],on='cik',how='left')
for m in ('first','union'):
    mine=set(d[d['n_'+m]>=8].cik); S=set(st.cik)
    print(m,'mine',len(mine),'study',len(S),'only mine',sorted(mine-S),'only study',sorted(S-mine))
print((d.n_first==d.max_consec_q).mean(), d[(d.max_consec_q.notna())&(d.n_first!=d.max_consec_q)])
d.to_csv('s2.csv',index=False)
