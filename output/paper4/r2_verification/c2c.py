import pandas as pd, numpy as np
d=pd.read_pickle('or.pkl'); d['lab']=d.model_permaslug.str.split('/').str[0]
print(d[d.model_permaslug=='other']['rank'].describe()[['min','max']].to_dict(), d.groupby('date')['rank'].max().unique())
x=d[d.model_permaslug!='other']; h=[];tn=[];prev=None
for t,g in x.groupby('date'):
    s=g.groupby('lab').total_tokens.sum()/g.total_tokens.sum(); h.append((s**2).sum())
    top=set(g.nlargest(10,'total_tokens').model_permaslug)
    if prev: tn.append(len(top-prev)/10)
    prev=top
print(np.mean(h),np.mean(tn))
# turnover with rank column
prev=None;tn=[]
for t,g in d.groupby('date'):
    top=set(g[g['rank']<=10].model_permaslug)
    if prev: tn.append(len(top-prev)/10)
    prev=top
print(np.mean(tn))
