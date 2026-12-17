import pandas as pd,numpy as np
p=pd.read_pickle('p_strict.pkl')
print(p[p.qs=='2023Q3'][['cik','end','gm','d_gm','d_lp','gap']])
print('d_lp==0 obs',(p.d_lp==0).sum()); print(p[p.d_lp==0][['cik','end','q','gap']].head(20))
dup=p.groupby(['cik','q']).size(); print('firm-calq duplicates',(dup>1).sum()); print(dup[dup>1].head())
print('gap dist',p.gap.describe()); print((p.gap<75).sum(),(p.gap>105).sum())
print('d_gm extremes',p.d_gm.describe()); print(p.loc[p.d_gm.abs()>0.5,['cik','end','gm','d_gm']])
