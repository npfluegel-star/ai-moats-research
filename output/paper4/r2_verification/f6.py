import pandas as pd,numpy as np,statsmodels.formula.api as smf
from f4 import panel,wild
e=pd.read_csv('myexpo_alt.csv'); p,med=panel(e); print('alt',p.cik.nunique(),len(p),med)
print(wild(p,'xh',B=499)); 
p0=pd.read_pickle('panel.pkl')
# quarter-level inference: two-way / cluster on quarter, and number of distinct d_lp values
print('distinct dlp quarters',p0.qs.nunique(), p0.groupby('qs').dlp.first().round(3).to_dict())
m=smf.ols('dgm ~ C(cik)+C(qs)+xh',p0).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(p0.qs)[0]}); print('cluster by quarter',m.params['xh'],m.bse['xh'],m.pvalues['xh'])
