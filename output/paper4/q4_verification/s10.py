from lib import *
D='<repo>/data/paper4/'
samp=pd.read_csv(D+'q4_sample.csv'); bad=[];
nrev=0
for c in samp.cik:
    gp,rev=gm(c,'strict')
    if gp is None: continue
    j=pd.concat([gp,rev],axis=1,keys=['gp','rev']).dropna(); j=j[(j.index>='2023-01-01')&(j.index<='2026-09-30')]
    j['gm']=j.gp/j.rev
    k=j[(j.rev<=0)]
    nrev+=len(k)
    for i,r in k.iterrows(): bad.append((c,i.date(),r.gp,r.rev,round(r.gm,2) if np.isfinite(r.gm) else r.gm))
print('obs rev<=0:',nrev); 
kept=[b for b in bad if np.isfinite(b[4]) and -1<=b[4]<=1]; print('retained in panel (|gm|<=1):',len(kept),kept[:10])
print(bad[:5])
