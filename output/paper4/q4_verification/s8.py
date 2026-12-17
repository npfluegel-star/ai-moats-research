from panel import *
samp=pd.read_csv(D+'q4_sample.csv'); expo=pd.read_csv(D+'q4_exposure.csv')
pe=build(samp.cik,expo,mode='strict'); pm=build(samp.cik,expo,mode='strict',qmap='mid')
def go(p,label):
    r=fit(p,'xh',B=999);r2=fit(p,'xc',B=999); print(label,len(p),'high %.4f se %.4f p %.2f | cont %.4f se %.3f p %.3f'%(r['c'],r['se'],r['p_wild'],r2['c'],r2['se'],r2['p_wild']))
for lab,p in (('end',pe),('mid',pm)):
    go(p[p.cik!=1577526],lab+' drop C3.ai')
    q=p.copy(); q['xc']=q.exposure.rank(pct=True)*q.d_lp; go(q,lab+' rank-exposure')
# metamorphic: shuffle rows
sh=pe.sample(frac=1,random_state=3).reset_index(drop=True)
a=fit(pe,'xh',B=199);b=fit(sh,'xh',B=199);print('shuffle',a['c'],b['c'],a['se'],b['se'])
# price x10 already; also additive shift
pe2=pe.copy(); pe2['d_lp']=pe2.d_lp; print('x10 no effect on d_lp by construction (diff of log). ok')
# +/- exposure median ties
print('exposure==0 firms',(expo.exposure==0).sum(),'median',expo.exposure.median(), 'high count',(expo.exposure>expo.exposure.median()).sum(),(expo.exposure>=expo.exposure.median()).sum())
