from panel import *
samp=pd.read_csv(D+'q4_sample.csv'); expo=pd.read_csv(D+'q4_exposure.csv')
def go(label,**k):
    p=build(samp.cik,expo,**k); r1=fit(p,'xh'); r2=fit(p,'xc')
    print(label,p.shape[0],p.cik.nunique(),'| high c %.4f se %.4f p %.3f | cont c %.4f se %.4f p %.3f'%(r1['c'],r1['se'],r1['p_wild'],r2['c'],r2['se'],r2['p_wild']))
    return p
p=go('strict',mode='strict')
p.to_pickle('p_strict.pkl')
go('first',mode='first')
go('strict,fiscal-midpoint map',mode='strict',qmap='mid')
go('strict price x10',mode='strict',scale=10)
