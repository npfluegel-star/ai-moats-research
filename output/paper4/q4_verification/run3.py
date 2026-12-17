from panel import *
samp=pd.read_csv(D+'q4_sample.csv'); ex=pd.read_csv('exall.csv')
def go(label,e,**k):
    p=build(samp.cik,e,mode='strict',**k); r=fit(p,'xh',B=1999);r2=fit(p,'xc',B=1999)
    print(label,len(p),p.cik.nunique(),'| high c %.4f se %.4f p_wild %.3f | cont c %.4f se %.3f p %.3f'%(r['c'],r['se'],r['p_wild'],r2['c'],r2['se'],r2['p_wild']))
e0=ex[['cik','exposure']]
go('study exposure',e0)
e1=ex[['cik','my_exp']].rename(columns={'my_exp':'exposure'}); go('my exposure all 173',e1)
ok=ex[(ex.biz_len>=3000)&(ex.mda_len>=3000)]
go('my exposure clean 153',ok[['cik','my_exp']].rename(columns={'my_exp':'exposure'}))
go('study exposure, same 153',ok[['cik','exposure']])
