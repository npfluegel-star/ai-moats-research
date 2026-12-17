from panel import *
samp=pd.read_csv(D+'q4_sample.csv'); expo=pd.read_csv(D+'q4_exposure.csv')
print(expo.exposure.describe(), expo.exposure.notna().sum())
print(expo.sort_values('exposure',ascending=False).head(8))
pe=build(samp.cik,expo,mode='strict'); pm=build(samp.cik,expo,mode='strict',qmap='mid')
# which firms differ in quarter mapping
ne=pe.groupby('cik').q.apply(list); 
cal=pd.read_csv(D+'q4_sample.csv')
x=pd.concat([pe[['cik','end','q']].rename(columns={'q':'qe'}),],axis=1)
m=pe[['cik','end','q']].merge(pm[['cik','end','q']],on=['cik','end'],how='outer',suffixes=('_e','_m'))
mis=m[m.q_e!=m.q_m]; print('obs mapped to different quarter',len(mis),'firms',mis.cik.nunique())
def go(p,label):
    r=fit(p,'xh',B=499);r2=fit(p,'xc',B=499); print(label,len(p),'high %.4f p %.2f | cont %.4f se %.3f p %.3f'%(r['c'],r['p_wild'],r2['c'],r2['se'],r2['p_wild']))
go(pe,'end-map'); go(pm,'mid-map')
# winsorize
for lab,p in (('end',pe),('mid',pm)):
    q=p.copy(); lo,hi=q.d_gm.quantile([.01,.99]); q['d_gm']=q.d_gm.clip(lo,hi); go(q,lab+' winsor1%')
    q=p[p.cik!=748268]; go(q,lab+' drop748268')
    q=p[p.d_gm.abs()<0.5]; go(q,lab+' |dGM|<.5')
# leave-out influence on mid cont: drop firms with misaligned FY
mf=set(mis.cik); go(pm[~pm.cik.isin(mf)],'mid, calendar-aligned firms only'); go(pe[~pe.cik.isin(mf)],'end, calendar-aligned firms only')
go(pe[pe.cik.isin(mf)],'end, misaligned firms only'); go(pm[pm.cik.isin(mf)],'mid, misaligned firms only')
print('misaligned firms',len(mf))
