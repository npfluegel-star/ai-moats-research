from ex import *
import bisect
def pair(t,sp,ep):
    S=heads(t,sp);E=heads(t,ep);best=(0,None,None)
    for e in E:
        i=bisect.bisect_left(S,e)-1
        if i<0: continue
        s=S[i]
        if e-s>best[0]: best=(e-s,s,e)
    return best
SP1=r'item\s*1\s*[.:\-–—]?\s*(?:description\s+of\s+)?(?:the\s+)?business'; EP1=r'item\s*1a\s*[.:\-–—]?\s*risk\s+factors'
SP7=r"item\s*7\s*[.:\-–—]?\s*management"; EP7=r'item\s*7a\s*[.:\-–—]?\s*quantitative'
def mine2(cik):
    t=text(cik,None); b=pair(t,SP1,EP1); m=pair(t,SP7,EP7)
    segs=[t[b[1]:b[2]] if b[1] is not None else '', t[m[1]:m[2]] if m[1] is not None else '']
    ss=[x for s in segs for x in sents(s)]
    h=sum(bool(AIRE.search(x)) for x in ss)
    return dict(cik=cik,my_exp=h/len(ss) if ss else np.nan,my_n=len(ss),biz_len=b[0],mda_len=m[0],tlen=len(t))
if __name__=='__main__':
    sc=ex[ex.exposure.notna()]
    d=pd.DataFrame([mine2(c) for c in sc.cik]).merge(ex,on='cik')
    d.to_csv('exall.csv',index=False)
    d['fail']=(d.biz_len<3000)|(d.mda_len<3000)
    print('both sections found (>=3000 chars):',(~d.fail).sum(),'of',len(d),'; biz<3000',(d.biz_len<3000).sum(),'mda<3000',(d.mda_len<3000).sum())
    print('study n_sent / my_n median ratio',(d.n_sent/d.my_n.replace(0,np.nan)).median(), 'share with study n_sent > 1.5x mine',((d.n_sent>1.5*d.my_n)).mean())
    ok=d[~d.fail]; print('corr all',d[['exposure','my_exp']].corr().iloc[0,1],'spearman',d[['exposure','my_exp']].corr('spearman').iloc[0,1],'| ok-only pearson',ok[['exposure','my_exp']].corr().iloc[0,1],'spearman',ok[['exposure','my_exp']].corr('spearman').iloc[0,1])
    med_s=d.exposure.median(); med_m=d.my_exp.median(); hs=d.exposure>med_s; hm=d.my_exp>med_m
    print('median mine',med_m,'high/low agreement',(hs==hm).mean(),'n high',hs.sum(),hm.sum())
    print(d.head(10)[['cik','my_exp','my_n','biz_len','mda_len','exposure','n_sent']])
