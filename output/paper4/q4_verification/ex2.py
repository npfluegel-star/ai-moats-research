from ex import *
def study_like(t):
    out={}
    for name,(sp,ep) in {'biz':(r'item\s*1\.?\s*business',r'item\s*1a\.?\s*risk factors'),'mda':(r'item\s*7\.?\s*management',r'item\s*7a\.?\s*quantitative')}.items():
        best=(0,None,None)
        for s in heads(t,sp):
            e=re.search(ep,t[s+200:],flags=re.I)
            L=200+(e.start() if e else 200000)
            if L>best[0]: best=(L,s,s+L)
        out[name]=best
    return out
for cik in [1569345,1861795,1529274,1631282,1577526,1820875]:
    t=text(cik,None); sl=study_like(t)
    print(cik,'len',len(t),{k:(v[0],v[1]) for k,v in sl.items()})
    for nm,pat in (('item1',r'item\s*1\.?\s*business'),('item1a',r'item\s*1a\.?\s*risk'),('item7',r'item\s*7\.?\s*management'),('item7a',r'item\s*7a\.?\s*quant'),('item8',r'item\s*8\.?\s*financial')):
        print('   ',nm,heads(t,pat))
