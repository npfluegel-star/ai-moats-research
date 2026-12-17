from lib import *
import sys
for c in [1169445,1839285,1462223]:
    f=facts(c)
    for t in REV+['GrossProfit']+COGS:
        x=raw(f,t)
        if x is None: continue
        x=x[x.end>='2022-12-31']
        print(c,t,len(x), sorted(set(x.days))[:12])
    x=raw(f,'GrossProfit')
    if x is not None:
        print(x[x.days>300][['start','end','val','filed','form']].tail(5).to_string())
