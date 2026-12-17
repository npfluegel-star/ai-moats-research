from lib import *
for c in [1169445,1437925,1462223,1517389,1839285,1849635,1884164,2020919,748268,1653909,1801602]:
    gp,rev=gm(c,'first'); both=sorted(set(gp.dropna().index)&set(rev.dropna().index))
    both=[b for b in both if pd.Timestamp('2023-01-01')<=b<=pd.Timestamp('2026-09-30')]
    print(c,len(both),[b.strftime('%y%m%d') for b in both])
