import json,glob,os,pandas as pd,numpy as np
R='<repo>/data/raw/2026-12-12/q4_filings/'
ciks=set()
for f in glob.glob(R+'frame_*.json'):
    ciks|={r['cik'] for r in json.load(open(f))['data']}
print('frame ciks',len(ciks))
sic={}
miss=0
for c in ciks:
    p=R+f'sub_{c}.json'
    if not os.path.exists(p): miss+=1; continue
    try: s=json.load(open(p))
    except Exception: miss+=1; continue
    sic[c]=(s.get('sic'),s.get('name'))
print('missing/bad sub',miss)
cand=[c for c,(s,n) in sic.items() if str(s).isdigit() and 7370<=int(s)<=7379]
print('SIC cands',len(cand), 'have facts',sum(os.path.exists(R+f'facts_{c}.json') for c in cand))
json.dump(cand,open('cand.json','w'))
