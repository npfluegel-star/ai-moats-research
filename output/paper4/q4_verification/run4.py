import lib,re
src=open('lib.py').read()
src=src.replace("x.days.between(75,105)","x.days.between(80,100)").replace("a.start+pd.Timedelta(days=30)","a.start").replace("a.end-pd.Timedelta(days=30)","a.end-pd.Timedelta(days=20)")
open('lib_v2.py','w').write(src)
