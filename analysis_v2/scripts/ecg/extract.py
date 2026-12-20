from pathlib import Path
import numpy as np,pandas as pd, time,traceback
from concurrent.futures import ThreadPoolExecutor
import os
root=Path(os.environ['PHYSIO_ROOT'])
cache=Path('signals')
def meta():
 m=pd.read_excel(root/'00_Participants_Sessions_Meta_Pseud.xlsx',sheet_name='Sessions_PartMeta')
 m['key']=m.date.dt.strftime('%y%m%d_')+m.ecg_id
 return m[m.condition.isin(["FR","CC"]) & m.scenario.isin(["HS1","HS2"])].sort_values(['scenario','condition'],key=lambda x:~x.isin(['HS1','HS2','FR','CC']))
def extract(f):
 try:
  dest=cache/((f.parent.name+f.stem)+'.npz')
  if dest.exists():return
  t=time.time()
  with f.open('rb') as h:
   h.readline()
   names=h.readline().decode().strip().split('\t')
  if not any('Activity_Accel_Magnitude' in n for n in names):
   x=pd.read_csv(f,sep='\t',skiprows=3,header=None,usecols=[0]+[i for i,n in enumerate(names) if any(s in n for s in ['ECG_LA-RA_24','ECG_LL-LA_24','ECG_LL-RA_24'])])
   np.savez(dest,t=x.iloc[:,0].values,x=np.vstack([np.full(len(x),np.nan,dtype='f'),x.iloc[:,1:].values.T.astype('f')]))
   print('ECG only',f.name,len(x));return
  idx=[next(i for i,n in enumerate(names) if s in n) for s in ['Timestamp','Activity_Accel_Magnitude','ECG_LA-RA_24','ECG_LL-LA_24','ECG_LL-RA_24']]
  x=pd.read_csv(f,sep='\t',skiprows=3,header=None,usecols=idx,dtype={i:np.float32 for i in idx[1:]})
  np.savez(dest,t=x[idx[0]].values,x=x[idx[1:]].values.T)
  print(f.parent.name,f.name,len(x),round(time.time()-t),flush=True)
 except Exception: traceback.print_exc()
if __name__=='__main__':
 cache.mkdir(exist_ok=True)
 m=meta()
 files=list(root.glob('02_SessionData/*/ECG/*/*Calibrated_SD.csv'))
 assert len(set((f.parent.name+f.stem) for f in files))==len(files)
 jobs=[f for k in m.loc[m.ignore==0,'key'] for f in files if f.parent.name==k and ('_'+k[-5:]+'_') in f.name]
 print(len(jobs),set(m.key)-set(f.parent.name for f in files),flush=True)
 with ThreadPoolExecutor(3) as pool:list(pool.map(extract,jobs))
