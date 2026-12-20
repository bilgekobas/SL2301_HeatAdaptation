from pathlib import Path
import numpy as np,pandas as pd,sys
here=Path.cwd()
base=here
w=pd.read_csv(base/'windows.csv',low_memory=False)
w['target']=w.minute.between(690,745)|w.minute.between(930,985)
w['missing']=w.acc_sd.isna()
bins=[]
for key,g in w.groupby('key'):
    with np.load(base/'results'/(key+'.npz')) as file:
        leads=[]
        for lead in file.files:
            t,rr,ok,snr=file[lead].T
            v=pd.Series(rr[ok==1],index=(t[ok==1]//15).astype(int))
            z=v.groupby(level=0).agg(['median','sum','size'])
            leads.append((60000/z['median']).where((z['sum']>=10000)&(z['size']>=6)).rename(lead))
    a=pd.concat(leads,axis=1).reindex(range(g.minute.min()*4,(g.minute.max()+5)*4))
    h=a.median(axis=1).where(a.count(axis=1)>=2)
    ref=h.shift().rolling(4,min_periods=3).median()
    delta=h-ref
    # Two consecutive 15-s medians must move in the same direction from the same reference.
    next_delta=h.shift(-1)-ref
    score=pd.concat([delta.abs(),next_delta.abs()],axis=1).min(axis=1,skipna=False).where(delta*next_delta>0,0)
    score=pd.concat([score,score.shift()],axis=1).max(axis=1)
    b=pd.DataFrame(dict(key=key,sec=h.index*15,hr=h,baseline=ref,change=score))
    b['clock']=pd.to_datetime(b.sec,unit='s').dt.strftime('%H:%M:%S')
    bins.append(b)
    ix=g.minute*4
    w.loc[g.index,'max_change']=score.rolling(20,min_periods=1).max().shift(-19).reindex(ix).values
    w.loc[g.index,'available_bins']=h.notna().rolling(20).sum().shift(-19).reindex(ix).values
events=pd.concat(bins,ignore_index=True)
events[events.key.isin(w.loc[w.missing,'key'].unique())].to_csv(here/'fallback_15sec.csv',index=False)
v=w[w.accepted & ~w.missing & w.available_bins.ge(18)]
stats=[]
for group,x in [('session',v),('analysis_hours',v[v.target])]:
    for k in [10,15,20]:
        flag=x.max_change.ge(k)
        for ref,neg in [('movement_screen',~x.sedentary),('acc_sd_only',x.acc_sd.gt(.5))]:
            stats.append(dict(period=group,reference=ref,bpm=k,n=len(x),flagged=flag.sum(),reference_exclusions=neg.sum(),both=(neg&flag).sum(),sensitivity=flag[neg].mean(),specificity=(~flag[~neg]).mean(),precision=neg[flag].mean()))
stats=pd.DataFrame(stats)
stats.to_csv(here/'movement_check.csv',index=False)
print(stats.round(3).to_string(index=False))
print(w[w.missing].groupby(['part_id','target']).agg({'accepted':'sum','max_change':['min','max'],'available_bins':'min'}))
for k in [10,15,20]:
    w['use'+str(k)]=w.accepted & (w.sedentary | (w.missing & w.available_bins.ge(18)&w.max_change.lt(k)))
w['screen']=np.where(w.missing,'HR proxy','accelerometry')
w.to_csv(here/'screened_windows.csv',index=False)
print(w[w.missing & w.target].groupby(w.minute>900)[['use10','use15','use20']].sum())

w['is_ok_session']=np.where(w.accepted,'ok','')
w['is_ok_sedentary']=np.where(w.use15,'ok','')
w['datetime_start']=pd.to_datetime(w.date+' '+w.clock).dt.tz_localize('Europe/Berlin')
w['bpm_mean']=w.HR
w['hrv_rmssd']=w.rmssd
w['max_sustained_change_bpm']=w.max_change
w['accelerometer_primary']=w.primary
w[['part_id','scenario','condition','datetime_start','is_ok_session','is_ok_sedentary','bpm_mean','hrv_rmssd','screen','max_sustained_change_bpm','accelerometer_primary','accepted']].to_csv('hrv_processed.csv',index=False)
