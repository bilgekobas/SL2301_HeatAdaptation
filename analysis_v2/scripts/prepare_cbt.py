"""Set PHYSIO_ROOT to 02 Physio. Run in this folder with the v2 analysis environment."""
import csv,os
from pathlib import Path
import pandas as pd,numpy as np
root=Path(os.environ['PHYSIO_ROOT'])
meta=pd.read_excel(root/'00_Participants_Sessions_Meta_Pseud.xlsx',sheet_name='Sessions_PartMeta')
meta=meta[meta.condition.isin(['FR','CC']) & meta.scenario.isin(['HS1','HS2']) & meta.ignore.eq(0)]
assert len(meta)==28
Path('results').mkdir(exist_ok=True)
old=pd.read_csv(root/'03_ProcessedData/01_AllCBT.csv')
old['stamp']=pd.to_datetime(old.datetime).dt.tz_localize(None)
def minute(x):return x.hour*60+x.minute
def clock(x):return f'{x//60:02d}:{x%60:02d}'
def raw(r):
    day=r.date.strftime('%d/%m/%Y')
    readings=[]
    monitors=[]
    folder=root/'02_SessionData'/r.date.strftime('%y%m%d')/'CBT'
    for f in folder.glob('M??.csv'):
        with f.open(encoding='latin1') as h:
            rows=list(csv.reader(h,delimiter=';'))
        for j in range(0,len(rows[4])-1,7):
            if rows[4][j+1]!=r.cbt_pill_id:continue
            monitors.append(f.stem)
            readings.extend((x[j+1]+' '+x[j+2],x[j+3],x[j+4]) for x in rows[6:] if len(x)>j+4 and x[j+1]==day and x[j+3])
    if r.monitor_id_short not in monitors:print('monitor',r.session_id,monitors)
    a=pd.DataFrame(readings,columns=['stamp','temp','status'])
    a.stamp=pd.to_datetime(a.stamp,format='%d/%m/%Y %H:%M:%S')
    a.temp=pd.to_numeric(a.temp)
    a=a.set_index('stamp').sort_index().between_time('09:30','16:30',inclusive='left')
    assert a.groupby(level=0).temp.nunique().max()==1
    a=a[~a.index.duplicated()]
    b=old[old.session_id==r.session_id].set_index('stamp').sort_index().between_time('09:30','16:30',inclusive='left')
    common=a.index.intersection(b.index)
    assert np.allclose(a.loc[common,'temp'],b.loc[common,'cbt_raw'])
    assert len(common)==len(a)==len(b) and len(a)>0
    return a
climate=pd.read_csv(root.parent/'01 Climate/00_SensorData.csv',low_memory=False).query("condition=='HS'").copy()
dt=pd.to_datetime(climate.datetime_raw,format='%d-%m-%y %H:%M')
climate['minute']=dt.dt.hour*60+dt.dt.minute
climate['top']=(climate.tdb+climate.tg)/2
climate['date']=dt.dt.normalize()
events=[];summary=[]
for r in meta.itertuples():
    a=raw(r)
    v=a.temp.groupby(a.index.hour*60+a.index.minute).median().reindex(range(570,990))
    tag=dict(id=r.part_id,arm='AC' if r.condition=='CC' else 'FR',test='PRE' if r.scenario=='HS1' else 'POST')
    basic=(~v.between(36,39)&v.notna())|v.diff().abs().round(5).ge(.5)
    # Heuristic: fast fall over up to 5 minutes. Hold until 5 stable minutes near baseline.
    screen=basic.copy()
    drop=(v.shift().rolling(5,min_periods=1).max()-v).round(5).ge(.50)|v.lt(36)
    active=False
    for i,x in v.items():
        if not active and drop[i]:
            ref=v.loc[i-5:i-1].median()
            if pd.isna(ref):ref=36.5
            ref=max(36.2,ref)
            start=i;active=True;streak=0
        if active:
            screen[i]=True
            streak=streak+1 if x>=ref-.20 and x<=39 and not basic[i] and not drop[i] else 0
            if streak==5 or i==989:
                events.append(dict(**tag,onset=clock(start),last_masked=clock(i),recovered=streak==5,
                     baseline=ref,nadir=v.loc[start:i].min(),minutes=i-start+1))
                active=False
    env=climate[climate.date==r.date].set_index('minute').top.reindex(v.index)
    assert env.count()>=.95*len(v)
    summary.append(pd.DataFrame(dict(id=r.part_id,scenario=r.scenario,minute=v.index,temperature=v.values,recovery=screen.values,top=env.values)))
pd.concat(summary).to_csv('data/cbt_minutes.csv',index=False)
pd.DataFrame(events).to_csv('results/cbt_episodes.csv',index=False)
