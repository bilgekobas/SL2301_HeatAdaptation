"""Build the paired heat-test files from the study archive. Run from analysis_v2."""
import sys
from pathlib import Path
import pandas as pd

base=Path(sys.argv[1])
c=base/'01 Climate'
m=base/'02 Physio'
o=m/'03_ProcessedData'
data=Path('data')
data.mkdir(exist_ok=True)
book='00_Participants_Sessions_Meta_Pseud.xlsx'
meta=pd.read_excel(m/book,sheet_name='Sessions_PartMeta')
meta=meta[meta.condition.isin(['FR','CC']) & meta.scenario.isin(['HS1','HS2']) & meta.ignore.eq(0)].copy()
meta['date']=meta.date.dt.strftime('%d-%m-%y')
assert len(meta)==28 and meta.groupby('part_id').scenario.nunique().eq(2).all()
def save(df,name,cols):
    df[cols.split()].to_csv(data/(name+'.csv'),index=False)
for col in ['session_start','session_end','lunch_start','lunch_end']:
    meta[col]=meta[col].astype(str).str[:5]
save(meta.rename(columns={'part_id':'id'}),'sessions','id date scenario condition session_start session_end lunch_start lunch_end ignore')
def paired(path):
    frame=pd.read_csv(path,low_memory=False)
    return frame.merge(meta[['part_id','scenario','date']],on=['part_id','scenario','date'],validate='m:1')
save(paired(o/'00_BPData.csv'),'bp_readings','part_id date scenario condition time_raw sbp dbp')
save(paired(o/'01_AllSkinTemp_flagged.csv'),'skin_processed','part_id date time skin_temp_neck skin_temp_ankle is_ok_consecutive_neck is_ok_consecutive_ankle condition scenario is_ok_not_break')
q=paired(o/'00_ThermalComfortFeedback.csv')
assert len(q)==112
for label in ['tsv','tcv','tpv']:
    q[label]=q[label].str.strip()
people=pd.read_excel(m/book,sheet_name='Participants Meta')
people=people[people.part_id.isin(meta.part_id)]
assert len(people)==14 and people.part_id.is_unique
assert people.groupby(['condition','sex']).size().to_dict()=={('CC','F'):3,('CC','M'):3,('FR','F'):5,('FR','M'):3}
people.groupby('condition')[['age','height','weight','bmi']].agg(['mean','std']).to_csv(data/'participant_summary.csv')
save(q.rename(columns={'part_id':'id','scenario':'test'}),'questionnaire_matched_labels','id test time tsv tcv tpv')
q.date=pd.to_datetime(q.date,format='%d-%m-%y').dt.strftime('%d/%m/%Y')
save(q.rename(columns=dict(part_id='Participant',scenario='Scenario',time='Time',date='Date',tsv_scale='TQ1_scale',tcv_scale='TQ2_scale',tpv_scale='TQ3_scale')),'questionnaire','Participant Date Scenario Time TQ1_scale TQ2_scale TQ3_scale NASA1 NASA2 NASA3 NASA4 NASA5')
h=pd.read_csv(c/'00_SensorData.csv',low_memory=False)
h=h[h.condition.eq('HS')].copy()
stamp=pd.to_datetime(h.datetime_raw,format='%d-%m-%y %H:%M')
h['date']=stamp.dt.strftime('%d/%m/%Y')
h['time']=stamp.dt.strftime('%H:%M')
h=h[stamp.dt.strftime('%d-%m-%y').isin(meta.date)&h.time.between('10:30','16:59')]
assert not h.duplicated(['date','time']).any()
save(h,'climate_sensor_windows','date time tg tdb rh')
# Same monitoring window as the intervention climate export, both rooms.
# Raw CC includes airout before rh. Positional concatenation corrupts humidity.
rows=[]
for arm in ['FR','CC']:
    raw=pd.read_csv(c/f'00_{arm}_sensor_box.csv',low_memory=False)
    stamp=pd.to_datetime(raw['unix'],unit='s',utc=True).dt.tz_convert('Europe/Berlin')
    raw.index=stamp
    raw=raw.sort_index().loc['2023-06-08':'2023-06-21'].between_time('09:30','16:30',inclusive='left')
    raw=raw[raw.index.weekday<5][['tdb','tg','rh']].apply(pd.to_numeric)
    assert raw.rh.between(0,100).all() and raw.notna().all().all()
    raw['proxy']=(raw.tdb+raw.tg)/2
    for i,(_,group) in enumerate(raw.groupby(raw.index.date),1):
        assert len(group)>=400
        rows.append(dict(arm=arm,interval=i,n=len(group),**group.mean().to_dict()))
daily=pd.DataFrame(rows)
assert daily.groupby('arm').size().eq(10).all()
daily.to_csv(data/'room_monitoring.csv',index=False)
print(daily.groupby('arm').agg({'n':'sum','tdb':'mean','proxy':['mean','std','min','max'],'rh':'mean'}).to_string())

