"""Exploratory ankle minus neck gradient from simultaneous valid minutes."""
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.api as sm
data=Path('data')
out=Path('results')
meta=pd.read_csv(data/'sessions.csv')
skin=pd.read_csv(data/'skin_processed.csv')
def minute(s):
    h,m,*_=str(s).split(':')
    return int(h)*60+int(m)
skin['minute']=skin.time.map(minute)
skin=skin.drop_duplicates(['part_id','scenario','date','minute'])
skin=skin[skin.is_ok_not_break.eq('ok') & skin.is_ok_consecutive_neck.eq('ok') &
          skin.is_ok_consecutive_ankle.eq('ok')].copy()
skin['gradient']=skin.skin_temp_ankle-skin.skin_temp_neck
env=pd.read_csv(out/'participant_day_summaries.csv').query("signal=='ankle'")
values=[]
for row in meta.itertuples():
    g=skin[(skin.part_id==row.id)&(skin.scenario==row.scenario)&(skin.date==row.date)]
    am,pm=[g.loc[g.minute.between(end-90,end-1),'gradient'].dropna()
           for end in (minute(row.lunch_start),minute(row.session_end))]
    if min(len(am),len(pm))>=15:
        values.append(dict(id=row.id,arm=row.condition,test=row.scenario,response=pm.mean()-am.mean(),
                           am=len(am),pm=len(pm)))
long=pd.DataFrame(values).merge(env[['id','arm','test','temp_difference']],validate='1:1')
q=long.pivot(index=['id','arm'],columns='test',values='response').dropna().reset_index()
temps=long.pivot(index='id',columns='test',values='temp_difference')
q['fr']=q.arm.eq('FR').astype(float)
q['change']=q.id.map(temps.HS2-temps.HS1)
x=sm.add_constant(q[['fr','HS1','change']])
assert np.linalg.matrix_rank(x)==4
fit=sm.OLS(q.HS2,x).fit(cov_type='HC3',use_t=True)
low,high=fit.conf_int().loc['fr']
summary=pd.DataFrame([dict(signal='ankle_minus_neck',FR=int(q.fr.sum()),AC=int(len(q)-q.fr.sum()),
                           beta=fit.params.fr,low=low,high=high,min_minutes=long[['am','pm']].min().min())])
summary.to_csv(out/'gradient.csv',index=False)
print(summary.to_string(index=False))
rooms=pd.read_csv(data/'room_monitoring.csv')
assert rooms.groupby('arm').size().to_dict()=={'CC':10,'FR':10}
rooms.groupby('arm').agg(records=('n','sum'),dry_bulb=('tdb','mean'),proxy=('proxy','mean'),
    sd_daily=('proxy','std'),humidity=('rh','mean')).to_csv(out/'intervention.csv')
votes=pd.read_csv(out/'questionnaire_responses.csv')
votes[votes.signal.str.startswith('TQ')].groupby(['signal','arm','test'])[['morning','afternoon','response']].mean().to_csv(out/'vote_means.csv')
