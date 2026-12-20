"""Run from the project root after scripts/reproduce.py. No individual data are published."""
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
from scipy.special import gammaln
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path.cwd()
data=root/'data'; out=root/'results'; bay=root/'optional_bayesian/prepost_top_adjusted'
out.mkdir(exist_ok=True);bay.mkdir(exist_ok=True,parents=True)
(bay.parent/'bayesian_ancova').mkdir(exist_ok=True)
main=pd.read_csv(out/'ancova_results.csv')
meta=pd.read_csv(data/'sessions.csv')
h=pd.read_csv(data/'hrv_processed.csv')
h['hr']=h.bpm_mean
h['lnrmssd']=np.log(h.hrv_rmssd.where(h.hrv_rmssd>0))
h['minute']=pd.to_datetime(h.datetime_start,utc=True).dt.tz_convert('Europe/Berlin').dt.hour*60+pd.to_datetime(h.datetime_start,utc=True).dt.minute
h=h[h.minute%5==0].copy()
assert not h.duplicated(['part_id','scenario','minute']).any()
bp=pd.read_csv(data/'bp_readings.csv');skin=pd.read_csv(data/'skin_processed.csv')
c=pd.read_csv(data/'climate_sensor_windows.csv')
def mins(x):
    a,b=str(x).split(':')[:2];return int(a)*60+int(b)
bp['minute']=bp.time_raw.map(mins);skin['minute']=skin.time.map(mins)
c['minute']=c.time.map(mins);c['date']=pd.to_datetime(c.date,dayfirst=True).dt.strftime('%d-%m-%y')
c['top']=(c.tg+c.tdb)/2
signals=['hr','lnrmssd','ankle','neck','sbp','dbp']
def summarize(duration,rule='main',minimum=3):
    rows=[]
    for r in meta.itertuples():
        ends=[mins(r.lunch_start),mins(r.session_end)]
        def av(x,col,length):
            ans=[]
            for e in ends:
                vals=x.loc[(x.minute>=e-duration)&(x.minute+length<=e),col].dropna()
                ans.extend([len(vals),vals.mean()])
            return ans
        nm,tm,na,ta=av(c[c.date==r.date],'top',1)
        assert min(nm,na)>=duration*.85
        for sig in signals:
            if sig in signals[:2]:
                d=h[(h.part_id==r.id)&(h.scenario==r.scenario)&(h.condition==r.condition)&h.accepted]
                good=d.is_ok_sedentary.eq('ok')
                if rule=='accelerometer':good=d.accelerometer_primary
                if rule=='no_proxy':good=d.accelerometer_primary|d.screen.eq('HR proxy')
                if rule in ['HR10','HR20']:good=d.accelerometer_primary|(d.screen.eq('HR proxy')&d.max_sustained_change_bpm.lt(int(rule[2:])))
                if rule=='ecg_only':good=d.accepted
                a=av(d[good],sig,5);need=minimum
            elif sig in signals[2:4]:
                d=skin[(skin.part_id==r.id)&(skin.scenario==r.scenario)&(skin.date==r.date)].drop_duplicates('minute')
                a=av(d[d['is_ok_consecutive_'+sig].eq('ok')&d.is_ok_not_break.eq('ok')],'skin_temp_'+sig,1);need=15
            else:
                d=bp[(bp.part_id==r.id)&(bp.scenario==r.scenario)&(bp.date==r.date)]
                a=av(d,sig,1);need=1
            rows.append(dict(id=r.id,arm=r.condition,test=r.scenario,date=r.date,signal=sig,mor_count=a[0],aft_count=a[2],response=a[3]-a[1] if min(a[0],a[2])>=need else np.nan,temp_difference=ta-tm,mor_top=tm,aft_top=ta,n_temp_am=nm,n_temp_pm=na))
    return pd.DataFrame(rows)
def pairs(day,sig):
    d=day[day.signal==sig]
    q=d.pivot(index=['id','arm'],columns='test',values='response').dropna().reset_index()
    for col,suffix in [('date','date'),('temp_difference','t')]:
        q=q.merge(d.pivot(index='id',columns='test',values=col).rename(columns={'HS1':'pre_'+suffix,'HS2':'post_'+suffix}),on='id',validate='one_to_one')
    return q.assign(fr=(q.arm=='FR').astype(float),temp_change=q.post_t-q.pre_t,signal=sig)
def design(q,model):
    return sm.add_constant(q[['fr','HS1']+{'temp_change':['temp_change'],'temp_separate':['pre_t','post_t'],'no_temp':[]}[model]],has_constant='add')
def fit(q,model):
    X=design(q,model)
    assert np.linalg.matrix_rank(X)==X.shape[1]
    f=sm.OLS(q.HS2,X).fit(cov_type='HC3',use_t=True)
    lo,hi=f.conf_int().loc['fr'];n=len(q);k=n-2
    pool=np.sqrt(sum((len(g)-1)*g.HS2.var() for _,g in q.groupby('arm'))/k)
    J=np.exp(gammaln(k/2)-.5*np.log(k/2)-gammaln((k-1)/2))
    return dict(signal=q.signal.iloc[0],model=model,n=n,FR=int(q.fr.sum()),AC=int(n-q.fr.sum()),beta=f.params.fr,low=lo,high=hi,p=f.pvalues.fr,df=f.df_resid,max_leverage=f.get_influence().hat_matrix_diag.max(),pooled_post_sd=pool,hedges_g=J*f.params.fr/pool)
scenarios=[(k,'main',3) for k in (60,90,120)]+[(90,k,3) for k in ['accelerometer','no_proxy','HR10','HR20','ecg_only']]+[(90,'main',k) for k in [6,9,12]]
rows=[];inputs=[];omits=[];coverage=[]
for length,rule,need in scenarios:
    day=summarize(length,rule,need)
    core=length==90 and rule=='main' and need==3
    if rule=='main' and need==3:coverage.append(day.assign(minutes=length))
    for sig in signals:
        q=pairs(day,sig)
        if core:
            inputs.append(q)
            if sig in signals[:2]:
                for i,r in q.iterrows():omits.append(dict(omitted=r.id,**fit(q.drop(i),'temp_change')))
        for model in (['temp_change','temp_separate','no_temp'] if core else ['temp_change']):
            rows.append(dict(minutes=length,rule=rule,min_epochs=need,**fit(q,model)))
res=pd.DataFrame(rows)
assert np.isfinite(res[['low','high','p']]).all().all()
res['holm_p']=res.groupby(['minutes','rule','min_epochs','model']).p.transform(lambda v:multipletests(v,method='holm')[1])
base=res.query("minutes==90 and rule=='main' and min_epochs==3")
for k in ['beta','low','high','holm_p']:
    assert np.allclose(base.query("model=='temp_change'").set_index('signal')[k].sort_index(),main.set_index('signal')[k].sort_index(),atol=1e-7)
base.to_csv(bay/'all_models_results.csv',index=False)
pd.concat(inputs).to_csv(bay/'model_input_values.csv',index=False)
pd.concat(coverage).to_csv(out/'window_coverage.csv',index=False)
pd.DataFrame(omits).to_csv(out/'leave_one_out.csv',index=False)
res.to_csv(out/'sensitivity.csv',index=False)
print(res[res.signal.isin(signals[:2])][['minutes','rule','min_epochs','signal','model','n','beta','low','high']].round(3).to_string(index=False),flush=True)
