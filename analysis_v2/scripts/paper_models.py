"""Run from analysis_v2 after the core outcomes have been prepared."""
from pathlib import Path
import pandas as pd,numpy as np,statsmodels.api as sm,runpy
from statsmodels.stats.multitest import multipletests
R=Path('results')
day=pd.read_csv(R/'participant_day_summaries.csv')
env=day[day.signal=='ankle'][['id','test','temp_difference']]
s=pd.read_csv('data/sessions.csv')
paired=s.groupby('date').condition.transform('nunique')==2
shared=s.groupby('id').size().index.difference(s.loc[~paired,'id'])
gradient=runpy.run_path('scripts/regional.py')['long'].assign(signal='DPG')
q=pd.read_csv(R/'questionnaire_responses.csv')
q=q[q.signal.str.startswith('TQ')]
bp=pd.read_csv(R/'derived_bp_day_summaries.csv')
allrows=pd.concat([day,gradient,q,bp],ignore_index=True)
allrows=allrows[['signal','id','arm','test','response']].merge(env,on=['id','test'],validate='m:1')
votes=pd.read_csv('data/questionnaire.csv')
early=[];average=[];vote_pairs=[]
for field in sorted(q.signal.unique()):
    v=votes.pivot(index=['Participant','Scenario'],columns='Time',values=field)
    assert len(v)==28 and v[['10:30:00','12:30:00','16:30:00']].notna().all().all()
    z=(v['16:30:00']-v['10:30:00']).rename('response').rename_axis(['id','test']).reset_index()
    z=z.merge(day[day.signal=='ankle'][['id','test','arm','temp_difference']],validate='1:1')
    early.append(z.assign(signal=field))
    alt=z.copy()
    mean_morning=(v['10:30:00']+v['12:30:00'])/2
    alt['response']=(v['16:30:00']-mean_morning).reindex(pd.MultiIndex.from_frame(alt[['id','test']])).to_numpy()
    average.append(alt.assign(signal=field))
cbt=pd.read_csv(R/'cbt_pairs.csv').query("model=='full'").copy()
data={}; rows=[]; sums=[]
def calc(z,name,spec):
    z=z.reset_index(drop=True)
    x=np.column_stack([np.ones(len(z)),z.arm.eq('FR'),z.HS1,z.delta])
    assert np.linalg.matrix_rank(x)==4
    y=z.HS2.to_numpy()
    m=sm.OLS(y,x).fit()
    h=m.get_influence().hat_matrix_diag
    assert h.max()<1-1e-8
    fit=m.get_robustcov_results(cov_type='HC3',use_t=True)
    lo,hi=fit.conf_int()[1]
    row=dict(spec=spec,signal=name,FR=sum(z.arm=='FR'),AC=sum(z.arm=='CC'),beta=fit.params[1],low=lo,high=hi,p=fit.pvalues[1])
    rows.append(row)
    other=x[:,[0,2,3]]
    a=x[:,1]-other@np.linalg.lstsq(other,x[:,1],rcond=None)[0]
    sums.append(dict(spec=spec,signal=name,n=len(z),xx=a@a,xy=a@y,hc3=np.sum((a*m.resid/(1-h))**2)))
    if name.startswith('TQ') and spec!='shared':vote_pairs.append(z.assign(signal=name,spec=spec))
    if spec=='main':data[name]=z.assign(signal=name)
for spec,df in [('main',allrows),('shared',allrows[allrows.id.isin(shared)]),('early',pd.concat(early)),('average',pd.concat(average))]:
    for k,g in df.groupby('signal'):
        z=g.pivot(index=['id','arm'],columns='test',values='response').dropna().reset_index()
        t=g.pivot(index='id',columns='test',values='temp_difference')
        z['delta']=z.id.map(t.HS2-t.HS1)
        calc(z,k,spec)
    if spec in ['main','shared']:calc(cbt if spec=='main' else cbt[cbt.id.isin(shared)],'CBT',spec)
r=pd.DataFrame(rows)
for spec in r.spec.unique():
    for fam in [['ankle','neck','hr','lnrmssd','sbp','dbp'],['TQ1_scale','TQ2_scale','TQ3_scale'],['map_est','pp']]:
        f=(r.spec==spec)&r.signal.isin(fam)
        if f.any():r.loc[f,'holm']=multipletests(r.loc[f,'p'],method='holm')[1]
r.to_csv(R/'paper_models.csv',index=False)
pd.DataFrame(sums).to_csv(R/'paper_sums.csv',index=False)
pd.concat(data.values()).to_csv(R/'paper_private.csv',index=False)
pd.concat(vote_pairs).to_csv(R/'vote_pairs_private.csv',index=False)
print(r.query("spec=='average'").round(4).to_string(index=False))
