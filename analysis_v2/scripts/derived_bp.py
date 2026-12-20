"""Exploratory MAP and pulse pressure; run from the project root.

Uses matched SBP/DBP readings, the main study windows and model. The two
post-hoc BP outcomes form a separate Holm family; their CIs are not adjusted.
"""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.special import gammaln
import matplotlib.pyplot as plt

root=Path.cwd()
# Runs the established main analysis and obtains identical plotting helpers.
base=runpy.run_path(str(root/'scripts/reproduce.py'))
meta=base['meta'];raw=base['bp'].copy();day=base['day'];minute=base['minute']
raw['pp']=raw.sbp-raw.dbp
raw['map_est']=raw.dbp+raw.pp/3
rows=[]
for m in meta.itertuples():
    z=raw[(raw.part_id==m.id)&(raw.scenario==m.scenario)&(raw.date==m.date)]
    for signal in ['map_est','pp']:
        x=z[(z.minute>=minute(m.lunch_start)-90)&(z.minute<minute(m.lunch_start))][signal]
        y=z[(z.minute>=minute(m.session_end)-90)&(z.minute<minute(m.session_end))][signal]
        rows.append(dict(id=m.id,arm=m.condition,test=m.scenario,signal=signal,mor_count=len(x),aft_count=len(y),mor_mean=x.mean(),aft_mean=y.mean(),response=y.mean()-x.mean() if len(x) and len(y) else np.nan))
df=pd.DataFrame(rows);df.to_csv(root/'results/derived_bp_day_summaries.csv',index=False)
env=day[day.signal=='sbp'].pivot(index='id',columns='test',values='temp_difference');env['delta_temperature']=env.HS2-env.HS1
rng=np.random.default_rng(20261223);models=[];within=[];pairs={}
for signal in ['map_est','pp']:
    q=df[df.signal==signal].pivot_table(index=['id','arm'],columns='test',values='response').dropna().reset_index().merge(env[['delta_temperature']],on='id',validate='one_to_one')
    q['fr']=(q.arm=='FR').astype(float);pairs[signal]=q
    n=len(q);p=q.HS1.to_numpy();y=q.HS2.to_numpy();pref=p.mean();tref=q.delta_temperature.mean()
    X=np.column_stack([np.ones(n),q.fr,p-pref,10*(q.delta_temperature-tref)])
    assert np.linalg.matrix_rank(X)==4
    inv=np.linalg.inv(X.T@X);beta=inv@X.T@y;res=y-X@beta;h=np.sum((X@inv)*X,axis=1);cov=inv@(X.T@((res/(1-h))[:,None]**2*X))@inv
    se=np.sqrt(cov[1,1]);dof=n-4;crit=t.ppf(.975,dof)
    fr=np.flatnonzero(q.arm=='FR');ac=np.flatnonzero(q.arm=='CC');nf=len(fr);na=len(ac);d=n-2
    J=np.exp(gammaln(d/2)-.5*np.log(d/2)-gammaln((d-1)/2))
    s=np.sqrt(((nf-1)*np.var(y[fr],ddof=1)+(na-1)*np.var(y[ac],ddof=1))/d)
    draw=np.concatenate([rng.choice(fr,(20000,nf)),rng.choice(ac,(20000,na))],axis=1);xb=X[draw];yb=y[draw];pb=p[draw]
    sv=np.linalg.svd(xb,compute_uv=False);ok=sv[:,-1]>1e-10*sv[:,0];xb=xb[ok];yb=yb[ok];pb=pb[ok]
    xx=np.einsum('rni,rnj->rij',xb,xb);xy=np.einsum('rni,rn->ri',xb,yb);bb=np.linalg.solve(xx,xy[...,None])[:,:,0]
    sp=np.sqrt(((nf-1)*yb[:,:nf].var(axis=1,ddof=1)+(na-1)*yb[:,nf:].var(axis=1,ddof=1))/d);valid=sp>1e-12
    low,high=np.quantile(J*bb[valid,1]/sp[valid],[.025,.975])
    models.append(dict(signal=signal,n=n,FR=nf,AC=na,beta=beta[1],low=beta[1]-crit*se,high=beta[1]+crit*se,p=2*t.sf(abs(beta[1]/se),dof),g=J*beta[1]/s,g_low=low,g_high=high,bootstrap_valid=valid.sum()))
    for arm,ii,sl,indicator in [('FR',fr,slice(0,nf),1),('CC',ac,slice(nf,nf+na),0)]:
        ng=len(ii);d=ng-1;Jw=np.exp(gammaln(d/2)-.5*np.log(d/2)-gammaln((d-1)/2));sd=np.std(y[ii]-p[ii],ddof=1)
        sdboot=np.std((yb-pb)[:,sl],axis=1,ddof=1);valid=sdboot>1e-12;gb=Jw*(bb[valid,0]+indicator*bb[valid,1]-pref)/sdboot[valid];lo,hi=np.quantile(gb,[.025,.975])
        within.append(dict(signal=signal,arm=arm,n=ng,adjusted_change=beta[0]+indicator*beta[1]-pref,adjusted_gz=Jw*(beta[0]+indicator*beta[1]-pref)/sd,low=lo,high=hi,bootstrap_valid=len(gb)))
result=pd.DataFrame(models);result['holm_p']=np.nan;last=0
for j,(idx,row) in enumerate(result.sort_values('p').iterrows()):
    last=max(last,min(1,(len(result)-j)*row.p));result.loc[idx,'holm_p']=last
within=pd.DataFrame(within);result.to_csv(root/'results/derived_bp_ancova.csv',index=False);within.to_csv(root/'results/derived_bp_within_arm.csv',index=False)
# The drawing function obtains the correct within-arm values from its globals.
styled=base['styled_panel'];styled.__globals__['within_result']=within
fig,axes=plt.subplots(1,2,figsize=(11.5,6.2))
for ax,signal,title in zip(axes,['map_est','pp'],['Estimated mean arterial pressure','Pulse pressure']):
    styled(ax,pairs[signal],title,'AFTERNOON − MORNING (mmHg)',result[result.signal==signal].iloc[0],unit='mmHg')
fig.subplots_adjust(left=.1,right=.98,bottom=.22,top=.63,wspace=.31)
fig.savefig(root/'figures/derived_bp_original_style.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(result.to_string(index=False));print(within.to_string(index=False));print(df.groupby(['signal','mor_count','aft_count']).size().to_string())
