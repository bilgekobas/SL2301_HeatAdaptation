from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t
from scipy.special import gammaln

ROOT = Path.cwd()
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

def minute(value):
    p = str(value).split(':')
    return int(p[0])*60 + int(p[1])

meta = pd.read_csv(DATA / 'sessions.csv')
skin = pd.read_csv(DATA / 'skin_processed.csv')
skin['minute'] = skin.time.map(minute)
h = pd.read_csv(DATA / 'hrv_processed.csv')
h['local_time'] = pd.to_datetime(h.datetime_start, utc=True).dt.tz_convert('Europe/Berlin')
h['minute'] = h.local_time.dt.hour*60 + h.local_time.dt.minute
h['hr'] = pd.to_numeric(h.bpm_mean, errors='coerce')
h['lnrmssd'] = np.log(pd.to_numeric(h.hrv_rmssd, errors='coerce').where(lambda s:s>0))
bp = pd.read_csv(DATA / 'bp_readings.csv')
bp['minute'] = bp.time_raw.map(minute)
climate = pd.read_csv(DATA / 'climate_sensor_windows.csv')
climate['date_match'] = pd.to_datetime(climate.date, dayfirst=True).dt.strftime('%d-%m-%y')
climate['minute'] = climate.time.map(minute)
climate['top'] = (pd.to_numeric(climate.tdb, errors='coerce') + pd.to_numeric(climate.tg, errors='coerce'))/2

rows = []
for m in meta.itertuples():
    ms, me = minute(m.lunch_start)-90, minute(m.lunch_start)
    af, ae = minute(m.session_end)-90, minute(m.session_end)
    assert ms >= minute(m.session_start)+30 and af >= minute(m.lunch_end)+30
    c = climate[climate.date_match.eq(m.date)]
    cm = c.loc[(c.minute>=ms)&(c.minute<me),'top']
    ca = c.loc[(c.minute>=af)&(c.minute<ae),'top']
    assert len(cm)>=80 and len(ca)>=80 and cm.notna().all() and ca.notna().all()
    temperature_difference = ca.mean() - cm.mean()
    for signal in ['hr','lnrmssd','ankle','neck','sbp','dbp']:
        is_hr = signal in ['hr','lnrmssd']
        is_bp = signal in ['sbp','dbp']
        duration = 5 if is_hr else 1
        if signal in ['ankle','neck']:
            raw = skin[(skin.part_id==m.id)&(skin.scenario==m.scenario)&(skin.date==m.date)].drop_duplicates('minute').copy()
            raw['value'] = pd.to_numeric(raw['skin_temp_'+signal], errors='coerce')
            raw['valid'] = raw['is_ok_consecutive_'+signal].eq('ok') & raw.is_ok_not_break.eq('ok') & raw.value.notna()
        elif is_hr:
            raw = h[(h.part_id==m.id)&(h.scenario==m.scenario)&(h.condition==m.condition)&(h.minute%5==0)].drop_duplicates('minute').copy()
            raw['value'] = raw[signal]
            raw['valid'] = raw.is_ok_session.eq('ok') & raw.is_ok_sedentary.eq('ok') & raw.value.notna()
        else:
            raw = bp[(bp.part_id==m.id)&(bp.scenario==m.scenario)&(bp.date==m.date)].copy()
            raw['value'] = pd.to_numeric(raw[signal],errors='coerce')
            raw['valid'] = raw.value.notna()
        good=raw[raw.valid]
        mor=good[(good.minute>=ms)&(good.minute+duration<=me)]
        aft=good[(good.minute>=af)&(good.minute+duration<=ae)]
        need=1 if is_bp else (3 if is_hr else 15)
        eligible=len(mor)>=need and len(aft)>=need
        rows.append(dict(id=m.id,arm=m.condition,test=m.scenario,date=m.date,signal=signal,
                         mor_count=len(mor),aft_count=len(aft),mor_mean=mor.value.mean(),aft_mean=aft.value.mean(),
                         response=aft.value.mean()-mor.value.mean() if eligible else np.nan,
                         temp_difference=temperature_difference,mor_top=cm.mean(),aft_top=ca.mean()))
day = pd.DataFrame(rows)
day.to_csv(RESULTS/'participant_day_summaries.csv',index=False)
labels={'hr':('Heart rate','bpm'),'lnrmssd':('lnRMSSD','ln(ms)'),'ankle':('Ankle temperature','°C'),'neck':('Neck temperature','°C'),'sbp':('Systolic BP','mmHg'),'dbp':('Diastolic BP','mmHg')}
models=[]; pairs={}; rng=np.random.default_rng(90718)
for signal in labels:
    z=day[day.signal==signal]
    q=z.pivot_table(index=['id','arm'],columns='test',values='response').dropna().reset_index()
    env=z.pivot(index='id',columns='test',values='temp_difference')
    env['delta_temperature']=env.HS2-env.HS1
    q=q.merge(env[['delta_temperature']],on='id',validate='one_to_one')
    q['fr']=(q.arm=='FR').astype(float)
    pairs[signal]=q
    X=np.column_stack([np.ones(len(q)),q.fr,q.HS1,q.delta_temperature]);y=q.HS2.to_numpy();df=len(q)-4
    assert np.linalg.matrix_rank(X)==4
    inv=np.linalg.inv(X.T@X);beta=inv@X.T@y;res=y-X@beta;leverage=np.sum((X@inv)*X,axis=1)
    cov=inv@(X.T@((res/(1-leverage))[:,None]**2*X))@inv
    se=np.sqrt(cov[1,1]);crit=t.ppf(.975,df)
    ix1=np.flatnonzero(q.arm=='FR');ix2=np.flatnonzero(q.arm=='CC');df_s=len(q)-2
    pool=lambda a,b:np.sqrt(((len(ix1)-1)*np.var(a,ddof=1)+(len(ix2)-1)*np.var(b,ddof=1))/df_s)
    pooled=pool(y[ix1],y[ix2]);J=np.exp(gammaln(df_s/2)-.5*np.log(df_s/2)-gammaln((df_s-1)/2));g=J*beta[1]/pooled
    # Participant-level, arm-stratified percentile bootstrap; not clustered by test day.
    B=20000;draw=np.concatenate([rng.choice(ix1,(B,len(ix1))),rng.choice(ix2,(B,len(ix2)))],axis=1)
    xb=X[draw].copy();xb[:,:,3]*=10;yb=y[draw];sv=np.linalg.svd(xb,compute_uv=False);valid=sv[:,-1]>1e-10*sv[:,0];xb=xb[valid];yb=yb[valid]
    xx=np.einsum('rni,rnj->rij',xb,xb);xy=np.einsum('rni,rn->ri',xb,yb);bboot=np.linalg.solve(xx,xy[...,None])[:,1,0]
    sboot=np.sqrt(((len(ix1)-1)*yb[:,:len(ix1)].var(axis=1,ddof=1)+(len(ix2)-1)*yb[:,len(ix1):].var(axis=1,ddof=1))/df_s);ok=sboot>1e-12;gb=J*bboot[ok]/sboot[ok];glo,ghi=np.quantile(gb,[.025,.975])
    models.append(dict(signal=signal,n=len(q),FR=len(ix1),AC=len(ix2),beta=beta[1],low=beta[1]-crit*se,high=beta[1]+crit*se,p=2*t.sf(abs(beta[1]/se),df),g=g,g_low=glo,g_high=ghi,bootstrap_valid=len(gb)))
result=pd.DataFrame(models);result['holm_p']=np.nan
v=result.sort_values('p');last=0
for j,(idx,row) in enumerate(v.iterrows()):
    last=max(last,min(1,(len(v)-j)*row.p));result.loc[idx,'holm_p']=last
result.to_csv(RESULTS/'ancova_results.csv',index=False)

# Secondary within-arm adjusted change, conditional on common observed covariate references.
# Numerator: ANCOVA-predicted POST response minus the common PRE-response reference.
# Denominator: the arm-specific unadjusted SD of individual POST−PRE response changes.
# J(n_arm−1) is an approximate small-sample correction for this hybrid standardized estimate.
# Bootstrap resamples participants within arm; reference covariates are held fixed.
within_rows=[];within_rng=np.random.default_rng(20261221)
for signal,q in pairs.items():
    n=len(q);pre_ref=q.HS1.mean();temp_ref=q.delta_temperature.mean()
    Xw=np.column_stack([np.ones(n),q.fr,q.HS1-pre_ref,10*(q.delta_temperature-temp_ref)])
    yw=q.HS2.to_numpy();prew=q.HS1.to_numpy();bw=np.linalg.lstsq(Xw,yw,rcond=None)[0]
    original=result[result.signal==signal].iloc[0]
    assert np.isclose(bw[1],original.beta,atol=1e-8)
    ii_fr=np.flatnonzero(q.arm=='FR');ii_ac=np.flatnonzero(q.arm=='CC');n_fr=len(ii_fr);n_ac=len(ii_ac)
    draws=np.concatenate([within_rng.choice(ii_fr,(20000,n_fr)),within_rng.choice(ii_ac,(20000,n_ac))],axis=1)
    xs=Xw[draws];ys=yw[draws];ps=prew[draws]
    singular=np.linalg.svd(xs,compute_uv=False);ok=singular[:,-1]>1e-10*singular[:,0]
    xs=xs[ok];ys=ys[ok];ps=ps[ok]
    xx=np.einsum('rni,rnj->rij',xs,xs);xy=np.einsum('rni,rn->ri',xs,ys);bb=np.linalg.solve(xx,xy[...,None])[:,:,0]
    for arm,ii,sl,indicator in [('FR',ii_fr,slice(0,n_fr),1),('CC',ii_ac,slice(n_fr,n_fr+n_ac),0)]:
        n_arm=len(ii);df_g=n_arm-1;J=np.exp(gammaln(df_g/2)-.5*np.log(df_g/2)-gammaln((df_g-1)/2))
        sd_change=np.std(yw[ii]-prew[ii],ddof=1)
        adjusted_change=bw[0]+indicator*bw[1]-pre_ref
        gz=J*adjusted_change/sd_change if sd_change>1e-12 else np.nan
        sd_boot=np.std((ys-ps)[:,sl],axis=1,ddof=1);valid=sd_boot>1e-12
        gboot=J*(bb[valid,0]+indicator*bb[valid,1]-pre_ref)/sd_boot[valid]
        low,high=np.quantile(gboot,[.025,.975]) if len(gboot)>=100 else (np.nan,np.nan)
        within_rows.append(dict(signal=signal,arm=arm,n=n_arm,pre_reference=pre_ref,temperature_reference=temp_ref,
                                adjusted_change=adjusted_change,unadjusted_change_sd=sd_change,correction=J,
                                adjusted_gz=gz,low=low,high=high,bootstrap_requested=20000,bootstrap_valid=len(gboot)))
within_result=pd.DataFrame(within_rows)
within_result.to_csv(RESULTS/'adjusted_within_arm_effects.csv',index=False)


# Original-submission visual style: FR black, AC violet; PRE circle, POST square.
from matplotlib import font_manager
for font in ['Oswald_400Regular.ttf','Oswald_700Bold.ttf']:
    if (ROOT/'assets'/font).is_file():
        font_manager.fontManager.addfont(str(ROOT/'assets'/font))
plt.rcParams.update({'font.family':'Oswald' if (ROOT/'assets/Oswald_400Regular.ttf').is_file() else 'DejaVu Sans','font.size':12,'axes.labelsize':12,'axes.titlesize':14,
                     'xtick.labelsize':10,'ytick.labelsize':10,'axes.linewidth':1.1,'svg.fonttype':'none'})
STYLE_COLORS={'FR':'#333333','CC':'#635bff'}

def adjusted_label_positions(values, ymin, ymax):
    values=np.asarray(values,float);order=np.argsort(values);adjusted=values.copy();gap=(ymax-ymin)*.052
    for k in range(1,len(order)):
        i,j=order[k],order[k-1];adjusted[i]=max(adjusted[i],adjusted[j]+gap)
    if len(order):
        overflow=max(0,adjusted[order[-1]]-(ymax-.02*(ymax-ymin)))
        adjusted-=overflow
        under=max(0,(ymin+.02*(ymax-ymin))-adjusted[order[0]])
        adjusted+=under
    return adjusted

def styled_panel(ax,q,title,ylabel,rr=None,ordinal=False,unit=None):
    q=q.sort_values(['arm','id']);pre=q.HS1.to_numpy(float);post=q.HS2.to_numpy(float);allv=np.r_[pre,post,0.]
    for arm in ['FR','CC']:
        a=q[q.arm==arm]
        if not ordinal:
            for k in ['HS1','HS2']:
                x=a[k].to_numpy(float);ci=t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x));allv=np.r_[allv,x.mean()-ci,x.mean()+ci]
    lo,hi=np.nanmin(allv),np.nanmax(allv);span=max(hi-lo,0.5);ymin=lo-.18*span;ymax=hi+.18*span;ax.set_ylim(ymin,ymax)
    for arm,positions in [('FR',[0,1.05]),('CC',[2.85,3.90])]:
        group=q[q.arm==arm].sort_values('id');col=STYLE_COLORS[arm]
        for v in group.itertuples():
            ax.plot(positions,[v.HS1,v.HS2],color='#999999',lw=.65,alpha=.72,zorder=1)
            ax.scatter(positions[0],v.HS1,s=21,marker='o',color=col,edgecolor='white',linewidth=.3,zorder=3)
            ax.scatter(positions[1],v.HS2,s=23,marker='s',color=col,edgecolor='white',linewidth=.3,zorder=3)
        for x,key,side in zip(positions,['HS1','HS2'],[-1,1]):
            vals=group[key].to_numpy(float);ys=adjusted_label_positions(vals,ymin,ymax)
            for v,yy,person in zip(vals,ys,group.id):
                ax.annotate(person,(x,v),xytext=(x+side*.11,yy),textcoords='data',ha='right' if side<0 else 'left',va='center',fontsize=8,color='#222222',arrowprops=dict(arrowstyle='-',lw=.3,color='#aaaaaa') if abs(v-yy)>span*.02 else None,zorder=4)
            if ordinal:
                ax.plot(x,np.median(vals),'D',color='black',ms=5,zorder=5)
            else:
                ci=t.ppf(.975,len(vals)-1)*np.std(vals,ddof=1)/np.sqrt(len(vals))
                ax.errorbar(x,np.mean(vals),yerr=ci,fmt='o',ms=5,color='black',capsize=3,lw=1.1,zorder=5)
        if not ordinal:
            ax.plot(positions,[group.HS1.mean(),group.HS2.mean()],color='black',lw=1.4,zorder=4)
        if rr is not None:
            ax.plot([positions[0],positions[0],positions[1],positions[1]],[1.025,1.045,1.045,1.025],transform=ax.get_xaxis_transform(),clip_on=False,color='#555555',lw=.8)
            wa=within_result[(within_result.signal==rr.signal)&(within_result.arm==arm)].iloc[0];ax.text(np.mean(positions),1.055,f'adj $g_z^*$ = {wa.adjusted_gz:+.2f}\n95% CI [{wa.low:+.2f}, {wa.high:+.2f}]',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=8.5)
        ax.text(np.mean(positions),-.135,'FR' if arm=='FR' else 'AC',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=12,fontweight='bold')
        ax.text(np.mean(positions),-.202,f'n = {len(group)}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=10)
    if rr is not None:
        ax.plot([.52,.52,3.37,3.37],[1.26,1.28,1.28,1.26],transform=ax.get_xaxis_transform(),clip_on=False,color='black',lw=.9)
        ax.text(1.945,1.295,f'FR − AC adjusted {rr.beta:+.2f} {unit} [{rr.low:+.2f}, {rr.high:+.2f}]\nHolm p = {rr.holm_p:.3f}; g = {rr.g:+.2f} [{rr.g_low:+.2f}, {rr.g_high:+.2f}]',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=9)
    ax.set_xlim(-.58,4.48);ax.set_xticks([0,1.05,2.85,3.90],['Pre','Post','Pre','Post']);ax.tick_params(axis='x',colors='#888888',length=3)
    ax.axhline(0,color='#444444',lw=.9);ax.grid(axis='y',color='#b7b7b7',ls=':',lw=.7);ax.grid(axis='x',color='#dddddd',lw=.5)
    ax.set_ylabel(ylabel);ax.spines[['top','right']].set_visible(False);ax.set_title(title.upper(),fontweight='bold',y=1.61 if rr is not None else 1.02)

# Six separate publication panels plus three two-panel manuscript figures.
fig_groups=[('cardio',['hr','lnrmssd']),('skin',['ankle','neck']),('bp',['sbp','dbp'])]
for signal,(name,unit) in labels.items():
    fig,ax=plt.subplots(figsize=(6.4,6.4));rr=result[result.signal==signal].iloc[0]
    styled_panel(ax,pairs[signal],name,'AFTERNOON − MORNING ('+unit+')',rr,unit=unit)
    fig.subplots_adjust(left=.18,right=.95,bottom=.22,top=.63)
    fig.savefig(FIGURES/(signal+'_prepost_original_style.png'),dpi=200,bbox_inches='tight');plt.close(fig)
for group,signals in fig_groups:
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.2))
    for ax,signal in zip(axes,signals):
        name,unit=labels[signal];rr=result[result.signal==signal].iloc[0]
        styled_panel(ax,pairs[signal],name,'AFTERNOON − MORNING ('+unit+')',rr,unit=unit)
    fig.subplots_adjust(left=.1,right=.98,bottom=.22,top=.63,wspace=.31)
    fig.savefig(FIGURES/('physiology_'+group+'.pdf'),bbox_inches='tight');fig.savefig(FIGURES/('physiology_'+group+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)


questionnaire=pd.read_csv(DATA/'questionnaire.csv')
questionnaire=questionnaire[questionnaire.Time.isin(['12:30:00','16:30:00'])].merge(meta[['id','scenario','condition']],left_on=['Participant','Scenario'],right_on=['id','scenario'],validate='many_to_one')
qrows=[]
for field in ['TQ1_scale','TQ2_scale','TQ3_scale','NASA1','NASA2','NASA3','NASA4','NASA5']:
    for (pid,arm,test),v in questionnaire.groupby(['id','condition','scenario']):
        vv=v.set_index('Time')[field]
        if '12:30:00' in vv and '16:30:00' in vv:
            qrows.append(dict(id=pid,arm=arm,test=test,signal=field,morning=vv['12:30:00'],afternoon=vv['16:30:00'],response=vv['16:30:00']-vv['12:30:00']))
qdata=pd.DataFrame(qrows);qdata.to_csv(RESULTS/'questionnaire_responses.csv',index=False)
# Thermal vote differences are exploratory numeric-score analyses. They assume
# equally spaced categories, although the original responses are ordinal.
# Holm adjustment uses the three thermal outcomes as a separate family.
thermal=[('TQ1_scale','Thermal sensation'),('TQ2_scale','Thermal discomfort'),('TQ3_scale','Thermal preference')]
thermal_pairs={};thermal_rows=[];thermal_within=[];trng=np.random.default_rng(20261222)
env=day[day.signal=='ankle'].pivot(index='id',columns='test',values='temp_difference')
env['delta_temperature']=env.HS2-env.HS1
for field,title in thermal:
    z=qdata[qdata.signal==field].pivot_table(index=['id','arm'],columns='test',values='response').dropna().reset_index()
    z=z.merge(env[['delta_temperature']],on='id',validate='one_to_one');z['fr']=(z.arm=='FR').astype(float)
    thermal_pairs[field]=z;n=len(z);p_ref=z.HS1.mean();temp_ref=z.delta_temperature.mean()
    X=np.column_stack([np.ones(n),z.fr,z.HS1-p_ref,10*(z.delta_temperature-temp_ref)]);y=z.HS2.to_numpy();df=n-4
    assert np.linalg.matrix_rank(X)==4
    inv=np.linalg.inv(X.T@X);beta=inv@X.T@y;res=y-X@beta;h=np.sum((X@inv)*X,axis=1)
    cov=inv@(X.T@((res/(1-h))[:,None]**2*X))@inv;se=np.sqrt(cov[1,1]);crit=t.ppf(.975,df)
    fr=np.flatnonzero(z.arm=='FR');ac=np.flatnonzero(z.arm=='CC');nf=len(fr);na=len(ac);dof=n-2
    J=np.exp(gammaln(dof/2)-.5*np.log(dof/2)-gammaln((dof-1)/2))
    pool=np.sqrt(((nf-1)*np.var(y[fr],ddof=1)+(na-1)*np.var(y[ac],ddof=1))/dof)
    draws=np.concatenate([trng.choice(fr,(20000,nf)),trng.choice(ac,(20000,na))],axis=1)
    xb=X[draws];yb=y[draws];pb=z.HS1.to_numpy()[draws];sv=np.linalg.svd(xb,compute_uv=False)
    valid=sv[:,-1]>1e-10*sv[:,0];xb=xb[valid];yb=yb[valid];pb=pb[valid]
    xx=np.einsum('rni,rnj->rij',xb,xb);xy=np.einsum('rni,rn->ri',xb,yb);bb=np.linalg.solve(xx,xy[...,None])[:,:,0]
    sp=np.sqrt(((nf-1)*yb[:,:nf].var(axis=1,ddof=1)+(na-1)*yb[:,nf:].var(axis=1,ddof=1))/dof)
    gb=J*bb[sp>1e-12,1]/sp[sp>1e-12];glo,ghi=np.quantile(gb,[.025,.975])
    thermal_rows.append(dict(signal=field,n=n,FR=nf,AC=na,beta=beta[1],low=beta[1]-crit*se,high=beta[1]+crit*se,p=2*t.sf(abs(beta[1]/se),df),g=J*beta[1]/pool,g_low=glo,g_high=ghi,bootstrap_valid=len(gb)))
    for arm,ii,sl,indicator in [('FR',fr,slice(0,nf),1),('CC',ac,slice(nf,nf+na),0)]:
        ng=len(ii);d=ng-1;Jw=np.exp(gammaln(d/2)-.5*np.log(d/2)-gammaln((d-1)/2))
        sd=np.std(y[ii]-z.HS1.to_numpy()[ii],ddof=1);sdb=np.std((yb-pb)[:,sl],axis=1,ddof=1);ok=sdb>1e-12
        changes=bb[ok,0]+indicator*bb[ok,1]-p_ref;gbw=Jw*changes/sdb[ok]
        low,high=np.quantile(gbw,[.025,.975]);thermal_within.append(dict(signal=field,arm=arm,n=ng,adjusted_change=beta[0]+indicator*beta[1]-p_ref,adjusted_gz=Jw*(beta[0]+indicator*beta[1]-p_ref)/sd,low=low,high=high,bootstrap_valid=len(gbw),bootstrap_requested=20000))
thermal_result=pd.DataFrame(thermal_rows);thermal_result['holm_p']=np.nan
last=0
for j,(idx,row) in enumerate(thermal_result.sort_values('p').iterrows()):
    last=max(last,min(1,(len(thermal_result)-j)*row.p));thermal_result.loc[idx,'holm_p']=last
thermal_result.to_csv(RESULTS/'thermal_vote_ancova.csv',index=False)
thermal_within=pd.DataFrame(thermal_within);thermal_within.to_csv(RESULTS/'thermal_vote_within_arm.csv',index=False)
within_result=pd.concat([within_result,thermal_within],ignore_index=True)
fig,axes=plt.subplots(1,3,figsize=(17,6.2))
for ax,(field,title) in zip(axes,thermal):
    rr=thermal_result[thermal_result.signal==field].iloc[0]
    styled_panel(ax,thermal_pairs[field],title,'16:30 − 12:30 (SCORE POINTS)',rr,ordinal=True,unit='points')
fig.subplots_adjust(left=.055,right=.985,bottom=.22,top=.63,wspace=.31)
fig.savefig(FIGURES/'thermal_questionnaire.png',dpi=200,bbox_inches='tight');plt.close(fig)

task=[('NASA1','Mental demand'),('NASA2','Time pressure'),('NASA3','Performance: verify coding'),('NASA4','Stress / tension'),('NASA5','Alertness')]
fig,axes=plt.subplots(2,3,figsize=(16,11));axes=axes.ravel()
for ax,(field,title) in zip(axes,task):
    z=qdata[qdata.signal==field].pivot_table(index=['id','arm'],columns='test',values='response').dropna().reset_index()
    styled_panel(ax,z,title,'16:30 − 12:30 SCORE',ordinal=True)
axes[-1].axis('off');fig.subplots_adjust(left=.055,right=.98,bottom=.12,top=.94,wspace=.3,hspace=.6);fig.savefig(FIGURES/'task_and_mood_questionnaire.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(result[['signal','n','beta','low','high','holm_p','g']].round(4).to_string(index=False))

