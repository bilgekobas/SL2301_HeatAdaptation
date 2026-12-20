"""Private manuscript graphics. Run after paper_models.py."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
for font in Path('assets').glob('Oswald*.ttf'):font_manager.fontManager.addfont(str(font))
face='Oswald' if list(Path('assets').glob('Oswald*.ttf')) else 'DejaVu Sans'
ink='#20242e';violet='#5946d9';grid='#d9dee6';muted='#505d70'
colors=[ink,violet]
plt.rcParams.update({'font.size':10,'font.family':face,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
F=Path('figures/paper');F.mkdir(exist_ok=True)
data=pd.read_csv('results/paper_private.csv')
model=pd.read_csv('results/paper_models.csv').query("spec=='main'").set_index('signal')
labels={'ankle':('Ankle','°C'),'neck':('Neck','°C'),'DPG':('Ankle − neck','°C'),'hr':('Heart rate','bpm'),'lnrmssd':('lnRMSSD','ln(ms)'),'CBT':('Core temperature','°C'),'sbp':('Systolic BP','mmHg'),'dbp':('Diastolic BP','mmHg'),'map_est':('Estimated MAP','mmHg'),'pp':('Pulse pressure','mmHg'),'TQ1_scale':('Sensation','points'),'TQ2_scale':('Discomfort','points'),'TQ3_scale':('Preference','points')}
def head(fig,num,title,sub):
 fig.text(.055,.923,num,weight='bold',color=violet,size=14)
 fig.text(.119,.923,title,weight='bold',size=16)
 fig.text(.056,.855,sub,size=10,color=muted)
def save(fig,key):
 fig.savefig(F/(key+'.png'),dpi=320)
 fig.savefig(F/(key+'.pdf'))
 pdf.savefig(fig);plt.close(fig)
def protocol():
 fig=plt.figure(figsize=(10.5,5.25));head(fig,'01','Study design and heat tests','Randomized office exposures   /   Two arms from the three-arm study   /   14 participants analysed')
 ax=fig.add_axes([.055,.055,.89,.76]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
 def bar(x,y,w,h,t,c,bg,sz=11):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=bg))
    ax.text(x+w/2,y+h/2,t,color=c,ha='center',va='center',weight='bold',size=sz,linespacing=1.6)
 for x,n in [(0,'PRE'),(.805,'POST')]:bar(x,.56,.195,.34,n+' heat test\n31 °C target',ink,'#eaf0f6',12)
 for y,t,c in [(.75,'FR    /    Free-running office     •     n = 8',ink),(.56,'AC    /    Air-conditioned office     •     n = 6',violet)]:
    bar(.26,y,.48,.15,t,'white',c)
    for x in [.2,.745]:ax.annotate('',(x+.055,y+.075),(x,y+.075),arrowprops=dict(arrowstyle='->',color=muted))
 ax.text(.5,.965,'10 scheduled office days',ha='center',weight='bold',size=11)
 ax.text(0,.438,'Within each heat test',weight='bold',size=13)
 ax.text(1,.438,'Afternoon response  −  morning response',ha='right',size=11,color=muted)
 for x,t in [(0,'Morning'),(.575,'Afternoon')]:
    bar(x,.22,.21,.15,t,ink,'#edf1f6');bar(x+.21,.22,.215,.15,'Final 90 min',violet,'#e6e2fc')
 bar(.43,.22,.14,.15,'Lunch',ink,'#f3ede3')
 ax.text(0,.12,'Skin, ECG and blood pressure use the shaded final 90 minutes. Core temperature uses all valid minutes outside lunch.',size=10)
 ax.text(0,.025,'Thermal votes use 12:30 and 16:30. Session lengths varied. The timeline is schematic.',size=10,color=muted)
 save(fig,'01_protocol')
from scipy.stats import t
from scipy.special import gammaln
between=pd.concat([pd.read_csv('results/'+x+'.csv') for x in ['ancova_results','thermal_vote_ancova','derived_bp_ancova']]).set_index('signal')
within=pd.concat([pd.read_csv('results/'+x+'.csv') for x in ['adjusted_within_arm_effects','thermal_vote_within_arm','derived_bp_within_arm']]).set_index(['signal','arm'])
cb=pd.read_csv('results/cbt_standardized.csv').query("model=='full'").set_index('contrast')
def gradient_effect():
    d=data[data.signal=='DPG'].sort_values('arm',ascending=False)
    n=len(d);n1=sum(d.arm=='FR')
    def J(df):return np.exp(gammaln(df/2)-.5*np.log(df/2)-gammaln((df-1)/2))
    rng=np.random.default_rng(20261222)
    draw=np.c_[rng.integers(0,n1,(20000,n1)),rng.integers(n1,n,(20000,n-n1))]
    idx=np.vstack([np.arange(n),draw])
    X=np.c_[np.ones(n),d.arm.eq('FR'),d.HS1-d.HS1.mean(),10*(d.delta-d.delta.mean())][idx]
    ok=np.linalg.matrix_rank(X)==4
    X=X[ok];idx=idx[ok]
    y=d.HS2.to_numpy()[idx];p=d.HS1.to_numpy()[idx]
    b=(np.linalg.pinv(X)@y[...,None])[...,0]
    def stat(x,sd):
        values=x[sd>1e-12]/sd[sd>1e-12]
        return [values[0],*np.quantile(values[1:],[.025,.975])]
    sd=np.sqrt(((n1-1)*y[:,:n1].var(1,ddof=1)+(n-n1-1)*y[:,n1:].var(1,ddof=1))/(n-2))
    effects={'g':stat(J(n-2)*b[:,1],sd)}
    for arm,sl in [('FR',slice(None,n1)),('CC',slice(n1,None))]:
        effects[arm]=stat(J(y[:,sl].shape[1]-1)*(b[:,0]+(arm=='FR')*b[:,1]-d.HS1.mean()),(y-p)[:,sl].std(1,ddof=1))
    np.testing.assert_allclose(b[0,1],model.loc['DPG','beta'],atol=1e-9)
    return effects
dg=gradient_effect()
def effect(k,arm):
    if k=='DPG':return dg[arm]
    if k=='CBT':return cb.loc[arm,['estimate','low','high']].to_numpy()
    if arm=='g':return between.loc[k,['g','g_low','g_high']].to_numpy()
    return within.loc[(k,arm),['adjusted_gz','low','high']].to_numpy()
def bracket(ax,l,r,y):
    ax.plot([l,l,r,r],[y-.02,y,y,y-.02],lw=.95,transform=ax.get_xaxis_transform(),clip_on=False,color=ink)
def paired(num,title,keys,key,sub,spec="main"):
 n=len(keys);fig,axes=plt.subplots(1,n,figsize=({1:7.8,2:11,3:14.5}[n],7.25),squeeze=False)
 fig.subplots_adjust(left={1:.13,2:.08,3:.06}[n],right=.983 if n>1 else .94,top=.55,bottom=.18,wspace=.265)
 head(fig,num,title,sub)
 for ax,k in zip(axes[0],keys):
    m=model.loc[k];d=data[data.signal==k];name,unit=labels[k]
    thermal=k.startswith('TQ')
    if thermal:
        m=pd.read_csv("results/paper_models.csv").query('spec==@spec and signal==@k').iloc[0]
        allvotes=pd.read_csv("results/vote_pairs_private.csv").query('signal==@k')
        d=allvotes.query('spec==@spec')
    ax.text(.5,1.64,name,transform=ax.transAxes,ha='center',size=14,weight='bold')
    fmt='.3f' if k in ['lnrmssd','CBT'] else '.2f'
    pp=f'Holm p = {m.holm:.3f}' if np.isfinite(m.holm) else f'p = {m.p:.3f}'
    detail=pp
    if not thermal:
        ge,lo,hi=effect(k,'g')
        detail+=f'     g = {ge:+.2f} [{lo:+.2f}, {hi:+.2f}]'
    ax.text(.5,1.39,f'Adjusted FR − AC   {m.beta:+{fmt}} {unit}   [{m.low:+{fmt}}, {m.high:+{fmt}}]\n{detail}',transform=ax.transAxes,ha='center',size=10,linespacing=1.48)
    bracket(ax,.5,3.35,1.34)
    ax.set_ylabel('Afternoon − morning ('+unit+')')
    ax.grid(axis='y',color=grid,lw=.6);ax.set_axisbelow(True);ax.axhline(0,color='#8792a2',lw=.85)
    bounds=[0];items=[]
    for i,arm in enumerate(['FR','CC']):
        g=d[d.arm==arm].sort_values('id')
        vals=g[['HS1','HS2']].values
        xx=np.array([0.,1.])+i*2.85
        c=colors[i]
        ci=t.ppf(.975,len(g)-1)*vals.std(0,ddof=1)/np.sqrt(len(g))
        mu=vals.mean(0)
        bounds.extend(np.r_[vals.ravel(),mu-ci,mu+ci])
        for yy in vals:ax.plot(xx,yy,color=c,lw=.85,alpha=.34)
        for j,side in enumerate([-1,1]):
            items.append((xx[j],vals[:,j],g.id.to_numpy(),side,c))
            ax.scatter(np.repeat(xx[j],len(vals)),vals[:,j],color=c,marker='o' if j==0 else 's',s=24,linewidth=.4,edgecolor='white',zorder=3)
        ax.errorbar(xx,mu,yerr=ci,color=c,lw=2,elinewidth=1.45,capsize=4,marker='D',ms=6.5,mfc='white',mew=1.6,zorder=4)
        ax.text(xx.mean(),-.175,('FR' if i==0 else 'AC')+'   n = '+str(len(g)),ha='center',transform=ax.get_xaxis_transform(),weight='bold',color=c,size=11)
        if thermal:
            diff=vals[:,1]-vals[:,0]
            est=diff.mean()
            hw=t.ppf(.975,len(g)-1)*diff.std(ddof=1)/np.sqrt(len(g))
            label=f'Observed change {est:+.2f}\n[{est-hw:+.2f}, {est+hw:+.2f}]'
        else:
            ge,lo,hi=effect(k,arm)
            label=f'Adj. $g_z^*$ = {ge:+.2f}\n[{lo:+.2f}, {hi:+.2f}]'
        ax.text(xx.mean(),1.089,label,transform=ax.get_xaxis_transform(),ha='center',size=9.6,color=c,linespacing=1.4)
        bracket(ax,*xx,1.046)
    ax.set_xticks([0,1,2.85,3.85],['PRE','POST']*2);ax.set_xlim(-.81,4.66)
    if thermal:
        for _,group in allvotes.groupby(['arm','spec']):
            v=group[['HS1','HS2']].values
            h=t.ppf(.975,len(v)-1)*v.std(0,ddof=1)/np.sqrt(len(v))
            bounds.extend(np.r_[v.ravel(),v.mean(0)-h,v.mean(0)+h])
    span=np.ptp(bounds)
    l,u=(-.2,.8) if k=='CBT' else (min(bounds)-.09*span,max(bounds)+.09*span)
    assert l<=min(bounds) and u>=max(bounds)
    ax.set_ylim(l,u)
    if k!='CBT':ax.yaxis.set_major_locator(MaxNLocator(6,integer=k.startswith('TQ')))
    for x,vals,ids,side,c in items:
        idx=np.argsort(vals,kind='stable')
        gap=(u-l)*.063
        a=vals[idx]
        y=np.maximum.accumulate(a-gap*np.arange(len(a)))+gap*np.arange(len(a))
        y-=np.clip(np.mean(y-a),max(0,y[-1]-u+.024*(u-l)),y[0]-l-.024*(u-l))
        for pid,v,yy in zip(ids[idx],a,y):
            ax.annotate(pid,(x,v),xytext=(x+.31*side,yy),ha='right' if side<0 else 'left',va='center',fontsize=8.6,color=c,bbox=dict(facecolor='white',edgecolor='none',pad=.06),arrowprops=dict(arrowstyle='-',lw=.5,color=c,alpha=.55,shrinkB=3),zorder=3)
 fig.text(.5,.026,'Diamonds and bars show means and 95% CIs. Lower brackets show observed POST − PRE changes with paired 95% CIs.' if thermal else 'Diamonds and bars show means and 95% CIs. Brackets show adjusted estimates with 95% CIs.',ha='center',size=9.5,color=muted)
 save(fig,key)
with PdfPages(F/'main_figures.pdf') as pdf:
 protocol()
 paired('02','Peripheral temperature',['ankle','neck','DPG'],'02_skin','Final 90 minutes of each session   /   The gradient uses simultaneous ankle and neck readings.')
 paired('03','Cardiac responses',['hr','lnrmssd'],'03_cardiac','Final 90 minutes of each session   /   Eligible sedentary five-minute ECG epochs.')
 paired('04','Core body temperature',['CBT'],'04_core','All valid minutes in each session after screening for potential drinking artefacts.')
 paired('05','Thermal perception',['TQ1_scale','TQ2_scale','TQ3_scale'],'05_votes','16:30 minus 12:30 score   /   Positive values indicate warmer sensation, more discomfort or a shift toward preferring warmth.')
# Time courses for the paired cohorts.
import os
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t
root=Path('.')
d=root/'data'
s=pd.read_csv(d/'sessions.csv')
ref=pd.read_csv(root/'results/participant_day_summaries.csv')
skin=pd.read_csv(d/'skin_processed.csv')
def mins(x):
    h,m=map(int,x.split(':')[:2])
    return h*60+m
skin['minute']=skin.time.map(mins)
skin=skin.drop_duplicates(['part_id','scenario','date','minute'])
for site in ['ankle','neck']:
    skin[site]=skin['skin_temp_'+site].where(skin.is_ok_not_break.eq('ok')&skin['is_ok_consecutive_'+site].eq('ok'))
skin['DPG']=skin.ankle-skin.neck
h=pd.read_csv(d/'hrv_processed.csv')
time=pd.to_datetime(h.datetime_start,utc=True).dt.tz_convert('Europe/Berlin')
h['minute']=time.dt.hour*60+time.dt.minute
h=h[(h.minute%5==0)&h.is_ok_session.eq('ok')&h.is_ok_sedentary.eq('ok')].copy()
h['HR']=h.bpm_mean
h['lnRMSSD']=np.log(h.hrv_rmssd.where(h.hrv_rmssd>0))
assert not h.duplicated(['part_id','scenario','minute']).any()
cl=pd.read_csv(d/'cbt_minutes.csv')
cl['CBT']=cl.temperature.mask(cl.recovery)
signals=['ankle','DPG','HR','lnRMSSD','neck','CBT','top']
rows=[];periods=[];pieces=[]
for r in s.itertuples():
    start,ls,le,end=map(mins,[r.session_start,r.lunch_start,r.lunch_end,r.session_end])
    assert end==990 and ls-start<=180 and end-le<=180
    for sig in signals:
        ecg=sig in signals[2:4]
        a=h if ecg else skin[skin.date==r.date]
        if sig not in ['DPG','CBT','top']:
            pair=ref[(ref.id==r.id)&(ref.signal==sig.lower())]
            if pair.response.count()!=2: continue
            test=pair[pair.test==r.scenario].iloc[0]
        if sig in ['CBT','top']:a=cl.rename(columns={'id':'part_id'})
        v=a[(a.part_id==r.id)&(a.scenario==r.scenario)].set_index('minute')[sig].dropna()
        L=5 if ecg else 1
        tag=dict(id=r.id,arm='AC' if r.condition=='CC' else 'FR',visit='PRE' if r.scenario=='HS1' else 'POST',signal=sig)
        for period,l,u in [('AM',start,ls),('PM',le,end)]:
            z=v[(v.index>=l)&(v.index+L<=u)]
            if sig!='top':
                def block(i,length):
                    w=z[(z.index>=l+i)&(z.index+L<=l+i+length)]
                    return w.mean() if len(w)*L>=length/2 else np.nan
                base=block(0,30)
                if np.isfinite(base):
                    for i in [0]+list(range(30,u-l-14,15)):
                        pieces.append(dict(**tag,period=period,bin=i,change=0. if i==0 else block(i,15)-base))
            exact=z[z.index>=u-90]
            if sig not in ['DPG','CBT','top']:
                assert np.isclose(exact.mean(),test.mor_mean if period=='AM' else test.aft_mean)
            elif sig=='DPG':assert len(exact)>=15
            periods.append(dict(**tag,period=period,value=exact.mean(),n=len(exact)))
            for width in [15]:
                bins=((z.index+L/2-u+180)//width).astype(int)
                for k,sub in z.groupby(bins):
                    rows.append(dict(**tag,period=period,width=width,bin=int(k),value=sub.mean(),samples=len(sub)))

obs=pd.DataFrame(rows)
obs.to_csv('results/paper_bins_private.csv',index=False)
pd.DataFrame(periods).to_csv('results/paper_coverage_private.csv',index=False)
paired_bins=pd.DataFrame(pieces).pivot(index=['id','signal','arm','period','bin'],columns='visit',values='change').dropna().reset_index()
rel=paired_bins.melt(id_vars=['id','signal','arm','period','bin'],value_vars=['PRE','POST'],var_name='visit',value_name='value')
rel.to_csv('results/paper_relative_private.csv',index=False)
def course(num,title,metrics,subtitle,relative=False):
 fig,axes=plt.subplots(len(metrics),2,figsize=(10.5,2.4+len(metrics)*2.65),squeeze=False,sharey='row')
 fig.subplots_adjust(left=.095,right=.98,top=.75 if len(metrics)==1 else .81,bottom=.235 if len(metrics)==1 else .13,wspace=.09,hspace=.53)
 head(fig,num,title,subtitle)
 for i,(signal,lab) in enumerate(metrics):
    for j,arm in enumerate(['FR','AC']):
        ax=axes[i,j]
        frame=rel if relative else obs
        g=frame[(frame.signal==signal)&(frame.arm==arm)]
        if not i:ax.set_title(arm,weight='bold',size=12,color=colors[j])
        if not j:ax.set_ylabel(lab)
        if relative:ax.axhline(0,color='#8792a2',lw=.8)
        else:ax.axvspan(90,180,color='#efedff')
        ax.axvspan(180,225,color='#f3ede3')
        if not relative:ax.axvspan(315,405,color='#efedff')
        for p,offset in [('AM',0),('PM',225)]:
            for visit in ['PRE','POST']:
                bins=[0]+list(range(30,180,15)) if relative else list(range(12))
                v=g[(g.period==p)&(g.visit==visit)].groupby('bin').value.agg(['mean','count','std']).reindex(bins)
                pre=visit=='PRE'
                xx=offset+(np.r_[15,np.arange(37.5,180,15)] if relative else 7.5+15*np.arange(12))
                y=v['mean'].where(v['count']>=3)
                err=t.ppf(.975,v['count']-1)*v['std']/np.sqrt(v['count'])
                ax.errorbar(xx+(-1.35 if pre else 1.35),y,yerr=err,fmt='none',ecolor=colors[j],alpha=.43,elinewidth=.8,capsize=1.5)
                ax.plot(xx+(-1.35 if pre else 1.35),y,ls='--' if pre else '-',marker='o' if pre else 's',mfc='white' if pre else colors[j],color=colors[j],ms=3.4,lw=1.35)
                for x,count in zip(xx,v['count'].fillna(0)):
                    ax.text(x,-.20 if pre else -.29,str(int(count)),ha='center',transform=ax.get_xaxis_transform(),size=7,color=muted)
        for tag,y in [('PRE',-.20),('POST',-.29)]:ax.text(-.012,y,tag,ha='right',transform=ax.transAxes,size=7)
        ax.set_xlim(0,405);ax.grid(axis='y',color=grid,lw=.6)
        if relative:ax.set_xticks([15,45,90,135,180,240,270,315,360,405],['Ref.','45','90','135','180']*2,size=8)
        else:ax.set_xticks([0,45,90,135,180,225,270,315,360,405],['−180','−135','−90','−45','0','13:30','14:15','15:00','15:45','16:30'],size=8)
 fig.text(.5,.015,('Minutes from morning start   /   minutes from return after lunch' if relative else 'Minutes to lunch   /   afternoon clock time')+'    •    Bars show 95% CIs. Counts give contributors per interval.',ha='center',size=9,color=muted)
 save(fig,num)
def probability_plot():
 events=pd.read_csv('results/vote_events.csv')
 names=['Sensation','Discomfort','Preference']
 fig,axs=plt.subplots(1,3,figsize=(14,6.45),sharey=True)
 fig.subplots_adjust(left=.115,right=.98,top=.75,bottom=.18,wspace=.13)
 fig.text(.04,.91,'S7',size=17,color=violet,weight='bold')
 fig.text(.09,.91,'Thermal votes   /   Estimated probabilities',weight='bold',size=19)
 fig.text(.04,.84,'Dots show model predictions with approximate 95% intervals. Fractions give observed counts.',size=12)
 for k,ax in enumerate(axs):
  ax.set_title(['Warm or hot','Uncomfortable or worse','Would prefer cooler'][k],weight='bold',size=15,pad=14)
  ax.set_xlim(-2,102);ax.set_xticks(np.arange(0,101,25),[f'{i}%' for i in range(0,101,25)])
  ax.grid(axis='x',color='#dfe3ed',lw=.8);ax.set_ylim(-1.85,8.1)
  for line in [.75,3.25,5.75]:ax.axhline(line,color='#dfe3ed',lw=.8)
  for i in range(8):
     arm='FR' if i>=4 else 'AC';visit='PRE' if i%4<2 else 'POST';time='12:30' if i%2==0 else '16:30'
     r=events[(events.outcome==names[k])&(events.arm==arm)&(events.visit==visit)&(events.time==time)].iloc[0]
     pr,lo,hi,count=r.pred,r.low,r.high,int(r.observed)
     y=7.65-((i+4)%8//2)*2.5-(i%2)
     c=colors[int(i<4)]
     ax.plot([lo*100,hi*100],[y,y],lw=1.6,color=c)
     ax.plot(pr*100,y,marker='o' if i%2==0 else 's',mfc=c if i%2 else 'white',color=c,mew=1.5,ms=7)
     ax.text(np.clip(pr*100,15,85),y-.33,f'{pr:.0%}   ({count}/{int(r.n)})',ha='center',va='center',color=c,size=10)
     if k==0:ax.text(-6,y,arm+'   '+visit+'    '+time,ha='right',va='center',color=c,size=10)
  ax.set_yticks([])
 fig.text(.04,.055,'Predictions average over participant differences and use the pooled temperature for each visit and time. The three thresholds summarize the full ordinal models.',size=10.6,color='#465670')
 save(fig,'S7')

with PdfPages(F/'supplement_figures.pdf') as pdf:
 room=[]
 for date,group in s.groupby('date'):
    r=group.iloc[0]
    v=cl[(cl.id.isin(group.id))&(cl.scenario==r.scenario)].pivot(index='minute',columns='id',values='top')
    assert v.nunique(axis=1).max()<=1
    for per,l,u in [('Morning',r.session_start,r.lunch_start),('Afternoon',r.lunch_end,r.session_end)]:
        for i in range(mins(l),mins(u)-4,5):
            x=v.iloc[:,0].reindex(range(i,i+5))
            if x.count()>=3:room.append(dict(day=date,visit='PRE' if r.scenario=='HS1' else 'POST',period=per,minute=i-mins(l)+2.5,value=x.mean()))
 daily=pd.DataFrame(room)
 avg=daily.groupby(['visit','period','minute']).value.agg(['mean','min','max','count']).reset_index()
 avg.to_csv('results/paper_room_average.csv',index=False)
 fig,axes=plt.subplots(1,2,figsize=(10.5,5.25),sharey=True)
 head(fig,'S1','Mean heat-test conditions','Each day contributes equally. The shaded range spans the recorded day means in each five-minute interval.')
 fig.subplots_adjust(left=.085,right=.97,top=.74,bottom=.235,wspace=.10)
 for j,per in enumerate(['Morning','Afternoon']):
    ax=axes[j];ax.set_title(per,weight='bold',size=12)
    if not j:ax.set_ylabel('Operative temperature proxy (°C)')
    for b,visit in enumerate(['PRE','POST']):
        r=avg[(avg.period==per)&(avg.visit==visit)].set_index('minute').reindex(np.arange(2.5,180,5))
        c=colors[b]
        ax.fill_between(r.index,r['min'],r['max'],color=c,alpha=.105)
        ax.plot(r.index,r['mean'],color=c,ls='--' if b==0 else '-',lw=1.8,label=visit+('   3 days' if b==0 else '   2 days'))
        for x,y in zip(r.index,r['count'].fillna(0)):
            ax.text(x,-.17-b*.082,str(int(y)),ha='center',transform=ax.get_xaxis_transform(),size=6.6,color=c)
        ax.text(-.02,-.17-b*.082,visit,ha='right',transform=ax.transAxes,size=7,color=c)
    ax.set_xticks(range(0,181,30));ax.set_xlim(0,180);ax.grid(axis='y',color=grid)
 axes[0].legend(frameon=False,loc='upper left',ncol=2)
 fig.text(.5,.038,'Minutes from session start    •    Counts show contributing days. Shorter tests end earlier.',ha='center',size=10,color=muted)
 save(fig,'S1')
 fig,axes=plt.subplots(2,2,figsize=(10.5,6.6),sharey=True)
 head(fig,'S1b','Heat-test room conditions','Operative temperature proxy   /   Dashed lines show PRE. Solid lines show POST. Letters identify shared test sessions.')
 fig.subplots_adjust(left=.09,right=.98,top=.755,bottom=.135,hspace=.44,wspace=.10)
 for idx,(date,group) in enumerate(s.groupby('date')):
    r=group.iloc[0];v=cl[(cl.id==r.id)&(cl.scenario==r.scenario)].set_index('minute').top
    for j,(l,u) in enumerate([(r.session_start,r.lunch_start),(r.lunch_end,r.session_end)]):
        ax=axes[int(idx>2),j];z=v.reindex(range(mins(l),mins(u)))
        ax.plot(np.arange(len(z)),z.values,color=[ink,violet,'#ac540f',violet,ink][idx],ls='--' if idx<3 else '-',lw=1.35,label=chr(65+idx)+'   '+str(sum(group.condition=='FR'))+' FR / '+str(sum(group.condition=='CC'))+' AC')
        ax.grid(axis='y',color=grid);ax.set_xlim(0,180);ax.set_xticks(range(0,181,30))
        if not j:ax.set_ylabel(('PRE' if idx<3 else 'POST')+'   (°C)')
        if idx<3:ax.set_title(['Morning','Afternoon'][j],weight='bold')
        if not j:ax.legend(frameon=False,ncol=3,loc='lower center',fontsize=8)
 fig.text(.5,.035,'Minutes from recorded session start',ha='center');save(fig,'S1b')
 note='15-minute means   /   Dashed circles show PRE, solid squares show POST. Violet shading marks the final 90 minutes.'
 course('S2','Peripheral temperature',[('ankle','Ankle (°C)'),('neck','Neck (°C)'),('DPG','DPG (°C)')],note)
 course('S2b','Peripheral temperature change',[('ankle','$\\Delta$ ankle (°C)'),('neck','$\\Delta$ neck (°C)'),('DPG','$\\Delta$ DPG (°C)')],'Reference = first 30 minutes of each session. Dashed circles show PRE, solid squares show POST. Each interval uses paired visits.',True)
 course('S3','Cardiac responses',[('HR','Heart rate (bpm)'),('lnRMSSD','lnRMSSD (ln(ms))')],note)
 course('S3b','Cardiac response change',[('HR','$\\Delta$ HR (bpm)'),('lnRMSSD','$\\Delta$ lnRMSSD')],'Reference = first 30 minutes of each session. Dashed circles show PRE, solid squares show POST. Each interval uses paired visits.',True)
 course('S4','Core body temperature',[('CBT','CBT (°C)')],'Dashed circles show PRE, solid squares show POST. The CBT analysis uses all valid minutes, including those outside the violet bands.')
 course('S4b','Core temperature change',[('CBT','$\\Delta$ CBT (°C)')],'Reference = first 30 minutes of each session. Dashed circles show PRE, solid squares show POST. Each interval uses paired visits.',True)
 paired('S5','Blood pressure',['sbp','dbp','map_est'],'S5','Final 90 minutes of each session   /   Estimated mean arterial pressure uses systolic and diastolic measurements.')
 paired('S6','Thermal perception   /   Two morning votes',['TQ1_scale','TQ2_scale','TQ3_scale'],'S6','16:30 minus the mean of 10:30 and 12:30 at each visit   /   Same 90-minute temperature adjustment',spec='average')
 probability_plot()
