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
def paired(num,title,keys,key,sub):
 n=len(keys);fig,axes=plt.subplots(1,n,figsize=(10.5 if n>1 else 7.5,5.35),squeeze=False)
 fig.subplots_adjust(left=.085 if n>1 else .145,right=.98 if n>1 else .94,top=.643,bottom=.20,wspace=.31)
 head(fig,num,title,sub)
 for ax,k in zip(axes[0],keys):
    m=model.loc[k];d=data[data.signal==k];name,unit=labels[k]
    ax.text(.5,1.30,name,transform=ax.transAxes,ha='center',size=13,weight='bold')
    fmt='.3f' if k in ['lnrmssd','CBT'] else '.2f'
    ax.text(.5,1.12,f'{m.beta:+{fmt}}   [{m.low:+{fmt}}, {m.high:+{fmt}}]',transform=ax.transAxes,ha='center',size=10.4,color=muted)
    ax.set_ylabel('Afternoon − morning ('+unit+')')
    ax.grid(axis='y',color=grid,lw=.6);ax.set_axisbelow(True);ax.axhline(0,color='#8792a2',lw=.85)
    for i,arm in enumerate(['FR','CC']):
        g=d[d.arm==arm].sort_values('id')
        vals=g[['HS1','HS2']].values
        xx=np.array([0.,1.])+i*2.15
        c=colors[i]
        for offset,y in zip(np.linspace(-.125,.125,len(g)),vals):
            ax.plot(xx+offset,y,color=c,lw=.85,alpha=.36)
            ax.scatter(xx+offset,y,color=c,marker='o' if i==0 else 's',s=20,linewidth=.4,edgecolor='white',zorder=3)
        ax.plot(xx,vals.mean(0),color=c,marker='D',ms=7,mfc='white',mew=1.7,lw=2.2,zorder=4)
        ax.text(xx.mean(),-.205,('FR' if i==0 else 'AC')+'   n = '+str(len(g)),ha='center',transform=ax.get_xaxis_transform(),weight='bold',color=c,size=11)
    ax.set_xticks([0,1,2.15,3.15],['PRE','POST']*2);ax.set_xlim(-.44,3.59)
    if k=='CBT':ax.set_ylim(-.2,.8)
    else:ax.margins(y=.10);ax.yaxis.set_major_locator(MaxNLocator(6,integer=k.startswith('TQ')))
 fig.text(.5,.028,'Thin lines connect individual responses. Open diamonds show observed means. Panel estimates give adjusted FR − AC with 95% CI.' if n>1 else 'Thin lines connect participants. Diamonds show means. Estimate is adjusted FR − AC with 95% CI.',ha='center',size=9.4,color=muted)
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
def course(num,title,metrics,subtitle):
 fig,axes=plt.subplots(len(metrics),2,figsize=(10.5,2.4+len(metrics)*2.65),squeeze=False,sharey='row')
 fig.subplots_adjust(left=.095,right=.98,top=.75 if len(metrics)==1 else .81,bottom=.235 if len(metrics)==1 else .13,wspace=.09,hspace=.53)
 head(fig,num,title,subtitle)
 for i,(signal,lab) in enumerate(metrics):
    for j,arm in enumerate(['FR','AC']):
        ax=axes[i,j]
        g=obs[(obs.signal==signal)&(obs.arm==arm)]
        if not i:ax.set_title(arm,weight='bold',size=12,color=colors[j])
        if not j:ax.set_ylabel(lab)
        ax.axvspan(90,180,color='#efedff')
        ax.axvspan(180,225,color='#f3ede3')
        ax.axvspan(315,405,color='#efedff')
        for p,offset in [('AM',0),('PM',225)]:
            for visit in ['PRE','POST']:
                v=g[(g.period==p)&(g.visit==visit)].groupby('bin').value.agg(['mean','count']).reindex(range(12))
                pre=visit=='PRE'
                xx=offset+7.5+15*np.arange(12)
                ax.plot(xx,v['mean'].where(v['count']>=3),ls='--' if pre else '-',marker='o' if pre else 's',mfc='white' if pre else colors[j],color=colors[j],ms=3.4,lw=1.35)
                for x,count in zip(xx,v['count'].fillna(0)):
                    ax.text(x,-.20 if pre else -.29,str(int(count)),ha='center',transform=ax.get_xaxis_transform(),size=7,color=muted)
        for tag,y in [('PRE',-.20),('POST',-.29)]:ax.text(-.012,y,tag,ha='right',transform=ax.transAxes,size=7)
        ax.set_xlim(0,405);ax.grid(axis='y',color=grid,lw=.6)
        ax.set_xticks([0,45,90,135,180,225,270,315,360,405],['−180','−135','−90','−45','0','13:30','14:15','15:00','15:45','16:30'],size=8)
 fig.text(.5,.015,'Minutes to lunch   /   afternoon clock time      •      Beige shows lunch. Counts below each panel give contributors per interval.',ha='center',size=9,color=muted)
 save(fig,num)
with PdfPages(F/'supplement_figures.pdf') as pdf:
 fig,axes=plt.subplots(2,2,figsize=(10.5,6.6),sharey=True)
 head(fig,'S1','Heat-test room conditions','Operative temperature proxy   /   Dashed lines show PRE. Solid lines show POST. Letters identify shared test sessions.')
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
 fig.text(.5,.035,'Minutes from recorded session start',ha='center');save(fig,'S1')
 note='15-minute means   /   Dashed circles show PRE, solid squares show POST. Violet shading marks the final 90 minutes.'
 course('S2','Peripheral temperature',[('ankle','Ankle (°C)'),('neck','Neck (°C)'),('DPG','DPG (°C)')],note)
 course('S3','Cardiac responses',[('HR','Heart rate (bpm)'),('lnRMSSD','lnRMSSD (ln(ms))')],note)
 course('S4','Core body temperature',[('CBT','CBT (°C)')],'Dashed circles show PRE, solid squares show POST. The CBT analysis uses all valid minutes, including those outside the violet bands.')
 paired('S5','Blood pressure',['sbp','dbp','map_est'],'S5','Final 90 minutes of each session   /   Estimated mean arterial pressure uses systolic and diastolic measurements.')
