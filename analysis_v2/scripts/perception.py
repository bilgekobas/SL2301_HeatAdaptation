"""Build the Figure 6 analysis and private supplementary scatterplots from the manuscript inputs."""
from pypdf import PdfWriter
from pathlib import Path

import pandas as pd,numpy as np
from scipy.stats import rankdata,spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
J=Path(__file__).resolve().parents[1]
R=J/'results'
F=J/'figures/paper'
def analyse(Q,word,suffix):
    files=['paper_private','participant_day_summaries','questionnaire_responses']
    p,d,q=[pd.read_csv(R/(f+'.csv')) for f in files]
    idx=['id','arm']
    z=p[p.signal.isin(['ankle','DPG','hr','lnrmssd','CBT',Q])].pivot(index=idx,columns='signal',values=['HS1','HS2','delta'])
    data=pd.DataFrame(index=z.index)
    for var in z.HS1:
        for t,col in [('pre','HS1'),('post','HS2')]:data[var+'_'+t]=z[col][var]
        data[var]=z.HS2[var]-z.HS1[var]
        data[var+'_env']=z.delta[var]
    for df,var,cols in [(d,'ankle',['mor_mean','aft_mean']),(q,Q,['morning','afternoon'])]:
        for k,c in zip(['am','pm'],cols):
            w=df[df.signal==var].pivot(index=idx,columns='test',values=c)
            for t,h in [('pre','HS1'),('post','HS2')]:data[var+'_'+k+'_'+t]=w[h]
            data[var+'_'+k]=w.HS2-w.HS1
        for t in ['_pre','_post','']:
            np.testing.assert_allclose(data[var+'_pm'+t]-data[var+'_am'+t],data[var+t],atol=1.e-9)
    data=data.reset_index().replace({'arm':{'CC':'AC'}})
    assert len(data)==data.id.nunique()==14 and data.hr.count()==data.lnrmssd.count()==13
    for period,field in [('am','mor_top'),('pm','aft_top')]:
        E=d.query("signal=='ankle'").pivot(index='id',columns='test',values=field)
        for t,h in [('_pre','HS1'),('_post','HS2')]:data['room_'+period+t]=data.id.map(E[h])
        data['room_'+period]=data.id.map(E.HS2-E.HS1)
        if period=='pm':
            np.testing.assert_allclose(data.room_pm-data.room_am,data.ankle_env,atol=1e-8)
    data.to_csv(R/f'{word}_individual_private.csv',index=False)
    
    names={'ankle':'Ankle','DPG':'Ankle minus neck','hr':'Heart rate','lnrmssd':'lnRMSSD','CBT':'Core temperature'}
    units=['°C','°C','bpm','ln(ms)','°C']
    panels=[[(x,Q,n,u) for (x,n),u in zip(names.items(),units)]]
    for t,v in [('_pre','PRE'),('_post','POST'),('','Change')]:
        panels.append([('ankle_am'+t,Q+'_am'+t,v+'   /   Morning','°C'),('ankle_pm'+t,Q+'_pm'+t,v+'   /   Afternoon','°C'),('ankle'+t,Q+t,v+'   /   Afternoon − morning','°C')])
    extras=[('ankle_'+k+t,Q+t,'component','°C') for t in ['_pre','_post',''] for k in ['am','pm']]
    def residual(v,A):
        return v-A@np.linalg.lstsq(A,v,rcond=None)[0]
    def norm(v):return v/np.linalg.norm(v)
    def calc(g):
        x,y=rankdata(g.x),rankdata(g.y)
        A=np.c_[np.ones(len(g)),(g.arm=='FR').astype(float)]
        return norm(residual(x,A)),norm(residual(y,A))
    rng=np.random.default_rng(2305)
    rows=[];loo=[];seen=set()
    for a,b,_,_ in sum(panels,[])+extras:
        if (a,b) in seen:continue
        seen.add((a,b))
        g=data[['id','arm',a,b]].dropna().copy()
        g.columns=['id','arm','x','y']
        u,v=calc(g);rho=u@v
        rr=lambda j:spearmanr(j.x,j.y).statistic
        by=[g[g.arm==arm] for arm in ['FR','AC']]
        B=99999
        null=np.zeros(B)
        for i in [np.where(g.arm==arm)[0] for arm in ['FR','AC']]:
            null+=rng.permuted(np.broadcast_to(v[i],(B,len(i))),axis=1)@u[i]
        prob=(1+sum(abs(null)>=abs(rho)-1.e-10))/(1+B)
        checks=[]
        for j in g.index:
            r,s=calc(g.drop(j));checks.append(r@s)
            loo.append([a,b,g.loc[j,'id'],checks[-1]])
        adj=np.nan
        if a in names:
            A=np.c_[np.ones(len(g)),(g.arm=='FR').astype(float),rankdata(data.loc[g.index,a+'_env'])]
            adj=norm(residual(u,A))@norm(residual(v,A))
        elif (a.startswith('ankle_am') or a.startswith('ankle_pm')) and b.startswith((Q+'_am',Q+'_pm')):
            A=np.c_[np.ones(len(g)),(g.arm=='FR').astype(float),rankdata(data.loc[g.index,a.replace('ankle','room')])]
            adj=norm(residual(u,A))@norm(residual(v,A))
        rows.append([a,b,len(g),rr(g),rr(by[0]),rr(by[1]),rho,prob,min(checks),max(checks),adj])
    out=pd.DataFrame(rows,columns=['x','y','n','pooled','FR','AC','arm_partial','p_perm','loo_min','loo_max','arm_temp_partial'])
    out['holm_all']=multipletests(out.p_perm,method='holm')[1]
    out.loc[:4,'holm_five']=multipletests(out.p_perm[:5],method='holm')[1]
    out.to_csv(R/f'{word}_associations.csv',index=False)
    pd.DataFrame(loo,columns=['x','y','omitted','arm_partial']).to_csv(R/f'{word}_leave_one_out_private.csv',index=False)
    
    
    # Recalculate the five correlations using alternate morning vote references.
    v=pd.read_csv(R/'vote_pairs_private.csv').query("signal==@Q").set_index(['id','spec'])
    refs=[]
    for spec in ['main','early','average']:
        h=v.xs(spec,level='spec')
        s=data.id.map(h.HS2-h.HS1)
        if spec=='main':np.testing.assert_allclose(s,data[Q])
        for a in names:
            g=data[['arm',a]].rename(columns={a:'x'}).assign(y=s).dropna()
            u,w=calc(g)
            refs.append([a,spec,len(g),u@w])
    ref=pd.DataFrame(refs,columns=['signal','reference','n','arm_partial'])
    ref.to_csv(R/f'{word}_reference_checks.csv',index=False)
    print(ref.pivot(index='signal',columns='reference',values='arm_partial'))
    
    for f in (J/'assets').glob('Oswald*.ttf'):font_manager.fontManager.addfont(str(f))
    ink='#20242e';violet='#5946d9';grid='#d9dee6';muted='#505d70'
    colors={'AC':violet,'FR':ink}
    plt.rcParams.update({'font.size':11,'font.family':'Oswald' if list((J/'assets').glob('Oswald*.ttf')) else 'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
    def limits(v):
        lo,hi=np.nanmin(v),np.nanmax(v)
        return lo-.17*(hi-lo),hi+.17*(hi-lo)
    def plot(ax,item,page,i):
        a,b,title,unit=item
        row=out[(out.x==a)&(out.y==b)].iloc[0]
        g=data[['id','arm',a,b]].dropna()
        vals=g[[a,b]].values
        ax.set_xlim(*limits(vals[:,0]))
        ax.set_ylim(-1.6,3.6)
        if page==2:
            if i%3<2:
                ax.set_xlim(*limits(data[['ankle_'+k+'_'+t for k in ['am','pm'] for t in ['pre','post']]].values))
                ax.set_ylim(-.6,4.6)
            else:
                ax.set_xlim(*limits(data[['ankle_pre','ankle_post']].values))
                ax.set_ylim(-1.6,3.6)
        if page==3:ax.set_ylim(*limits(data[[z[1] for z in panels[3]]].values))
        lo,hi=ax.get_ylim()
        ax.set_ylim(min(lo,vals[:,1].min()-.6),max(hi,vals[:,1].max()+.6))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(color=grid,lw=.6)
        for k,lim in [(ax.axhline,ax.get_ylim()),(ax.axvline,ax.get_xlim())]:
            if lim[0]<0<lim[1]:k(0,color='#939eb0',lw=.9)
        ax.text(0,1.19,title,transform=ax.transAxes,weight='bold',size=14)
        ax.text(0,1.06,f'Arm-adjusted r = {row.arm_partial:+.2f}     p = {row.p_perm:.3f}     n = {row.n}',transform=ax.transAxes,size=10,color=muted)
        ax.set_xlabel(('Change in response' if page==1 else ('Ankle temperature' if page==2 else 'Change in ankle temperature'))+' ('+unit+')')
        ax.set_ylabel(('Change in '+word+' response' if page==1 else (word.title() if page==2 else 'Change in '+word+''))+' (points)')
        # Place labels in physical coordinates. Preserve true point locations.
        W,H=ax.get_window_extent().size*72/ax.figure.dpi
        points=(ax.transData.transform(vals)-ax.bbox.min)*72/ax.figure.dpi
        labels=[]
        for (pid,arm,x,y),pt in zip(g.itertuples(index=False,name=None),points):
            c=colors[arm]
            ax.plot(x,y,'o' if arm=='FR' else 's',ms=6,mec='white',mew=.7,color=c,zorder=4)
            opts=[]
            for dist in [11,17,25,33,41]:
                for dx,dy in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)]:
                    off=np.array([(dist+4)*dx,dist*dy])
                    pos=pt+off
                    if not (9<pos[0]<W-9 and 5<pos[1]<H-5):continue
                    score=np.linalg.norm(off)
                    score+=100*np.sum(np.all(abs(points-pos)<[12,8],axis=1))
                    if labels:score+=200*np.sum(np.all(abs(np.array(labels)-pos)<[18,11],axis=1))
                    opts.append((score,off))
            score,off=min(opts,key=lambda z:z[0])
            labels.append(pt+off)
            ax.annotate(pid,(x,y),xytext=off,textcoords='offset points',ha='center',va='center',color=c,size=8.7,arrowprops=dict(arrowstyle='-',color=c,alpha=.55,lw=.6,shrinkB=3,shrinkA=0),bbox=dict(facecolor='white',alpha=.86,edgecolor='none',pad=.05))
    groups=[panels[0],panels[1]+panels[2],panels[3]]
    with PdfPages(F/f'{word}_scatterplots.pdf') as pdf:
     for page,items in enumerate(groups,1):
        h=9.4 if page<3 else 5.35
        fig,axes=plt.subplots(2 if page<3 else 1,3,figsize=(14,h))
        fig.subplots_adjust(left=.065,right=.981,top=1-1.82/h,bottom=.88/h,wspace=.265,hspace=.77)
        title=['Physiology and '+word+'   /   Change in the daily response','Ankle temperature and '+word+'   /   PRE and POST','Ankle temperature and '+word+'   /   Change from PRE to POST'][page-1]
        sub=['Both axes show POST minus PRE in the afternoon − morning difference. Higher points indicate a greater increase in '+word+'.','Morning and afternoon panels pair session means with the 12:30 and 16:30 votes. The right column compares daily differences.','Each point shows the change in one participant’s temperature and vote. The right panel shows the change in the daily differences.'][page-1]
        fig.text(.044,1-.42/h,f'S{page+7}{suffix}',color=violet,size=17,weight='bold')
        fig.text(.102,1-.42/h,title,size=17,weight='bold')
        fig.text(.044,1-.78/h,sub,size=11,color=muted)
        for j,(arm,c) in enumerate(colors.items()):
            x=.936-j*.072
            fig.add_artist(plt.Line2D([x],[1-.355/h],transform=fig.transFigure,marker='o' if arm=='FR' else 's',color=c,ls='none',ms=7))
            fig.text(x+.011,1-.415/h,arm,color=c,weight='bold',size=12)
        for i,item in enumerate(items):plot(axes.flat[i],item,page,i)
        if page==1:
            ax=axes.flat[-1];ax.axis('off')
            ax.text(.02,1.17,'Rank correlations by arm',transform=ax.transAxes,weight='bold',size=14)
            for j,(name,fr,ac) in enumerate([('Measure','FR','AC')]+[(names[r.x],f'{r.FR:+.2f}',f'{r.AC:+.2f}') for r in out.iloc[:5].itertuples()]):
                y=1-j*.16
                for x,t,c in [(.02,name,ink),(.68,fr,ink),(.89,ac,violet)]:ax.text(x,y,t,color=c,size=11,weight='bold' if j==0 else 'normal',transform=ax.transAxes)
                ax.plot([.02,.99],[y-.05]*2,color=grid,lw=.7,transform=ax.transAxes)
        fig.text(.044,.12/h,'Arm-adjusted rank correlations use pooled ranks centred within each arm. Two-sided permutation p values are uncorrected. No association survived Holm correction.',size=10,color=muted)
        fig.savefig(F/f'S{page+7}{suffix}.png',dpi=260)
        fig.savefig(F/f'S{page+7}{suffix}.pdf')
        pdf.savefig(fig);plt.close(fig)
    
    return data,out,names,calc
disc,discres,_,_=analyse('TQ2_scale','discomfort','')
data,out,names,calc=analyse('TQ1_scale','sensation','b')
assert list(disc.id)==list(data.id)
def boot(X,Y,arm):
    def ranks(x):
        r=rankdata(x,axis=1)
        for tag in ['AC','FR']:
            r[:,arm==tag]-=r[:,arm==tag].mean(axis=1,keepdims=True)
        return r/np.linalg.norm(r,axis=1,keepdims=True)
    smp=np.column_stack([rng.choice(np.where(arm==tag)[0],(20000,sum(arm==tag))) for tag in ['FR','AC']])
    tags=np.array(['FR']*sum(arm=='FR')+['AC']*sum(arm=='AC'))
    arm=tags
    with np.errstate(invalid='ignore'):
        return (ranks(X[smp])*ranks(Y[smp])).sum(axis=1)
rows=[];diffs=[]
for a in [*names,'ankle_pm']:
    tag='_pm' if a=='ankle_pm' else ''
    samples=[]
    for label,frame,vote,table in [('Sensation',data,'TQ1_scale',out),('Discomfort',disc,'TQ2_scale',discres)]:
        k=vote+tag
        sub=frame[['id','arm',a,k]].dropna().copy()
        sub.columns=['id','arm','x','y']
        r=table[(table.x==a)&(table.y==k)].iloc[0]
        u,w=calc(sub)
        np.testing.assert_allclose(r.arm_partial,u@w)
        rng=np.random.default_rng(905)
        arr=boot(sub.x.values,sub.y.values,sub.arm.values)
        samples.append(arr)
        l,h=np.nanpercentile(arr,[2.5,97.5])
        rows.append([a,label,len(sub),r.arm_partial,l,h,r.p_perm,np.isfinite(arr).sum()])
    diff=samples[0]-samples[1]
    diffs.append([a,rows[-2][3]-rows[-1][3],*np.nanpercentile(diff,[2.5,97.5]),np.isfinite(diff).sum()])
pd.DataFrame(diffs,columns=['measure','sensation_minus_discomfort','low','high','valid_draws']).to_csv(R/'perception_paired_differences.csv',index=False)
b=pd.DataFrame(rows,columns=['measure','vote','n','rho','low','high','p_perm','valid_draws'])
b['holm12']=multipletests(b.p_perm,method='holm')[1]
print('Verified estimates')
b.to_csv(R/'perception_comparison.csv',index=False)
for f in (J/'assets').glob('Oswald*.ttf'):font_manager.fontManager.addfont(str(f))
ink='#20242e';violet='#5946d9';grid='#d9dee6';muted='#505d70'
plt.rcParams.update({'font.size':11,'font.family':'Oswald' if list((J/'assets').glob('Oswald*.ttf')) else 'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
fig=plt.figure(figsize=(12,6.6))
fig.text(.04,.929,'06',color=violet,size=17,weight='bold')
fig.text(.089,.929,'Physiological changes and thermal perception',size=19,weight='bold')
fig.text(.04,.867,'Each participant contributes one POST minus PRE change. Estimates account for office assignment.',size=12,color=muted)
for j,(vote,c) in enumerate([('Sensation',ink),('Discomfort',violet)]):
    ax=fig.add_axes([.277+j*.357,.205,.28,.553])
    ax.set_xlim(-1,1);ax.set_ylim(-.45,5.55)
    ax.set_yticks([]);ax.set_xticks([-1,-.5,0,.5,1],['−1','−0.5','0','+0.5','+1'])
    ax.grid(axis='x',color=grid,lw=.7)
    ax.axvline(0,color=muted,lw=1)
    ax.text(.5,1.076,'Thermal '+vote.lower(),transform=ax.transAxes,ha='center',color=c,weight='bold',size=14)
    for i,r in enumerate(b[b.vote==vote].itertuples()):
        y=5-i if i<5 else -.18
        ax.plot([r.low,r.high],[y,y],lw=1.8,color=c,solid_capstyle='round')
        ax.plot(r.rho,y,'o' if j==0 else 's',color=c,mec='white',ms=9,mew=.8)
        ax.text(1.08,y,f'{r.rho:+.2f}',va='center',color=c,weight='bold',size=11)
        if j==0:
            label=['Ankle temperature','Ankle minus neck (DPG)','Heart rate','lnRMSSD','Core temperature','Afternoon ankle only'][i]
            ax.text(-2.69,y,label,va='center',size=12)
            ax.text(-1.22,y,str(r.n),ha='center',va='center',size=11,color=muted)
    if not j:ax.text(-1.22,5.67,'n',ha='center',color=muted)
    ax.axhline(.42,color=grid,lw=1)
fig.text(.04,.11,'Arm-adjusted rank correlations with approximate 95% bootstrap intervals. Higher votes mean warmer or more uncomfortable.',size=11)
fig.text(.04,.054,'Rows 1–5 compare changes in afternoon minus morning responses. The last row pairs afternoon temperature with the 16:30 vote. Exploratory analyses.',size=10.4,color=muted)
fig.savefig(F/'06_perception.png',dpi=240)
fig.savefig(F/'06_perception.pdf')

skin=pd.read_csv(J/'data/skin_processed.csv')
meta=pd.read_csv(J/'data/sessions.csv')
def mins(t):
    h,m,*_=t.split(':')
    return int(h)*60+int(m)
skin['minute']=skin.time.map(mins)
skin=skin.drop_duplicates(['part_id','scenario','date','minute'])
skin=skin[skin.is_ok_not_break.eq('ok') & skin.is_ok_consecutive_neck.eq('ok') & skin.is_ok_consecutive_ankle.eq('ok')].copy()
skin['gradient']=skin.skin_temp_ankle-skin.skin_temp_neck
records=[]
for row in meta.itertuples():
    g=skin[(skin.part_id==row.id)&(skin.scenario==row.scenario)&(skin.date==row.date)]
    am,pm=[g.loc[g.minute.between(end-90,end-1),'gradient'].dropna()
           for end in (mins(row.lunch_start),mins(row.session_end))]
    assert min(len(am),len(pm))>=15
    visit={'HS1':'pre','HS2':'post'}[row.scenario]
    np.testing.assert_allclose(pm.mean()-am.mean(),data.set_index('id').loc[row.id,'DPG_'+visit],atol=1e-8)
    records.append([row.condition,visit,am.mean(),pm.mean()])
pd.DataFrame(records,columns=['arm','visit','morning','afternoon']).replace({'CC':'AC'}).groupby(['arm','visit']).mean().to_csv(R/'perception_gradient_levels.csv')

for group,keys in [('main',['01_protocol','02_skin','03_cardiac','04_core','05_votes','06_perception']),
                   ('supplement',['S1','S1b','S2','S2b','S3','S3b','S4','S4b','S5','S6','S7','S8','S8b','S9','S9b','S10','S10b'])]:
    w=PdfWriter()
    for key in keys:w.append(str(F/(key+'.pdf')))
    w.write(str(F/(group+'_figures.pdf')))
    w.close()
