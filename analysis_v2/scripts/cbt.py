"""Full-session CBT analysis. Run from the project root after preparing inputs."""
import pandas as pd,numpy as np,statsmodels.api as sm
from scipy.stats import t
from scipy.special import gammaln
from pathlib import Path
project=Path.cwd()
out=project/'results'
data=project/'data'
meta=pd.read_csv(data/'sessions.csv')
minutes=pd.read_csv(data/'cbt_minutes.csv')
assert not minutes.duplicated(['id','scenario','minute']).any()
def minute(x):
    h,m=map(int,x.split(':')[:2])
    return h*60+m
pairs={}; rows=[]; sums=[]; coverage=[]; estimates=[]
rules={'full':0,'same_env':0,'matched':1,'matched30':30,'matched60':60}
for pid,block in meta.groupby('id'):
    visits={}
    for r in block.itertuples():
        a=minutes[(minutes.id==pid)&(minutes.scenario==r.scenario)].set_index('minute').sort_index()
        assert len(a)==420
        a['cbt']=a.temperature.mask(a.recovery)
        visits[r.scenario]=[a.reindex(range(minute(l),minute(u)))[['cbt','top']]
           for l,u in [(r.session_start,r.lunch_start),(r.lunch_end,r.session_end)]]
    assert set(visits)=={'HS1','HS2'} and block.condition.nunique()==1
    common=[pre.dropna().index.intersection(post.dropna().index) for pre,post in zip(visits['HS1'],visits['HS2'])]
    for visit,(am,pm) in visits.items():
        coverage.append(dict(id=pid,arm=r.condition,visit=visit,AM=am.cbt.count(),PM=pm.cbt.count(),
           AM_scheduled=len(am),PM_scheduled=len(pm),AM_common=len(common[0]),PM_common=len(common[1])))
    for key,need in rules.items():
        if min(map(len,common))<need:continue
        row=dict(model=key,id=pid,arm=r.condition,fr=float(r.condition=='FR'))
        for visit,periods in visits.items():
            am,pm=[v.loc[ix] if need else v for ix,v in zip(common,periods)]
            assert am.cbt.count() and pm.cbt.count()
            row[visit]=pm.cbt.mean()-am.cbt.mean()
            if key=='same_env':
                am,pm=am.dropna(),pm.dropna()
            row[visit+'_env']=pm.top.mean()-am.top.mean()
        row['delta']=row['HS2_env']-row['HS1_env']
        rows.append(row)
cov=pd.DataFrame(coverage)
cov.to_csv(out/'cbt_coverage.csv',index=False)
pd.DataFrame(rows).to_csv(out/'cbt_pairs.csv',index=False)
for key,q in pd.DataFrame(rows).groupby('model',sort=False):
    pairs[key]=q.reset_index(drop=True)
    X=sm.add_constant(q[['fr','HS1','delta']]).to_numpy()
    y=q.HS2.to_numpy()
    assert np.linalg.matrix_rank(X)==4
    reg=sm.OLS(y,X).fit()
    h=reg.get_influence().hat_matrix_diag
    assert h.max()<1-1e-8
    fit=reg.get_robustcov_results(cov_type='HC3',use_t=True)
    low,high=fit.conf_int()[1]
    row=dict(model=key,FR=int(q.fr.sum()),AC=int(len(q)-q.fr.sum()),beta=fit.params[1],low=low,high=high,p=fit.pvalues[1],max_leverage=h.max())
    for arm,label in [('CC','AC'),('FR','FR')]:
        for visit in ['HS1','HS2']:row[label+'_'+visit]=q.loc[q.arm==arm,visit].mean()
    estimates.append(row)
    z=X[:,[0,2,3]]
    a=X[:,1]-z@np.linalg.lstsq(z,X[:,1],rcond=None)[0]
    sums.append(dict(model=key,n=len(q),arm_ss=a@a,arm_outcome=a@y,hc3_sum=np.sum((a*reg.resid/(1-h))**2)))
res=pd.DataFrame(estimates).set_index('model')
res[['FR','AC','beta','low','high','p','max_leverage']].to_csv(out/'cbt_models.csv')
res.loc[['full']].to_csv(out/'cbt_full_summary.csv')
pd.DataFrame(sums).to_csv(out/'cbt_sums.csv',index=False)
# Describe the observed slopes separately from the adjusted POST contrast.
full=pairs['full']
pre_only=sm.OLS(full.HS2,sm.add_constant(full[['fr','HS1']])).fit(cov_type='HC3',use_t=True)
means=full.groupby('arm')[['HS1','HS2']].mean()
gap=means.loc['FR']-means.loc['CC']
pd.DataFrame([dict(pre_gap=gap.HS1,post_gap=gap.HS2,raw_change_difference=gap.HS2-gap.HS1,
    pre_only=pre_only.params.fr,pre_and_temperature=res.at['full','beta'])]).to_csv(out/'cbt_interpretation.csv',index=False)
print(res.round(4).to_string())
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
for font in project.glob('assets/Oswald*.ttf'):font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Oswald','font.size':12,'axes.linewidth':1.1,'xtick.labelsize':10,'ytick.labelsize':10})
rng=np.random.default_rng(20261221)
def J(d):return np.exp(gammaln(d/2)-.5*np.log(d/2)-gammaln((d-1)/2))
effects=[]
def effects_for(key):
    q=pairs[key];n=len(q);p=q.HS1.to_numpy();y=q.HS2.to_numpy()
    X=np.column_stack([np.ones(n),q.fr,p-p.mean(),q.delta-q.delta.mean()])
    b=np.linalg.lstsq(X,y,rcond=None)[0]
    assert np.isclose(b[1],res.at[key,'beta'])
    f,a=[np.flatnonzero(q.arm==arm) for arm in ['FR','CC']]
    draw=np.column_stack([rng.choice(i,(20000,len(i))) for i in [f,a]])
    xb=X[draw]
    sv=np.linalg.svd(xb,compute_uv=False)
    ok=sv[:,-1]>sv[:,0]*1e-10
    xb=xb[ok];yb=y[draw][ok];pb=p[draw][ok]
    bb=(np.linalg.pinv(xb)@yb[...,None])[:,:,0]
    def pool(u,v):return np.sqrt(((len(f)-1)*u.var(axis=-1,ddof=1)+(len(a)-1)*v.var(axis=-1,ddof=1))/(n-2))
    def save(label,point,num,sd):
        valid=sd>1e-12
        lower,upper=np.quantile(num[valid]/sd[valid],[.025,.975])
        effects.append(dict(model=key,contrast=label,estimate=point,low=lower,high=upper,valid=valid.sum()))
        return f'{point:+.2f} [{lower:+.2f}, {upper:+.2f}]'
    between=save('g',J(n-2)*b[1]/pool(y[f],y[a]),J(n-2)*bb[:,1],pool(yb[:,:len(f)],yb[:,len(f):]))
    within={}
    for arm,ii,sl,fr in [('FR',f,slice(0,len(f)),1),('CC',a,slice(len(f),n),0)]:
        corr=J(len(ii)-1)
        within[arm]=save(arm,corr*(b[0]+fr*b[1]-p.mean())/(y[ii]-p[ii]).std(ddof=1),
            corr*(bb[:,0]+fr*bb[:,1]-p.mean()),(yb[:,sl]-pb[:,sl]).std(axis=1,ddof=1))
    return between,within
def panel(ax,key,title,limits):
    q=pairs[key];r=res.loc[key];g,gz=effects_for(key)
    diff=True
    ax.set_ylim(limits);ax.set_xlim(-.60,4.50)
    def bracket(left,right,height):
        ax.plot([left,left,right,right],[height-.023,height,height,height-.023],color='#333333',lw=.9,transform=ax.get_xaxis_transform(),clip_on=False)
    for arm,xs,col in [('FR',[0,1.05],'#333333'),('CC',[2.85,3.90],'#635bff')]:
        v=q[q.arm==arm].sort_values('id')
        for person in v.itertuples():
            ax.plot(xs,[person.HS1,person.HS2],color='#999999',lw=.7,alpha=.72,zorder=1)
        for x,key2,side,mark in zip(xs,['HS1','HS2'],[-1,1],['o','s']):
            z=v.sort_values(key2)
            vals=z[key2].to_numpy()
            ax.scatter(np.repeat(x,len(vals)),vals,s=26,marker=mark,color=col,edgecolor='white',linewidth=.35,zorder=3)
            ys=vals.copy();gap=.056*np.ptp(limits)
            for i in range(1,len(ys)):ys[i]=max(ys[i],ys[i-1]+gap)
            ys-=min((ys-vals).mean(),ys[0]-limits[0]-.03*np.ptp(limits))
            for val,yy,pid in zip(vals,ys,z.id):
                ax.annotate(pid,(x,val),xytext=(x+.14*side,yy),textcoords='data',ha='left' if side>0 else 'right',va='center',fontsize=8.5,color='#222222',bbox=dict(facecolor='white',edgecolor='none',pad=.12),arrowprops=dict(arrowstyle='-',lw=.45,color='#aaaaaa') if abs(yy-val)>.015*np.ptp(limits) else None)
            ci=t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))
            assert min(vals.min(),vals.mean()-ci,ys.min())>limits[0] and max(vals.max(),vals.mean()+ci,ys.max())<limits[1]
            ax.errorbar(x,vals.mean(),yerr=ci,fmt='o',ms=5,color='black',capsize=3,lw=1.1,zorder=5)
        ax.plot(xs,[v.HS1.mean(),v.HS2.mean()],color='black',lw=1.5,zorder=4)
        bracket(*xs,1.04)
        ax.text(np.mean(xs),1.055,'adj $g_z^*$ = '+gz[arm].replace(' [','\n['),ha='center',va='bottom',transform=ax.get_xaxis_transform(),fontsize=9)
        ax.text(np.mean(xs),-.12,'AC' if arm=='CC' else 'FR',ha='center',va='top',weight='bold',transform=ax.get_xaxis_transform(),fontsize=13)
        ax.text(np.mean(xs),-.20,f'n = {len(v)}',ha='center',va='top',transform=ax.get_xaxis_transform(),fontsize=10)
    bracket(.52,3.37,1.25)
    ax.text(1.945,1.265,f'FR − AC adjusted {r.beta:+.3f} °C [{r.low:+.3f}, {r.high:+.3f}]\np = {r.p:.3f}     g = {g}',ha='center',va='bottom',fontsize=10,transform=ax.get_xaxis_transform())
    ax.set_title(title,weight='bold',fontsize=14,y=1.43)
    ax.set_xticks([0,1.05,2.85,3.90],['Pre','Post','Pre','Post']);ax.tick_params(axis='x',colors='#777777',length=3)
    if diff:ax.axhline(0,color='#444444',lw=.9)
    ax.grid(axis='y',color='#b7b7b7',ls=':',lw=.7);ax.grid(axis='x',color='#dddddd',lw=.5)
    ax.set_ylabel('AFTERNOON − MORNING CBT (°C)' if diff else 'PILL TEMPERATURE (°C)')
    ax.spines[['top','right']].set_visible(False)
for name,keys,titles in [('cbt_full',['full'],['FULL-SESSION CBT RESPONSE']),('cbt_matched',['matched','matched30','matched60'],['ANY MATCHED MINUTES','≥30 MATCHED MIN / PERIOD','≥60 MATCHED MIN / PERIOD'])]:
    fig,axes=plt.subplots(1,len(keys),figsize=(5.4 if len(keys)==1 else 15,6.6),squeeze=False)
    for ax,k,title in zip(axes[0],keys,titles):
        panel(ax,k,title,(-.2,.8))
        ax.set_yticks(np.arange(-.2,.81,.2))
    fig.subplots_adjust(left=.16 if len(keys)==1 else .058,right=.97 if len(keys)==1 else .988,bottom=.15,top=.63,wspace=.265)
    for ext in ['png','pdf']:fig.savefig(project/'figures'/(name+'.'+ext),dpi=210,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
pd.DataFrame(effects).to_csv(out/'cbt_standardized.csv',index=False)

