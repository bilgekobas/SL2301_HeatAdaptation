"""Participant random-intercept cumulative logits. Run from Ordinal_votes after the private v2 pipeline."""
import os
from pathlib import Path
import pandas as pd,numpy as np
from scipy.special import roots_hermitenorm,logsumexp,expit
from scipy.optimize import minimize,brentq
from scipy.stats import norm,chi2
from statsmodels.stats.multitest import multipletests
p=Path.cwd()
d=p/'results'
v=pd.read_csv(d/'questionnaire_responses.csv')
env=pd.read_csv(d/'participant_day_summaries.csv').query("signal=='ankle'")
anc=pd.read_csv(d/'thermal_vote_ancova.csv').set_index('signal')
labels=[['Slightly cool','Neutral','Slightly warm','Warm','Hot'],['Comfortable','Slightly uncomfortable','Uncomfortable','Very uncomfortable'],['Much cooler','Cooler','Slightly cooler','No change']]
names=['Sensation','Discomfort','Preference']
def prepare(k):
 a=v[v.signal=='TQ'+str(k+1)+'_scale'].merge(env[['id','test','arm','mor_top','aft_top']],validate='1:1')
 b=pd.concat([a.assign(pm=i,y=a[j],temp=a[h]) for i,(j,h) in enumerate([('morning','mor_top'),('afternoon','aft_top')])]).sort_values(['id','test','pm']).reset_index(drop=True)
 b['cell']=4*b.arm.eq('FR').astype(int)+2*b.test.eq('HS2').astype(int)+b.pm
 b['x']=b.temp-b.groupby(['test','pm']).temp.transform('mean')
 assert len(b)==56 and b.groupby('id').size().eq(4).all() and not b.y.isna().any()
 return b
class Fit:
 def __init__(self,a,n=61,temp=True):
    self.a=a
    self.levels,y=np.unique(a.y,return_inverse=True)
    self.y=y
    self.m=len(self.levels)-1
    self.X=np.eye(8)[a.cell.to_numpy(),1:]
    if temp:self.X=np.c_[self.X,a.x]
    self.nodes,w=roots_hermitenorm(n)
    self.lw=np.log(w/w.sum())
    self.start=np.r_[np.linspace(-2,2,self.m)[0],np.log(np.repeat(4/max(1,self.m-1),self.m-1)),np.zeros(self.X.shape[1]),.6]
    self.bounds=[(None,None)]+[(-12,6)]*(self.m-1)+[(None,None)]*self.X.shape[1]+[(0,12)]
    self.c=np.zeros(len(self.start));self.c[self.m:self.m+7]=[1,1,-1,1,-1,-1,1]
 def unpack(self,b):
    return np.cumsum(np.r_[b[0],np.exp(b[1:self.m])]),b[self.m:-1],b[-1]
 def obj(self,b):
    cut,beta,sd=self.unpack(b)
    eta=(self.X@beta)[:,None]+sd*self.nodes
    c=np.r_[-np.inf,cut,np.inf]
    u=c[self.y+1,None]-eta;l=c[self.y,None]-eta
    lu=-np.logaddexp(0,-u);ll=-np.logaddexp(0,l)
    logp=lu+ll+np.log(-np.expm1(l-u))
    r=logp.reshape(-1,4,len(self.nodes)).sum(1)+self.lw
    L=logsumexp(r,axis=1)
    w=np.repeat(np.exp(r-L[:,None]),4,axis=0)
    deta=w*(expit(u)+expit(l)-1)
    gu=np.exp(lu-np.logaddexp(0,u)-logp)
    gl=np.exp(ll-np.logaddexp(0,-l)-logp)
    gc=np.bincount(self.y+1,(w*gu).sum(1),minlength=self.m+2)-np.bincount(self.y,(w*gl).sum(1),minlength=self.m+2)
    g=np.r_[np.cumsum(gc[1:-1][::-1])[::-1]*np.r_[1,np.exp(b[1:self.m])],self.X.T@deta.sum(1),(deta*self.nodes).sum()]
    return -L.sum(),-g
 def fit(self,start=None,target=None):
    if start is None:start=self.start
    j=self.m+6
    use=np.arange(len(start))!=(-1 if target is None else j)
    def fun(z):
        b=np.zeros_like(start);b[use]=z
        if target is not None:b[j]=target-self.c@b
        val,g=self.obj(b)
        if target is not None:g=g-self.c*g[j]
        return val,g[use]
    r=minimize(fun,start[use],jac=True,method='L-BFGS-B',bounds=[t for t,i in zip(self.bounds,use) if i],options=dict(maxiter=1200,ftol=1e-13,gtol=1e-7,maxls=60))
    assert r.success or abs(r.jac).max()<.0001,r.message
    b=np.zeros_like(start);b[use]=r.x
    if target is not None:b[j]=target-self.c@b
    return b,r.fun
 def probabilities(self,b,i):
    c,beta,sd=self.unpack(b)
    loc=np.r_[0,beta[:7]][i]
    eta=loc+sd*self.nodes
    F=expit(c[:,None]-eta)@np.exp(self.lw)
    return np.diff(np.r_[0,F,1])
 def info(self,b):
    h=np.eye(len(b))*1e-4
    H=np.array([(self.obj(b+e)[1]-self.obj(b-e)[1])/.0002 for e in h])
    return np.linalg.inv((H+H.T)*.5)
def run():
 rows=[];probs=[];checks=[];ors=[];cuts=[]
 for k,name in enumerate(names):
    a=prepare(k)
    f=Fit(a)
    b,L=f.fit()
    c,beta,sd=f.unpack(b)
    print(name,b.round(4),L,'score',abs(f.obj(b)[1]).max(),flush=True)
    cov=f.info(b)
    est=f.c@b
    se=np.sqrt(f.c@cov@f.c)
    def prof(t):return 2*(f.fit(b,t)[1]-L)
    lim=[brentq(lambda x:prof(x)-chi2.ppf(.95,1),*sorted([est,est+sign*5*se]),xtol=1e-5) for sign in [-1,1]]
    pv=chi2.sf(max(prof(0),0),1)
    f0=Fit(a,temp=False);b0,_=f0.fit()
    dense=Fit(a,101);bd,_=dense.fit(b)
    for pid in a.id.unique():
        fl=Fit(a[a.id!=pid])
        bl,_=fl.fit(b if len(b)==len(fl.start) else None)
        checks.append(dict(outcome=name,omitted=pid,OR=np.exp(fl.c@bl),max_score=abs(fl.obj(bl)[1]).max()))
    anc0=anc.loc['TQ'+str(k+1)+'_scale']
    rows.append(dict(outcome=name,ratio=np.exp(est),lo=np.exp(lim[0]),hi=np.exp(lim[1]),p=pv,logratio=est,se=se,sd=sd,temperature=beta[-1],unadjusted_ratio=np.exp(f0.c@b0),ratio101=np.exp(dense.c@bd),ancova=anc0.beta,anc_lo=anc0.low,anc_hi=anc0.high,anc_holm=anc0.holm_p))
    for j in range(0,8,2):
        arm='FR' if j>=4 else 'AC';visit='POST' if j%4 else 'PRE'
        w=np.zeros(len(b))
        w[f.m+j]=1
        if j:w[f.m+j-1]=-1
        logor=w@b
        ci=1.96*np.sqrt(w@cov@w)
        ors.append(dict(outcome=name,arm=arm,visit=visit,OR=np.exp(logor),low=np.exp(logor-ci),high=np.exp(logor+ci)))
        for i in [j,j+1]:
            pred=f.probabilities(b,i)
            assert abs(sum(pred)-1)<1e-8
            for r,(level,lab) in enumerate(zip(f.levels,labels[k],strict=True)):
                observed=a[a.cell==i].y
                probs.append(dict(outcome=name,arm=arm,visit=visit,time=['12:30','16:30'][i%2],score=level,label=lab,probability=pred[r],observed_count=sum(observed==level),n=len(observed),reference_temp=a[a.cell%4==i%4].temp.mean()))
    for lev in f.levels[:-1]:
        tab=a.assign(above=a.y>lev).groupby('cell').above.agg(['sum','size'])
        cuts.append(dict(outcome=name,above_score=lev,empty_sides=int(((tab['sum']==0)|(tab['sum']==tab['size'])).sum())))
    print(rows[-1],flush=True)
 m=pd.DataFrame(rows)
 m['holm']=multipletests(m.p,method='holm')[1]
 for fname,df in [('interactions',m),('probabilities',probs),('within_day_OR',ors),('thresholds',cuts),('influence_private',checks)]:
    pd.DataFrame(df).to_csv(d/('vote_'+fname+'.csv'),index=False)
from scipy.special import logit
def event_summary():
 ints=pd.read_csv(d/'vote_interactions.csv')
 out=[]
 for k in range(3):
  a=prepare(k)
  f=Fit(a,101);b,L=f.fit();cov=f.info(b)
  assert np.min(np.linalg.eigvalsh(cov))>0

  check=[]
  for endpoint in ['lo','hi']:
     fix=np.log(ints.loc[k,endpoint]);bp,nll=f.fit(b,fix)
     check.append(round(2*(nll-L),4))
  print(names[k],check)
  assert np.max(np.abs(np.array(check)-3.84146))<.025
  for i in range(8):
     def event(x):
         pr=f.probabilities(x,i)
         return pr[f.levels>=2].sum() if k!=2 else pr[f.levels<0].sum()
     grad=np.array([(logit(event(b+h))-logit(event(b-h)))/2e-5 for h in np.eye(len(b))*1e-5])
     se=np.sqrt(grad@cov@grad)
     pr=event(b);lo,hi=expit(logit(pr)+np.array([-1,1])*1.96*se)
     obs=a[a.cell==i].y
     count=sum(obs>=2 if k!=2 else obs<0)
     arm='FR' if i>=4 else 'AC';visit='PRE' if i%4<2 else 'POST';time='12:30' if i%2==0 else '16:30'
     out.append(dict(outcome=names[k],arm=arm,visit=visit,time=time,pred=pr,low=lo,high=hi,observed=count,n=len(obs)))
 
 pd.DataFrame(out).to_csv(d/'vote_events.csv',index=False)
if __name__=='__main__':
 run()
 event_summary()
