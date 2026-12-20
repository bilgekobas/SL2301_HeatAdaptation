import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logsumexp,ndtr
from scipy.optimize import brentq
from pathlib import Path
D=Path(__file__).resolve().parent;O=D/'bayesian_ancova';qall=pd.read_csv(D/'prepost_top_adjusted/model_input_values.csv');freq=pd.read_csv(D/'prepost_top_adjusted/all_models_results.csv');
settings={'hr':('Heart rate','bpm',5.),'lnrmssd':('lnRMSSD','ln(ms)',.3),'ankle':('Ankle skin temperature','°C',.5),'neck':('Neck skin temperature','°C',.5),'sbp':('Systolic blood pressure','mmHg',10.),'dbp':('Diastolic blood pressure','mmHg',10.)}
# Normal outcome, independent fixed-scale normal coefficient priors, half-normal residual SD.
# Mixture over log(sigma) via quadrature, integrating coefficients exactly.
def posterior(q,scale,mult,grid=2401,temp_mult=1.):
 y=q.HS2.to_numpy(float);n=len(y);xpre=q.HS1.to_numpy(float);xt=q.temp_change.to_numpy(float);X=np.column_stack([np.ones(n),q.fr.to_numpy(float),xpre-xpre.mean(),xt-xt.mean()]);m=np.zeros(4);sd=np.array([4*scale,mult*scale,1.5,2*scale*temp_mult]);Vinv=np.diag(1/sd**2);sigprior=2*scale
 log_sig=np.linspace(np.log(sigprior*1e-4),np.log(sigprior*8),grid);sig=np.exp(log_sig);z=1/(sig*sig);xtx=X.T@X;xty=X.T@y;yty=y@y
 A=Vinv[None,:,:]+z[:,None,None]*xtx[None,:,:];inv=np.linalg.inv(A);means=np.einsum('kij,j,k->ki',inv,xty,z);vars=inv[:,1,1];quad=yty*z-np.einsum('i,ki,k->k',xty,means,z);_,logdet=np.linalg.slogdet(A);logcov=n*np.log(sig*sig)+np.log(sd**2).sum()+logdet
 logw=-.5*(logcov+quad)-.5*(sig/sigprior)**2+log_sig;logw[0]-=np.log(2);logw[-1]-=np.log(2);w=np.exp(logw-logsumexp(logw));means=means[:,1];sds=np.sqrt(vars)
 def cdf(x):return float(np.sum(w*ndtr((x-means)/sds)))
 def quant(p):return brentq(lambda x:cdf(x)-p,-50*scale,50*scale)
 return dict(median=quant(.5),low=quant(.025),high=quant(.975),p_negative=cdf(0),edge_mass=float(w[:3].sum()+w[-3:].sum()),sigma_median=float(sig[np.searchsorted(np.cumsum(w),.5)]))
results=[]
for sig,(name,unit,scale) in settings.items():
 q=qall[qall.signal==sig];f=freq[(freq.signal==sig)&(freq.model=='temp_change')].iloc[0]
 for prior,mult,temp_mult in [('narrower',.5,1.),('main',1.,1.),('wider',2.,1.),('temperature_narrower',1.,.5),('temperature_wider',1.,2.)]:
  p=posterior(q,scale,mult,temp_mult=temp_mult);r={'signal':sig,'name':name,'unit':unit,'n':len(q),'prior':prior,'prior_sd':scale*mult,'temperature_prior_sd':2*scale*temp_mult,'beta_freq':f.beta,'low_freq':f.low,'high_freq':f.high,'holm_p_freq':f.holm_p,**p};results.append(r)
  if prior=='main':
   p2=posterior(q,scale,mult,grid=1201)
   assert max(abs(p[k]-p2[k]) for k in ['median','low','high','p_negative'])<.002*max(1,scale), (sig,p,p2)
r=pd.DataFrame(results);r.to_csv(O/'bayesian_vs_ancova.csv',index=False)
fig,axs=plt.subplots(2,3,figsize=(17,9));
for ax,(sig,(name,unit,scale)) in zip(axs.ravel(),settings.items()):
 v=r[r.signal==sig];fr=v.iloc[0];ax.errorbar(fr.beta_freq,3,xerr=[[fr.beta_freq-fr.low_freq],[fr.high_freq-fr.beta_freq]],fmt='o',color='#333',capsize=3)
 for i,prior in enumerate(['main','narrower','wider']):
  z=v[v.prior==prior].iloc[0];ax.errorbar(z['median'],2-i,xerr=[[z['median']-z.low],[z.high-z['median']]],fmt='o',color=['#176b8d','#68a1b3','#9ebec6'][i],capsize=3)
 ax.axvline(0,color='#888',lw=.8);ax.set_yticks([3,2,1,0],['ANCOVA HC3','Bayes main','Bayes narrow','Bayes wide']);ax.set_title(name,fontweight='bold');ax.set_xlabel('Adjusted FR − AC ('+unit+')');ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
fig.suptitle('90-minute comparison | frequentist and Bayesian ANCOVA',fontsize=17,fontweight='bold');fig.text(.5,.015,'Frequentist intervals: HC3 95% confidence; Bayesian intervals: 95% credible. Normal outcome and independent priors; prior sensitivity changes arm prior only.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(O/'bayes_ancova_comparison.png',dpi=150,bbox_inches='tight');fig.savefig(O/'bayes_ancova_comparison.pdf',bbox_inches='tight')
print(r[['signal','prior','prior_sd','beta_freq','low_freq','high_freq','median','low','high','p_negative','edge_mass']].round(4).to_string(index=False))
