"""Aggregate figure suitable for public release. Run at the analysis root."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
a=pd.read_csv('results/sensitivity.csv')
fig,axs=plt.subplots(1,2,figsize=(10,4.7),sharey=True)
for sig,ax,title in zip(['hr','lnrmssd'],axs,['Heart rate (bpm)','ln RMSSD (ln ms)']):
    z=a[(a.signal==sig)&(a.min_epochs==3)]
    ax.axvline(0,color='#707070',ls='--',lw=1)
    for i,(minutes,rule,model) in enumerate([(90,'main','temp_change'),(60,'main','temp_change'),(120,'main','temp_change'),(90,'main','temp_separate'),(90,'main','no_temp'),(90,'accelerometer','temp_change')]):
        r=z[(z.minutes==minutes)&(z.rule==rule)&(z.model==model)].iloc[0]
        ax.errorbar(r.beta,5-i,xerr=r.high-r.beta,fmt='D' if i==0 else 'o',color='#635bff' if i==0 else '#333333',capsize=3,lw=2 if i==0 else 1.4)
    ax.set_yticks(range(5,-1,-1),['90 min · main','60 min','120 min','PRE and POST temperature separately','No temperature adjustment','Measured movement required'])
    ax.set_title(title,pad=12)
    ax.spines[['left','right','top']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.set_ylim(-.6,5.6)
fig.suptitle('Adjusted difference in afternoon minus morning response',fontsize=15,weight='bold')
fig.text(.5,.035,'FR minus AC at POST, adjusted for PRE. Bars show 95% HC3 intervals. The main model adjusts for temperature change.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.06,1,.95))
with plt.rc_context({'svg.fonttype':'none'}):
    fig.savefig('results/ECG_contrasts.svg')
fig.savefig('results/ECG_contrasts.png',dpi=180)
