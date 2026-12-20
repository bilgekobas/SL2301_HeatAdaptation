"""Reproduce the 60/90/120-minute panels from the original manuscript routines."""
from pathlib import Path
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import gammaln
from scipy.stats import t
ROOT=Path.cwd()
FIGURES=ROOT/'figures'; RESULTS=ROOT/'results'
day_all=pd.read_csv(RESULTS/'window_coverage.csv')
source=(ROOT/'scripts/reproduce.py').read_text(encoding='utf8')
routine=source[source.index('labels={'):source.index('# Six separate publication panels')]
routine='\n'.join(line for line in routine.splitlines() if '.to_csv(' not in line)
comp=pd.read_csv(RESULTS/'sensitivity.csv')
collected=[];arms=[];fig,axes=plt.subplots(2,3,figsize=(17,12))
for panel_index,duration in enumerate([60,90,120]):
    day=day_all[day_all.minutes==duration]
    exec(compile(routine,'manuscript_models','exec'))
    check=comp[(comp.minutes==duration)&(comp.rule=='main')&(comp.model=='temp_change')&(comp.min_epochs==3)]
    for key in ['beta','low','high','holm_p']:
        assert np.allclose(check.set_index('signal')[key].sort_index(),result.set_index('signal')[key].sort_index())
    collected.append(result.assign(minutes=duration));arms.append(within_result.assign(minutes=duration))
    for i,signal in enumerate(['hr','lnrmssd']):
        name,unit=labels[signal];rr=result[result.signal==signal].iloc[0]
        styled_panel(axes[i,panel_index],pairs[signal],f'{name}   /   {duration} min','AFTERNOON − MORNING ('+unit+')',rr,unit=unit)
fig.subplots_adjust(left=.065,right=.985,bottom=.075,top=.845,wspace=.31,hspace=1.15)
for ext in ['png','pdf']:fig.savefig(FIGURES/('cardio_windows.'+ext),dpi=210,bbox_inches='tight')
pd.concat(collected).to_csv(RESULTS/'window_models.csv',index=False)
pd.concat(arms).to_csv(RESULTS/'window_within_arm.csv',index=False)

