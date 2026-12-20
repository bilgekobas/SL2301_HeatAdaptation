"""Reconstruct adjusted contrasts from aggregate partial-regression sums.
Use --export only in the private project after running the full workflow.
"""
from pathlib import Path
import argparse, runpy
import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

r=Path('results')
path=r/'model_sums.csv'
def export():
    day=pd.read_csv(r/'participant_day_summaries.csv')
    temp=day.query("signal=='ankle'").pivot(index='id',columns='test',values='temp_difference')
    delta=temp.HS2-temp.HS1
    gradient=runpy.run_path('scripts/regional.py')['long']
    frames={'physiology':day,'derived':pd.read_csv(r/'derived_bp_day_summaries.csv'),
            'votes':pd.read_csv(r/'questionnaire_responses.csv').query("signal.str.startswith('TQ')",engine='python'),
            'gradient':gradient.assign(signal='ankle_minus_neck')}
    sums=[]
    for family,frame in frames.items():
        for signal,g in frame.groupby('signal'):
            q=g.pivot(index=['id','arm'],columns='test',values='response').dropna().reset_index()
            y=q.HS2.to_numpy()
            arm=q.arm.eq('FR').to_numpy(float)
            z=np.column_stack([np.ones(len(q)),q.HS1,q.id.map(delta)])
            # Residualize the arm indicator against intercept and both covariates.
            a=arm-z@np.linalg.lstsq(z,arm,rcond=None)[0]
            x=np.column_stack([z,arm])
            assert np.linalg.matrix_rank(x)==4
            resid=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
            leverage=np.square(np.linalg.qr(x)[0]).sum(axis=1)
            assert leverage.max()<1-1e-8
            sums.append(dict(family=family,signal=signal,n=len(q),arm_ss=a@a,
                             arm_outcome=a@y,hc3_sum=np.sum((a*resid/(1-leverage))**2)))
    pd.DataFrame(sums).to_csv(path,index=False)

def calculate():
    s=pd.read_csv(path)
    s['beta']=s.arm_outcome/s.arm_ss
    se=np.sqrt(s.hc3_sum)/s.arm_ss
    width=t.ppf(.975,s.n-4)*se
    s['low'],s['high']=s.beta-width,s.beta+width
    s['p']=2*t.sf(abs(s.beta/se),s.n-4)
    s['holm_p']=np.nan
    for family,table in [('physiology','ancova_results'),('derived','derived_bp_ancova'),
                         ('votes','thermal_vote_ancova'),('gradient','gradient')]:
        flag=s.family.eq(family)
        cols=['beta','low','high']
        if family!='gradient':
            s.loc[flag,'holm_p']=multipletests(s.loc[flag,'p'],method='holm')[1]
            cols+=['holm_p']
        ref=pd.read_csv(r/(table+'.csv')).set_index('signal')
        got=s[flag].set_index('signal')
        assert set(got.index)==set(ref.index)
        np.testing.assert_allclose(got.loc[ref.index,cols],ref[cols],rtol=0,atol=1e-8)
    print(s[['signal','n','beta','low','high','holm_p']].round(5).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    if parser.parse_args().export:
        export()
    calculate()
