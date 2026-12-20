"""Regression checks against published aggregate reference values, runnable in a fork."""
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.multitest import multipletests

r=Path('results')
for file,count in [('ancova_results',6),('thermal_vote_ancova',3),('derived_bp_ancova',2)]:
    a=pd.read_csv(r/(file+'.csv')).set_index('signal')
    assert len(a)==count and a.index.is_unique
    np.testing.assert_allclose(a.holm_p,multipletests(a.p,method='holm')[1],atol=1e-8)
    assert (a.low<a.beta).all() and (a.beta<a.high).all()
    if count==6:
        ref=a
        np.testing.assert_allclose(a.loc[['hr','lnrmssd','ankle','neck','sbp','dbp'],'beta'],
            [-2.503254,.137721,-.32475,-.0275,1.546,2.983],atol=.0006)
        assert a.loc[['hr','lnrmssd'],'FR'].eq(7).all() and a.AC.eq(6).all()
    if count==3:
        np.testing.assert_allclose(a.loc['TQ2_scale','beta'],1.08861368,atol=1e-7)
w=pd.read_csv(r/'sensitivity.csv')
b=w.query("minutes==90 and rule=='main' and model=='temp_change' and min_epochs==3").set_index('signal')
cols=['beta','low','high','holm_p']
np.testing.assert_allclose(ref[cols],b.loc[ref.index,cols],atol=1e-7)
g=pd.read_csv(r/'gradient.csv').iloc[0]
np.testing.assert_allclose([g.beta,g.low,g.high],[-.371709,-.878629,.135212],atol=1e-6)
rooms=pd.read_csv(r/'intervention.csv').set_index('arm')
np.testing.assert_allclose(rooms.loc[['FR','CC'],['proxy','humidity']],[[27.718416,38.933141],[26.035439,40.887112]],atol=1e-5)
v=pd.read_csv(r/'vote_means.csv').query("signal=='TQ2_scale'").pivot(index='arm',columns='test',values='response')
np.testing.assert_allclose(v.loc[['FR','CC'],['HS1','HS2']],[[.625,1.25],[0,1/3]],atol=1e-7)
print('Verified aggregate contrasts, HC3 agreement, Holm families, room summaries and vote coding direction.')
