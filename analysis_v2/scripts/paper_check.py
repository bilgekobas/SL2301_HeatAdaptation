"""Audit aggregate results from a public fork with no private inputs."""
import pandas as pd,numpy as np
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
v=pd.read_csv('results/paper_models.csv')
s=pd.read_csv('results/paper_sums.csv')
z=v.merge(s,on=['spec','signal'],validate='1:1')
assert len(z)==29 and (z.n==z.FR+z.AC).all()
b=z.xy/z.xx
se=np.sqrt(z.hc3)/z.xx
half=t.ppf(.975,z.n-4)*se
for k,values in [('beta',b),('low',b-half),('high',b+half),('p',2*t.sf(abs(b/se),z.n-4))]:
    np.testing.assert_allclose(z[k],values,atol=1e-8)
for spec,g in z.groupby('spec'):
    for fam in [['ankle','neck','hr','lnrmssd','sbp','dbp'],['TQ1_scale','TQ2_scale','TQ3_scale'],['map_est','pp']]:
        f=g[g.signal.isin(fam)]
        if len(f):np.testing.assert_allclose(f.holm,multipletests(f.p,method='holm')[1],atol=1e-8)
print('Verified 29 full, shared-test and first-vote contrasts.')
