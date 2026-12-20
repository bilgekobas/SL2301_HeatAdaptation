"""Audit aggregate results from a public fork with no private inputs."""
import pandas as pd,numpy as np
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
v=pd.read_csv('results/paper_models.csv')
s=pd.read_csv('results/paper_sums.csv')
z=v.merge(s,on=['spec','signal'],validate='1:1')
assert len(z)==32 and (z.n==z.FR+z.AC).all()
b=z.xy/z.xx
se=np.sqrt(z.hc3)/z.xx
half=t.ppf(.975,z.n-4)*se
for k,values in [('beta',b),('low',b-half),('high',b+half),('p',2*t.sf(abs(b/se),z.n-4))]:
    np.testing.assert_allclose(z[k],values,atol=1e-8)
for spec,g in z.groupby('spec'):
    for fam in [['ankle','neck','hr','lnrmssd','sbp','dbp'],['TQ1_scale','TQ2_scale','TQ3_scale'],['map_est','pp']]:
        f=g[g.signal.isin(fam)]
        if len(f):np.testing.assert_allclose(f.holm,multipletests(f.p,method='holm')[1],atol=1e-8)
print('Verified 32 full, shared-test and morning-reference contrasts.')

o=pd.read_csv("results/vote_interactions.csv")
a=pd.read_csv("results/vote_probabilities.csv")
e=pd.read_csv("results/vote_events.csv")
assert len(o)==3 and len(e)==24
np.testing.assert_allclose(o.ratio,np.exp(o.logratio))
np.testing.assert_allclose(o.ratio,o.ratio101,atol=.00005)
np.testing.assert_allclose(o.holm,multipletests(o.p,method="holm")[1])
for row in e.itertuples():
    g=a[(a.outcome==row.outcome)&(a.arm==row.arm)&(a.visit==row.visit)&(a.time==row.time)]
    np.testing.assert_allclose(g.probability.sum(),1)
    assert g.observed_count.sum()==row.n
    subset=g[g.score<0] if row.outcome=='Preference' else g[g.score>=2]
    assert subset.observed_count.sum()==row.observed
    np.testing.assert_allclose(subset.probability.sum(),row.pred,atol=2e-5)
print('Verified ordinal summaries and 24 displayed probabilities.')
