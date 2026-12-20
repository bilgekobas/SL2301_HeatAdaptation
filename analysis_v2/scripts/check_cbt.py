"""Verify the exploratory within-day CBT fits using the public partial-regression sums."""
import pandas as pd
import numpy as np
from scipy.stats import t
a=pd.read_csv('results/cbt_sums.csv').set_index('model')
ref=pd.read_csv('results/cbt_models.csv').set_index('model')
assert list(a.index)==list(ref.index)==['full','same_env','matched','matched30','matched60']
assert list(ref.FR)==[8,8,7,6,5] and ref.AC.eq(6).all()
assert (a.n==ref.FR+ref.AC).all()
beta=a.arm_outcome/a.arm_ss
se=np.sqrt(a.hc3_sum)/a.arm_ss
width=t.ppf(.975,a.n-4)*se
calc=pd.DataFrame(dict(beta=beta,low=beta-width,high=beta+width,p=2*t.sf(abs(beta/se),a.n-4)))
np.testing.assert_allclose(calc,ref[calc.columns],rtol=0,atol=1e-8)
np.testing.assert_allclose(beta,[.03756570,.05925373,.12023597,.08589990,.04709945],atol=1e-7)
print('Within-day CBT differences, adjusted FR minus AC (degrees C)')
print(calc.round(4).to_string())
