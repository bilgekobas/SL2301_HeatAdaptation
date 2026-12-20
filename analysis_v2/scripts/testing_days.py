"""Run from the analysis root after derived_bp.py. Output aggregate diagnostics only."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

R = Path("results")
day = pd.read_csv(R/"participant_day_summaries.csv")
keys = ["id", "arm", "test"]
dates = day[keys+["date", "temp_difference"]].drop_duplicates()
sessions = pd.read_csv("data/sessions.csv").rename(columns={"scenario":"test","condition":"arm"})
check = dates.merge(sessions, on=keys+["date"], validate="1:1")
assert len(check) == len(dates) == 28
assert dates.groupby("date").temp_difference.nunique().eq(1).all()
dates["date"] = pd.to_datetime(dates.date, format="%d-%m-%y").dt.day
env = dates.pivot(index=["id","arm"], columns="test", values=["date","temp_difference"])
ref = pd.concat([pd.read_csv(R/f) for f in
                 ("ancova_results.csv","derived_bp_ancova.csv","thermal_vote_ancova.csv")]).set_index("signal")
data = pd.concat([day,pd.read_csv(R/"derived_bp_day_summaries.csv"),
                  pd.read_csv(R/"questionnaire_responses.csv")],ignore_index=True)
assert set(data.signal) == set(ref.index) | {f"NASA{i}" for i in range(1,6)}
out, descriptive, counts = [], [], []
for signal in list(ref.index)+[f"NASA{i}" for i in range(1,6)]:
    z = data[data.signal==signal].pivot(index=["id","arm"],columns="test",values="response").dropna()
    z["delta"] = env["temp_difference"].HS2-env["temp_difference"].HS1
    z["pre"], z["post"] = env["date"].HS1, env["date"].HS2
    z = z.reset_index()
    assert not z.isna().any().any()
    z["fr"] = (z.arm=="FR").astype(float)
    if signal in ("hr","ankle"):
        for (a,b), g in z.groupby(["pre","post"]):
            counts.append(dict(sample="ECG" if signal=="hr" else "Other",pre=int(a),post=int(b),
                               FR=int(g.fr.sum()),AC=int(len(g)-g.fr.sum())))
    if signal in ("hr","ankle"):
        sampleset = set(z.id)
    assert set(z.id)==sampleset
    subsets = {"full":z, **{f"omit_{k}_{d}":z[z[k]!=d] for k in ["pre","post"]
                            for d in sorted(z[k].astype(int).unique())}}
    if signal in ref.index:
        subsets["dates"] = z
    for name,g in subsets.items():
        n = len(g)
        nf = int(g.fr.sum())
        row = dict(signal=signal,model=name,FR=nf,AC=n-nf)
        if signal not in ref.index:
            change = (g.HS2-g.HS1).groupby(g.arm).mean()
            descriptive.append(dict(**row,raw_change_difference=change.FR-change.CC))
            continue
        x = g[["fr","HS1"]].copy()
        if name=="dates":
            indicators = pd.get_dummies(g[["pre","post"]].astype(str),drop_first=True,dtype=float)
            x = pd.concat([x,indicators],axis=1)
            assert np.linalg.matrix_rank(sm.add_constant(x.assign(delta=g.delta)))==x.shape[1]+1
        else:
            x["delta"] = g.delta
        x = sm.add_constant(x,has_constant="add")
        if np.linalg.matrix_rank(x)!=x.shape[1] or n<=x.shape[1]:
            raise ValueError(f"Check design for {signal} {name}")
        fit = sm.OLS(g.HS2,x).fit()
        h = fit.get_influence().hat_matrix_diag.max()
        low = high = np.nan
        if h < 1-1e-9:
            low,high = fit.get_robustcov_results(cov_type="HC3",use_t=True).conf_int()[1]
        if name=="full":
            np.testing.assert_allclose([nf,n-nf,fit.params.fr,low,high],
                ref.loc[signal,["FR","AC","beta","low","high"]].to_numpy(float),atol=1e-8,rtol=0)
        out.append(dict(**row,beta=fit.params.fr,low=low,high=high,df=int(fit.df_resid),
                        max_leverage=h,interval="HC3" if np.isfinite(low) else "unit leverage"))
results = pd.DataFrame(out)
assert len(results)==77 and len(descriptive)==30
results.to_csv(R/"testing_days.csv",index=False,float_format="%.9g")
pd.DataFrame(counts).to_csv(R/"testing_day_counts.csv",index=False)
pd.DataFrame(descriptive).to_csv(R/"testing_days_descriptive.csv",index=False,float_format="%.9g")
print(results.pivot(index="signal",columns="model",values="beta").round(3).to_string())
print(results.groupby(["model","interval"]).size())
print(results[results.model=="dates"][["signal","low","high"]])
