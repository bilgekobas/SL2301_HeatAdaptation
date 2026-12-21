# AC versus FR heat-test analysis

## Current paper

One participant-level ANCOVA compares FR with AC (coded CC). At each visit the outcome is afternoon minus morning. Regress the POST response on an intercept, FR indicator, PRE response and the PRE-to-POST change in the afternoon-minus-morning operative temperature proxy. The proxy averages dry-bulb and globe temperature. Use HC3 t intervals with n minus four degrees of freedom. This exploratory analysis was developed after data collection. Participants shared room tests, so intervals do not capture all environmental uncertainty.

* For ankle, neck, HR, lnRMSSD, systolic and diastolic BP use the final 90 minutes of each period. Apply Holm across these six. Require 15 valid skin minutes, three valid five-minute ECG epochs or one BP reading in each period at both tests. The exploratory gradient uses simultaneous ankle minus neck. MAP and pulse pressure form a separate two-outcome family.
* Use all retained morning and afternoon minutes outside lunch for exploratory CBT, with the corresponding full-session temperature contrast. The matched-clock-minute checks are in [CBT results](results/cbt_models.csv).
* Use 16:30 minus 12:30 for thermal sensation, discomfort and preference. Treat ordered categories as numeric scores. Apply Holm across the three votes. Use the same 90-minute environmental contrast throughout.

The [paper estimates](results/paper_models.csv) contain the main results, a restriction to people who attended both tests with participants from both arms, and two alternative morning references for 16:30 (10:30 alone or the mean of 10:30 and 12:30). The restriction leaves only three AC participants. The early vote is a scheduled observation during the test day and does not consistently represent pre-entry conditions. The adjusted discomfort estimate falls from +1.09 to +0.73 points using the earlier reference. Averaging both morning votes gives +0.88 points (95% CI −0.20 to +1.96). No thermal contrast survives Holm correction within its reference. Blank Holm fields indicate exploratory DPG and CBT.

### Reproduce the results

Use Python 3.12 and run these commands from the repository root in an activated environment.

~~~bash
cd analysis_v2
python -m pip install -r requirements.txt
python run.py --public
~~~

This route checks all 32 paper contrasts from [aggregate sums](results/paper_sums.csv) and the existing CBT aggregates. For the residual a from regressing the arm indicator on the other predictors, xx is sum(a²), xy is sum(a × POST response) and hc3 is sum((a × residual / (1 − leverage))²). The estimate is xy/xx and its standard error is sqrt(hc3)/xx. This checks arithmetic only. Recreating eligibility, individual plots and descriptive curves requires authorized data.

### Full workflow with authorized data

See [INPUTS.md](INPUTS.md) for the private study layout. Do not commit raw data, identifiers, private outputs, individual figures or executed notebooks.

~~~bash
python run.py --study "/path/to/01 Data"
~~~

To reuse validated ECG epochs add --epochs "/path/to/hrv_processed.csv". With prepared data already in data/ run python run.py. The runner rebuilds ECG from the study directory when needed, prepares the other sources, and invokes derived_bp.py (including reproduce.py), cbt.py, check_cbt.py, paper_models.py (including regional.py), vote_ordinal.py, paper_figures.py, perception.py and paper_check.py. The upstream skin-validity and sedentary flags come from the archive. One POST ECG without accelerometry uses the sustained HR-change screen. CBT uses the flagged recovery mask in prepare_cbt.py. Original drink times are unknown.

The final six main and seventeen supplementary panels are in figures/paper, with PNGs and vector PDFs. Use Oswald Regular and Bold in assets to match the private project. The scripts fall back to DejaVu Sans. Each trajectory point is an equal-weight mean of the available participant means for that 15-minute interval. ECG epochs are assigned by midpoint. Counts vary and bins with fewer than three participants are omitted. Raw participant responses and means are descriptive. The coefficient above each panel is adjusted.

The private project also provides the manuscript and supplement Quarto sources. Run python run.py --render with Quarto on PATH and the private sources present. The paper does not use the historical analysis variants or the older standalone figures elsewhere in this directory. Earlier scripts and results are retained for audit only.


## Figure conventions

In paired figures, labels identify participants by study code. Thin lines connect their two visits. Open diamonds and error bars show observed means and pointwise 95% t intervals. Thermal panels 5 and S6 show adjusted differences in points above observed within-arm POST minus PRE changes with paired t intervals. In physiological panels the upper bracket reports the adjusted FR minus AC contrast with its HC3 interval and Hedges’ g, calculated using the pooled POST response SD. The lower brackets report adjusted within-arm standardized changes ($g_z^*$). We predicted POST at the pooled PRE and temperature-change means, subtracted the pooled PRE mean and divided by the arm-specific SD of individual changes. Both standardized measures use small-sample corrections and percentile intervals from 20,000 arm-stratified bootstrap draws, excluding singular fits and undefined estimates. Within-arm values use different denominators. The ANCOVA arm coefficient is the direct comparison.

S1 averages available test days equally in five-minute bins with at least three readings. Shading gives the range across days. S1b preserves the individual tests. S2b, S3b and S4b subtract each participant’s first 30-minute mean separately for each visit and session. Each subsequent 15-minute interval requires paired visits, at least half coverage in both reference and interval, and at least three participants. Bars on group trajectories show pointwise 95% t intervals. The ID-labelled paired plots and the individual data behind the figures are private.

## Ordinal sensitivity

The [ordinal models](scripts/vote_ordinal.py) use the original 12:30 and 16:30 ratings, a participant random intercept, arm by visit by period interactions and a common slope for session temperature centred within visit and period. The [interaction odds ratios](results/vote_interactions.csv) compare POST versus PRE changes in afternoon versus morning cumulative odds between FR and AC. Higher categories mean warmer sensation, greater discomfort or a preference toward warmth. Profile intervals are wide. Holm adjustment covers three likelihood ratio tests. S7 shows [event probabilities](results/vote_events.csv) integrated over participant effects at pooled visit-period temperatures with approximate 95% intervals and observed counts. The [category results](results/vote_probabilities.csv) preserve the full observed distribution. The public check verifies the summary arithmetic and event probabilities. Model refitting requires authorized individual data.

## Physiology and thermal perception

[Figure 6 estimates](results/perception_comparison.csv) compare participant changes using arm-centred pooled ranks. The first five outcomes use changes in daily responses. The sixth compares changes in afternoon ankle levels and the 16:30 ratings. [Paired differences](results/perception_paired_differences.csv) use the same participants in both columns with 20,000 bootstrap resamples within arms. The two-sided p values use 99,999 within-arm shuffles. Holm covers all 12 displayed correlations. These analyses are exploratory and do not account for clustering by shared test. See [physiological, behavioural and perceptual adaptation](Literature_comparison.md) and [BibTeX references](references.bib).

Run scripts/perception.py after paper_figures.py with authorized inputs to generate Figure 6 and S8–S10b. Public checks verify arithmetic and consistency of the aggregate files. Participant scatterplots, study codes, bootstrap inputs and manuscript sources remain private.
