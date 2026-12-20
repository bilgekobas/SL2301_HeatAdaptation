# AC versus FR | Heat-test analysis, version 2

This exploratory revision compares free-running offices (FR) with continuous air conditioning (AC, coded CC in the files). The earlier mixed-model analyses remain in their original directories. This analysis uses only PRE and POST heat tests.

![Adjusted ECG estimates](results/ECG_contrasts.svg)

## What changed

We rebuilt HR and lnRMSSD from 128 Hz Shimmer ECG. Thirteen people contributed both outcomes (7 FR, 6 AC). One FR recording lacked usable PRE periods. At POST one missing accelerometer record was screened using sustained HR changes. The aggregate 90-minute estimates were −2.50 bpm for HR (95% CI −9.39 to 4.39) and +0.138 ln(ms) for lnRMSSD (−0.175 to 0.451). Both Holm p-values were 1.000. These data allow effects in either direction. Separate PRE and POST temperature terms changed the HR estimate to +0.16 bpm. Only three PRE and two POST test dates contributed, so day effects cannot be separated reliably from thermal conditions.

## Analysis

At each heat test we subtracted the final 90-minute morning mean from the final 90-minute afternoon mean. The windows ended at lunch start and session end. Each period required three complete non-overlapping clock-aligned five-minute ECG epochs, 15 valid skin minutes or one BP observation. We averaged natural-log RMSSD across epochs. All six physiological outcomes used participant-level POST response regressed on arm, PRE response and the PRE-to-POST change in afternoon-minus-morning temperature. The temperature proxy was (dry-bulb + globe)/2. We used HC3 t intervals and Holm adjustment over HR, lnRMSSD, ankle, neck, systolic BP and diastolic BP separately per specification.

Between-arm g uses the adjusted arm coefficient divided by the pooled observed POST SD, corrected with J(n−2). The within-arm estimates use a common pooled PRE and temperature reference, the arm-specific SD of paired changes and J(n_arm−1). These secondary standardized changes are not a direct arm comparison. Percentile intervals use 20,000 arm-stratified participant resamples. Neither participant bootstrap nor HC3 captures clustering by shared test date.

Results include 60/90/120-minute epochs, alternative temperature terms, coverage and movement checks and optional Bayesian sensitivity with five prior settings. The 120-minute windows can begin within the first half hour. See results/sensitivity.csv for complete model outputs. The alternatives were examined after data collection. Their p-values are not adjusted across specifications. Bayesian checks are separate from the manuscript analysis.

## Reproduction and data access

Use Python 3.12. Run the following in the fork from the repository root, with an activated virtual environment. The packages in requirements.txt match the analysis environment.

```bash
cd analysis_v2
python -m pip install -r requirements.txt
python run.py --public
```

This route uses only committed aggregates. It recalculates the adjusted FR minus AC contrasts and HC3 intervals for 12 existing endpoints and five exploratory within-day CBT specifications from partial-regression sums, recalculates the three Holm families, checks the published estimates and redraws the ECG sensitivity figure. The adjusted gradient is exploratory with no multiplicity test. For each outcome a is the residual of regressing the FR indicator on intercept, PRE response and temperature change. The coefficient is sum(a*y)/sum(a²). The HC3 standard error is sqrt(sum((a*residual/(1-leverage))²))/sum(a²), using residuals and leverage from the full model. Intervals use n−4 degrees of freedom. This checks aggregate arithmetic. It cannot verify artifact screening, participant selection, bootstrap resampling or raw inputs.

### Full workflow with authorized data

```bash
python run.py --study "/path/to/01 Data"
```

Allow several GB of temporary space for 28 Shimmer sessions. An alternative for a validated v2 ECG file is:

```bash
python run.py --study "/path/to/01 Data" --epochs "/path/to/hrv_processed.csv"
```

With the complete prepared data folder already present, run **python run.py**. Paths are relative to analysis_v2. Quarto CLI and the two private manuscript sources are needed only for **--render**. To reproduce the numerical tables separately use **quarto render Tables.qmd --to docx** with a Jupyter Python kernel after a full run. Font files in assets are optional. Matplotlib falls back to DejaVu Sans. Use the licensed Oswald 400 and 700 files from the private package to match manuscript typography.

This directory contains no raw participant data. Legacy processed HRV and climate tables elsewhere in the repository cannot replace the new ECG epochs or original sensor files. See [INPUTS.md](INPUTS.md) for the study archive layout. The full route starts with calibrated ECG and original climate logs, session metadata, and the archived BP, questionnaire, skin and sedentary-flag files. It does not reconstruct the upstream skin validity or historical sedentary flags from unflagged data. Generated files may contain participant identifiers. Keep the work directory private and inspect changes before any commit.

### Execution order

1. scripts/ecg/extract.py, ecg.py, merge_windows.py and screen.py build epochs in a fresh temporary folder. The runner sets PHYSIO_ROOT.
2. scripts/prepare_inputs.py aligns the other sources to the paired cohort and reads room channels by name. For AC the raw column before rh is airout. The previously merged AC rh column was shifted. Ten weekday means between 8 and 21 June receive equal weight. These summaries characterize room conditions, not personal dose.
3. scripts/derived_bp.py runs reproduce.py and then calculates MAP and pulse pressure. sensitivity.py verifies main coefficients and builds the window and Bayesian inputs. windows.py and contrasts.py draw sensitivity figures.
4. scripts/regional.py pairs valid ankle and neck minutes before subtraction, fits the gradient, and summarizes room conditions and raw thermal votes. The exploratory FR minus AC gradient was −0.37 °C (95% CI −0.88 to +0.14). The six-outcome Holm family is unchanged.
5. optional_bayesian/analysis.py runs the separate prior checks. scripts/public_models.py exports aggregate sums and verifies interval arithmetic. scripts/validate.py checks estimates, independent HC3 agreement, Holm adjustments, exposure and vote summaries.

## ECG details

The detector filters three leads at 7–25 Hz and refines local peaks. Intervals outside 300–1500 ms, more than 20% from the local 11-beat median or spanning sample gaps over 25 ms are excluded. Epochs require 95% retained RR duration, 99–100.1% sample coverage, peak-to-noise ratio ≥6 and 40–200 bpm. HR uses mean retained RR and RMSSD uses only adjacent retained intervals. This is automated screening without manual beat adjudication. The combined movement filter uses the previous sedentary flag and acceleration magnitude SD ≤0.5 m/s². When acceleration is unavailable, two adjacent 15-second median HR estimates must both deviate by ≥15 bpm in the same direction from the preceding minute to flag a possible movement episode. Overlapping epochs are excluded. This proxy can remove real physiological variation and miss movement. The screen.py diagnostic target flag describes an earlier fixed-hour check. The manuscript selects its own session-relative epochs.

## Exploratory core body temperature

The only CBT outcome plotted is the difference in pill temperature between afternoon and morning, in °C. Both plots use −0.2 to 0.8 °C. Full sessions use all retained clock-minute medians outside lunch. At least one observation per period at both visits is required. The model adjusts POST response for PRE response and the change in the corresponding environmental temperature contrast. The six main physiological outcomes and their Holm family remain unchanged.

The [adjusted estimates](results/cbt_models.csv) give participant-level HC3 t intervals and nominal p-values. The full estimate was +0.038 °C (95% CI −0.165 to +0.240). The same_env check computes the environmental means on retained minutes within each visit. The matched, matched30 and matched60 checks restrict the outcome and environmental proxy to identical clock minutes across visits, separately for morning and afternoon. Minimum overlap is one, 30 or 60 minutes in each period. FR counts fall from eight to seven, six and five while all six AC participants remain. These changes confound timing and sample composition. The intervals include zero. Similar temperatures and differences in heat storage cannot be established.

Run **python scripts/check_cbt.py** in a public fork to reconstruct the five estimates and intervals from [aggregate sums](results/cbt_sums.csv). The public runner also performs this check. With authorized inputs, **python scripts/cbt.py** builds the paired records, coverage, aggregate sums and manuscript plots. The full runner also calls scripts/prepare_cbt.py when --study is supplied. No individual traces, participant-labelled figures or paired files are included in this release.

The recovery screen excludes medians outside 36–39 °C and jumps of at least 0.50 °C from the preceding minute. A drop of at least 0.50 °C from the preceding five-minute maximum or a reading below 36 °C triggers exclusion through five consecutive clean minutes at or above the prior median minus 0.20 °C. The reference median has a 36.2 °C floor and a 36.5 °C fallback. Drink timing is unknown. These rules are exploratory and cannot guarantee freedom from artefacts.

### Reading the full-session plot

The [observed means](results/cbt_full_summary.csv) use all screened morning and afternoon minutes outside lunch. Each participant contributes equally. The FR minus AC response gap was +0.156 °C at PRE and +0.045 °C at POST. Subtracting these gaps before rounding gives −0.112 °C. This describes the difference in the slopes drawn in the figure.

The upper bracket gives the adjusted POST contrast (+0.038 °C, 95% CI −0.165 to +0.240). ANCOVA estimates the association between PRE and POST responses instead of assigning the PRE response a coefficient of one. The [comparison](results/cbt_interpretation.csv) shows that the PRE-only estimate (+0.0385 °C) changed little when the environmental adjustment was added. This diagnostic uses the same 14 participants and leaves the chosen model and matched-minute analyses unchanged. The public check verifies the gap arithmetic and the full coefficient from aggregate data. Refitting the PRE-only diagnostic requires the private paired data.
