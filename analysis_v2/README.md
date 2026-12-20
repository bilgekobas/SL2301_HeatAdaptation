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

The public release contains code and aggregate outputs only. The local project also holds pseudonymized inputs, figures with participant labels and manuscript files. Historical repository tables are not substitutes for the updated ECG data. Use a private working copy with authorized data. Do not commit generated participant files or credentials.

Use Python 3.12 with numpy, pandas, scipy, matplotlib, statsmodels and openpyxl. From the project root, provide data/sessions.csv, skin_processed.csv, bp_readings.csv, climate_sensor_windows.csv, questionnaire.csv and hrv_processed.csv under data, plus Oswald_400Regular.ttf and Oswald_700Bold.ttf under assets. See the input column list in INPUTS.md. Run in this order.

1. python scripts/reproduce.py
2. python scripts/sensitivity.py
3. python scripts/windows.py
4. python scripts/contrasts.py
5. python optional_bayesian/analysis.py
6. python scripts/derived_bp.py
7. python scripts/testing_days.py

The second script checks the primary estimates and intervals independently using statsmodels and rebuilds the Bayesian inputs. The third reuses the manuscript model and figure routines. The sixth recalculates exploratory MAP and pulse pressure separately. No Internet connection is required once inputs and dependencies are available.

## Optional ECG rebuild

Set PHYSIO_ROOT to the study physiology directory. Run extract.py, ecg.py, merge_windows.py and screen.py from scripts/ecg in that order, using absolute script paths from a fresh private working directory. Inputs include the pseudonymous Sessions_PartMeta worksheet, date/device Shimmer calibrated SD exports and existing movement flags in 03_ProcessedData/02_AllHRV_withSed.csv. The old cardiac values are used only for comparison. Copy the resulting hrv_processed.csv into the private data directory. Inspect extraction errors and coverage before analysis.

The detector filters three leads at 7–25 Hz and refines local peaks. Intervals outside 300–1500 ms, more than 20% from the local 11-beat median or spanning sample gaps over 25 ms are excluded. Epochs require 95% retained RR duration, 99–100.1% sample coverage, peak-to-noise ratio ≥6 and 40–200 bpm. HR uses mean retained RR and RMSSD uses only adjacent retained intervals. This is automated screening without manual beat adjudication. The combined movement filter uses the previous sedentary flag and acceleration magnitude SD ≤0.5 m/s². When acceleration is unavailable, two adjacent 15-second median HR estimates must both deviate by ≥15 bpm in the same direction from the preceding minute to flag a possible movement episode. Overlapping epochs are excluded. This proxy can remove real physiological variation and miss movement. The screen.py diagnostic target flag describes an earlier fixed-hour check. The manuscript selects its own session-relative epochs.


## Testing dates

The final script checks the 11 original FR minus AC coefficients and HC3 intervals against the existing result tables. It uses the paired sample for each outcome. The six physiological contrasts retain the 90-minute specification. The other five are exploratory derived blood pressures and thermal scores (16:30 minus 12:30). No additional hypothesis tests were run.

- [Date sensitivity](results/testing_days.csv) gives the original model (full), additive categorical PRE and POST dates replacing temperature change (dates), and five original-model refits omitting all pairs attending the indicated June date. Each fit retains arm and the PRE response. Date indicators span the temperature term. Intervals use participant HC3 and residual t degrees of freedom, with blanks at unit leverage. These intervals cannot account for shared-day dependence.
- [Schedule](results/testing_day_counts.csv) gives counts by PRE and POST day of June. Only two of five observed pairs contain both arms. All three people tested on 7 June were in AC and returned on 23 June.
- [Descriptive task ratings](results/testing_days_descriptive.csv) gives FR minus AC mean changes from PRE to POST in the afternoon minus morning scores for five ancillary items. These are unadjusted descriptive checks. Verify performance coding before interpretation.

The ankle contrast stayed negative across omissions (−0.466 to −0.045 °C). Replacing temperature change with dates moved it from −0.325 to −0.165 °C, HR from −2.50 to +0.18 bpm and lnRMSSD from +0.138 to +0.022 ln(ms). All eleven date-model intervals included zero. Omissions change the sample as well as the conditions. Omitting 23 June caused unit leverage for every endpoint. Omitting 22 June left just six ECG participants and highly unstable intervals. Interpret these as influence checks.
