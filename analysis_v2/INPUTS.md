# Private input columns

## bp_readings.csv

part_id, date, scenario, condition, time_raw, sbp, dbp

## climate_sensor_windows.csv

date, time, tg, tdb, rh

## hrv_processed.csv

part_id, scenario, condition, datetime_start, is_ok_session, is_ok_sedentary, bpm_mean, hrv_rmssd, screen, max_sustained_change_bpm, accelerometer_primary, accepted

## questionnaire.csv

Participant, Date, Scenario, Time, TQ1_scale, TQ2_scale, TQ3_scale, NASA1, NASA2, NASA3, NASA4, NASA5

## questionnaire_matched_labels.csv

id, test, time, tsv, tcv, tpv

## sessions.csv

id, date, scenario, condition, session_start, session_end, lunch_start, lunch_end, ignore

## skin_processed.csv

part_id, date, time, skin_temp_neck, skin_temp_ankle, is_ok_consecutive_neck, is_ok_consecutive_ankle, condition, scenario, is_ok_not_break


## room_monitoring.csv

arm, interval, n, tdb, tg, rh, proxy

## Original study layout for --study

Paths below are relative to the supplied directory. The private source workbook must retain the Sessions_PartMeta and Participants Meta sheets. Clock times are Europe/Berlin local time.

```text
01 Climate/
  00_SensorData.csv
  00_CC_sensor_box.csv
  00_FR_sensor_box.csv
02 Physio/
  00_Participants_Sessions_Meta_Pseud.xlsx
  02_SessionData/*/ECG/*/*Calibrated_SD.csv
  03_ProcessedData/
    00_BPData.csv
    00_ThermalComfortFeedback.csv
    01_AllSkinTemp_flagged.csv
    02_AllHRV_withSed.csv
```

Use the processed physiology copy of the vote file, whose observed codes match the study analysis. The top-level copy differs on three sensation entries. The workbook-derived participant_summary.csv is a descriptive cross-check. It is not required for fitting. The label file supports the supplementary code audit.

## CBT input for the current full workflow

data/cbt_minutes.csv contains id, scenario, minute (local minutes from midnight), temperature (one-minute median), recovery (True means exclude) and top (environmental proxy). Create it with scripts/prepare_cbt.py from the analysis root with PHYSIO_ROOT set to the study 02 Physio directory. The --study runner sets this variable automatically.

Additional inputs are 02 Physio/02_SessionData/YYMMDD/CBT/M??.csv (original semicolon-separated monitor exports) and 02 Physio/03_ProcessedData/01_AllCBT.csv for verification. The existing session workbook supplies pill serials. The script searches all monitors for the assigned serial and checks unique time–temperature records against the archive. Full-session proxy values come from the HS channel in 01 Climate/00_SensorData.csv. The earlier heat-test window file alone omits portions of the morning.
