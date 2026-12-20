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

