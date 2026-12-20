from ecg import *
from scipy.stats import t as student
def load_windows():
    df=pd.concat([pd.read_csv(f) for f in sorted(out.glob('*.csv'))],ignore_index=True)
    old=pd.read_csv(root/'03_ProcessedData/02_AllHRV_withSed.csv',usecols=['datetime_start','ecg_id','part_id','scenario','bpm_mean','hrv_rmssd','hrv_hf','is_ok_sedentary'])
    dt=pd.to_datetime(old.datetime_start)
    old['key']=dt.dt.strftime('%y%m%d_')+old.ecg_id
    old['minute']=dt.dt.hour*60+dt.dt.minute
    df=df.merge(old,how='left',on=['key','part_id','scenario','minute'],validate='1:1')
    df['sedentary']=df.is_ok_sedentary.eq('ok').fillna(False)&df.acc_sd.le(.5)
    df['primary']=df.accepted&df.sedentary
    df['HR']=df.bpm.where(df.accepted)
    df['lnRMSSD']=np.log(df.rmssd.where(df.rmssd>0))
    df['lnHF']=np.log(df.hf.where(df.hf>0))
    df['abs_HR_difference']=(df.HR-df.bpm_mean).abs()
    df['abs_RMSSD_difference']=(df.rmssd-df.hrv_rmssd).abs()
    df['period']=np.select([df.minute.between(705,734),df.minute.between(945,974)],['early','late'],'other')
    return df
if __name__=='__main__': load_windows().to_csv('windows.csv',index=False,float_format='%.8g')
