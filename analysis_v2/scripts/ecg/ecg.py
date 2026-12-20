from extract import *
import sys,zipfile
sys.path.insert(0,'.deps')
from scipy import signal,ndimage
from scipy.integrate import trapezoid
out=Path('results')
out.mkdir(exist_ok=True)
leads=['LA-RA','LL-LA','LL-RA']
def detect(t,x):
    # Filter each lead, then estimate a local threshold using 15-second blocks.
    y=signal.sosfiltfilt(signal.butter(3,[7,25],fs=128,btype='bandpass',output='sos'),np.nan_to_num(x))
    lo,hi=np.percentile(y[::5],[0.5,99.5])
    if -lo>hi:y*=-1
    n=1920
    z=np.pad(y,(0,(-len(y))%n),mode='edge').reshape(-1,n)
    amp=np.percentile(z,99.5,axis=1)
    noise=np.median(abs(z),axis=1)
    th=np.maximum(.025,.47*ndimage.median_filter(amp,5,mode='nearest'))
    i=signal.find_peaks(y,distance=36,height=np.repeat(th,n)[:len(y)])[0]
    # Subsample estimate from the three points around each local maximum.
    delta=.5*(y[i-1]-y[i+1])/(y[i-1]-2*y[i]+y[i+1])
    p=t[i]+delta/128
    rr=np.diff(p)*1000
    gaps=np.r_[0,np.cumsum(np.diff(t)>.025)]
    ok=(rr>=300)&(rr<=1500)&(np.diff(gaps[i])==0)
    if len(rr):ok &= abs(rr/ndimage.median_filter(rr,11,mode='nearest')-1)<=.2
    snr=y[i]/np.maximum(noise[i//n],.001)
    return p,rr,ok,snr
def analyse(row,files):
    key=row.key
    dest=out/(key+'.csv')
    if dest.exists():return
    base=pd.Timestamp(row.date).tz_localize('Europe/Berlin').timestamp()
    sec=lambda v:3600*v.hour+60*v.minute+v.second
    start,end=sec(row.session_start),sec(row.session_end)
    tt=[];xx=[]
    for f in files:
        with np.load(f) as a:
            t=a['t']/1000-base
            use=(t>=start-30)&(t<end+30)
            if use.any():
                tt.append(t[use]);xx.append(a['x'][:,use])
    if not tt:raise ValueError('no time overlap '+key)
    t=np.concatenate(tt);x=np.concatenate(xx,axis=1)
    if np.any(np.diff(t)<=0):
        t,ix=np.unique(t,return_index=True);x=x[:,ix]
    assert abs(np.median(np.diff(t))*128-1)<.01
    peaks=[detect(t,v) for v in x[1:]]
    np.savez_compressed(out/(key+'.npz'),**{lead:np.c_[p,np.r_[np.nan,r],np.r_[False,o],s] for lead,(p,r,o,s) in zip(leads,peaks)})
    rows=[]
    for st in range(start,end-299,60):
        left,right=t.searchsorted([st,st+300])
        a=x[0,left:right]
        rec=dict(part_id=row.part_id,condition=row.condition,scenario=row.scenario,key=key,date=row.date.date(),minute=st//60,
            clock='%02d:%02d'%(st//3600,st//60%60),coverage=len(a)/38400,acc_sd=np.std(a) if len(a) else np.nan)
        candidates=[]
        for lead,(p,r,o,s) in zip(leads,peaks):
            l,h=p.searchsorted([st,st+300])
            if h-l<100:continue
            u=p[l+1:h];rr=r[l:h-1];ok=o[l:h-1]
            snr=np.median(s[l:h])
            if ok.sum()<80:continue
            good=rr[ok];dur=good.sum()/300000
            hr=60000/good.mean()
            score=min(dur,1)+.02*min(snr/20,1)
            candidates.append((score,lead,dur,hr,snr,u,rr,ok))
        rec['accepted']=False
        if candidates:
            _,lead,dur,hr,snr,u,rr,ok=max(candidates,key=lambda v:v[0])
            agree=sum(abs(c[3]-hr)<3 and c[2]>=.90 for c in candidates)
            rec.update(lead=lead,valid_time=dur,bpm=hr,snr=snr,agree=agree,rr_count=len(rr),flagged=int((~ok).sum()))
            dif=np.diff(rr)[ok[1:]&ok[:-1]]
            if dur>=.95 and .99<=rec['coverage']<=1.001 and snr>=6 and 40<=hr<=200 and len(dif)>0:
                v=rr[ok];q=u[ok]
                rmssd=np.sqrt(np.mean(dif**2))
                rec.update(accepted=True,rmssd=rmssd,sdnn=v.std(ddof=1),pnn50=100*np.mean(abs(dif)>50))
                if np.diff(np.r_[st,q,st+300]).max()<=5:
                    series=np.interp(np.arange(st,st+300,.25),q,v)
                    f,power=signal.welch(series,fs=4,nperseg=512,noverlap=256,detrend='linear')
                    def band(lo,hi):
                        b=(f>=lo)&(f<hi)
                        return trapezoid(power[b],f[b])
                    lf,hf=band(.04,.15),band(.15,.4)
                    rec.update(lf=lf,hf=hf,lf_hf=lf/hf if hf else np.nan)
        rows.append(rec)
    df=pd.DataFrame(rows)
    df.to_csv(dest,index=False)
    print(key,row.session_id,len(df),df.accepted.sum(),flush=True)
if __name__=='__main__':
    m=meta()
    raw=list(root.glob('02_SessionData/*/ECG/*/*Calibrated_SD.csv'))
    pending={}
    for row in m[m.ignore==0].itertuples():
        files=[cache/(f.parent.name+f.stem+'.npz') for f in raw if f.parent.name==row.key and ('_'+row.ecg_id+'_') in f.name]
        if files:pending[row.key]=(row,files)
    if set(pending)!=set(m.loc[m.ignore==0,'key']):
        raise RuntimeError('Missing source recording. Inspect the session and device manifest.')
    for row,files in pending.values():
        analyse(row,files)
