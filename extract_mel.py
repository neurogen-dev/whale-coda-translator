import pandas as pd, numpy as np, os, math, time
from scipy.io import wavfile
from scipy.signal import resample_poly, spectrogram
SR=32000
NFFT=1024; HOP=512; NMEL=64; FMAX=12000.0
# mel filterbank (HTK-ish)
def hz2mel(hz): return 2595*np.log10(1+hz/700.0)
def mel2hz(m): return 700*(10**(m/2595.0)-1)
def mel_fb(nmel,nfft,sr,fmax):
    mel=np.linspace(hz2mel(0),hz2mel(fmax),nmel+2); hz=mel2hz(mel)
    bins=np.floor((nfft+1)*hz/sr).astype(int); fb=np.zeros((nmel,nfft//2+1))
    for i in range(nmel):
        l,r,c=bins[i],bins[i+1],bins[i+2]
        if r==l: r=l+1
        if c==r: c=r+1
        for k in range(l,min(r,nfft//2+1)): fb[i,k]=(k-l)/max(1,r-l)
        for k in range(r,min(c,nfft//2+1)): fb[i,k]=(c-k)/max(1,c-r)
    return fb
FB=mel_fb(NMEL,NFFT,SR,FMAX)
def extract(path):
    sr,x=wavfile.read(path)
    if x.ndim>1: x=x.mean(axis=1)
    x=x.astype(np.float32)
    if sr!=SR:
        g=math.gcd(SR,sr); x=resample_poly(x,SR//g,sr//g).astype(np.float32)
    start=int(0.30*SR); L=int(2.0*SR); seg=x[start:start+L]
    if len(seg)<L: seg=np.pad(seg,(0,L-len(seg)))
    seg=seg-seg.mean(); seg=seg/(np.max(np.abs(seg))+1e-9)
    f,t,S=spectrogram(seg,fs=SR,window='hann',nperseg=NFFT,noverlap=NFFT-HOP,nfft=NFFT,mode='magnitude')
    P=(S**2)
    M=FB@P
    lm=np.log10(M+1e-8)
    lm=(lm-lm.mean())/(lm.std()+1e-6)
    return lm.astype(np.float32)
if __name__=='__main__':
    j=pd.read_csv('labels/join.csv')
    t0=time.time(); X=[]; ids=[]; labels=[]; units=[]; dates=[]
    for k,r in j.iterrows():
        p=f'/tmp/w2h/dswp_audio/{int(r['clip'])}.wav'
        if not os.path.exists(p): continue
        try: m=extract(p)
        except Exception as e:
            print("FAIL",r['clip'],e); continue
        X.append(m); ids.append(int(r['clip'])); labels.append(r.CodaType); units.append(r.Unit); dates.append(r.Date)
        if len(X)%200==0: print(len(X),"done",round(time.time()-t0,1),"s")
    X=np.stack(X); np.savez_compressed('mel_dataset.npz',X=X,ids=np.array(ids),labels=np.array(labels,dtype=object),units=np.array(units,dtype=object),dates=np.array(dates,dtype=object))
    print("saved",X.shape,"time",time.time()-t0)
