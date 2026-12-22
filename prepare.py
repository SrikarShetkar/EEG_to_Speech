"""Explicit manifest -> native-rate EEG/audio cache. Offline zero-phase analysis."""
import argparse,csv,json
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy import signal
from experiment import RATE,Run,save

def audio_features(wav):
    import soundfile as sf
    import librosa
    a,sr=sf.read(wav,always_2d=True)
    a=a.mean(1)
    f=Fraction(22050,int(sr));a=signal.resample_poly(a,f.numerator,f.denominator)
    # Exact declared representation for this implementation: magnitude, Slaney mel, log1p.
    spec=np.abs(librosa.stft(a,n_fft=1024,hop_length=256,center=True))
    mel=np.log1p(librosa.filters.mel(sr=22050,n_fft=1024,n_mels=80,fmin=0,fmax=8000,htk=False,norm='slaney')@spec).T
    env=np.abs(signal.hilbert(a))
    env=signal.sosfiltfilt(signal.butter(4,8,fs=22050,output='sos'),env)
    times=np.arange(len(mel))/RATE
    env=np.interp(times,np.arange(len(env))/22050,env)
    return times,env,mel

def read_raw(path):
    import mne
    ext=Path(path).suffix.lower()
    readers={'.bdf':mne.io.read_raw_bdf,'.edf':mne.io.read_raw_edf,'.set':mne.io.read_raw_eeglab,'.vhdr':mne.io.read_raw_brainvision,'.fif':mne.io.read_raw_fif}
    if ext not in readers:raise ValueError(f'Unsupported EEG extension {ext}')
    return readers[ext](path,preload=True,verbose='ERROR')

def prepare(manifest,out,channels_file):
    manifest=Path(manifest);root=manifest.parent;out=Path(out);out.mkdir(parents=True,exist_ok=True)
    names=[x.strip() for x in Path(channels_file).read_text().splitlines() if x.strip()]
    if len(names)!=128 or len(set(names))!=128:raise ValueError('Supply exactly 128 unique canonical EEG channel names')
    entries=list(csv.DictReader(manifest.open()))
    if not entries:raise ValueError('Empty manifest')
    if len({(r['subject'],r['stimulus']) for r in entries})!=len(entries):raise ValueError('Duplicate keys')
    audits=[]
    for r in entries:
        raw=read_raw(root/r['eeg']);sr=raw.info['sfreq'];missing=set(names)-set(raw.ch_names)
        if missing:raise ValueError(f'Missing canonical channels: {missing}')
        x=raw.get_data(picks=names).T*1e6
        bad=set(raw.info['bads'])
        if r.get('channels_tsv'):
            with (root/r['channels_tsv']).open() as f:
                bad.update(c['name'] for c in csv.DictReader(f,delimiter='\t') if c.get('status','').lower()=='bad')
        good=np.array([n not in bad for n in names])
        if not good.any():raise ValueError('No good EEG channels')
        if not np.isfinite(x[:,good]).all():raise ValueError('Nonfinite good EEG data')
        x[:,good]-=x[:,good].mean(1,keepdims=True)
        x[:,~good]=0
        # Explicitly offline; filtering is zero-phase and not a streaming-causality claim.
        x=signal.sosfiltfilt(signal.butter(4,[1,40],fs=sr,btype='bandpass',output='sos'),x,axis=0)
        times,env,mel=audio_features(root/r['audio'])
        offset=float(r['eeg_offset_s']);xt=times+offset
        margin=2
        valid=(times>=margin)&(times<=times[-1]-margin)&(xt>=margin)&(xt<=(len(x)-1)/sr-margin)
        if valid.sum()<int(10*RATE):raise ValueError(f'Insufficient aligned recording: {r}')
        # anti-alias before interpolating at vocoder frame rate (40 Hz lowpass above)
        aligned=np.column_stack([np.interp(xt[valid],np.arange(len(x))/sr,x[:,i]) for i in range(x.shape[1])])
        save(Run(r['subject'],r['stimulus'],aligned,env[valid],mel[valid],'REAL_MANIFEST'),out)
        audits.append({'subject':r['subject'],'stimulus':r['stimulus'],'eeg_rate':sr,'offset_s':offset,'bad_channels':sorted(bad),'frames':int(valid.sum()),'audio_start_frame':int(np.flatnonzero(valid)[0]),'eeg_path':r['eeg'],'audio_path':r['audio']})
        print(r['subject'],r['stimulus'],int(valid.sum()))
    (out/'preparation_audit.json').write_text(json.dumps(audits,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('channels');p.add_argument('out');a=p.parse_args();prepare(a.manifest,a.out,a.channels)
