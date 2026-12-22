"""Optional offline Griffin-Lim and intelligibility audit; actual audio only.
Requires native-rate prediction exports and the exact preparation audit.
This is NOT a neural vocoder. No guessed HiFi-GAN mel compatibility.
"""
import argparse,json,csv
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy import signal
import soundfile as sf
import librosa
from pystoi import stoi

def reconstruct(mel,seed):
    # Invert the explicit magnitude-mel log1p contract in prepare.py.
    magnitude=np.expm1(np.maximum(mel,0)).T
    stft=librosa.feature.inverse.mel_to_stft(magnitude,sr=22050,n_fft=1024,power=1.0,fmin=0,fmax=8000,htk=False,norm='slaney')
    return librosa.griffinlim(stft,n_iter=32,hop_length=256,n_fft=1024,center=True,random_state=seed)

def main(a):
    audit=json.loads(Path(a.preparation_audit).read_text())
    lookup={(r['subject'],r['stimulus']):r for r in audit}
    rows=[];waveform_index=[]
    for p in sorted(Path(a.predictions).rglob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            if str(z['provenance'])!='REAL_MANIFEST':raise ValueError('Refuse synthetic waveform metrics')
            sub,stim=str(z['subject']),str(z['stimulus']);r=lookup[(sub,stim)]
            original,sr=sf.read(Path(a.manifest_root)/r['audio_path'],always_2d=True)
            f=Fraction(22050,int(sr));original=signal.resample_poly(original.mean(1),f.numerator,f.denominator)
            start=(int(r['audio_start_frame'])+int(z['start_frame']))*256
            pred=z['pred'];truth=z['truth']
            # Matched nonoverlapping four-second windows; no selected best example.
            for i in range(0,len(pred)-344+1,344):
                yhat=reconstruct(pred[i:i+344],a.seed);oracle=reconstruct(truth[i:i+344],a.seed)
                ref=original[start+i*256:start+i*256+len(yhat)]
                n=min(len(ref),len(yhat),len(oracle))
                if n<22050:continue
                for name,est in [('oracle',oracle),('prediction',yhat)]:
                    rows.append(dict(subject=sub,stimulus=stim,model=p.parent.name,frame=i,condition=name,stoi=float(stoi(ref[:n],est[:n],22050,extended=False)),estoi=float(stoi(ref[:n],est[:n],22050,extended=True))))
                    if a.waveforms:
                        # Exact segment identifier independent of condition and prediction model.
                        start_sample=start+i*256;segment=f'{start_sample}-{start_sample+n}'
                        # Include model and condition in each unique file.
                        model=f'{p.parent.name}_{name}'
                        target=Path(a.waveforms).resolve()/sub/stim/model/f'{segment}.wav'
                        target.parent.mkdir(parents=True,exist_ok=True)
                        if target.exists():raise ValueError(f'Duplicate waveform destination {target}')
                        sf.write(target,est[:n],22050,subtype='FLOAT')
                        waveform_index.append(dict(subject=sub,stimulus=stim,segment=segment,model=model,audio=str(target),start_s=start_sample/22050,end_s=(start_sample+n)/22050))

    if not rows:raise ValueError('No valid real predictions')
    if waveform_index:
        with (Path(a.waveforms)/'waveform_index.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(waveform_index[0]));writer.writeheader();writer.writerows(waveform_index)
    dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('predictions');p.add_argument('preparation_audit');p.add_argument('manifest_root');p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--waveforms',help='Optional private WAV export directory for ASR');main(p.parse_args())
