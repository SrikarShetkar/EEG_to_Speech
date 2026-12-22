"""Offline EEG decoding audit. Positive lags mean EEG AFTER the acoustic frame."""
import argparse, csv, json, hashlib, warnings
from pathlib import Path
from dataclasses import dataclass, replace
import numpy as np
from scipy import signal, linalg
from scipy.stats import wilcoxon

RATE=22050/256
@dataclass
class Run:
    subject:str
    stimulus:str
    eeg:np.ndarray
    envelope:np.ndarray
    mel:np.ndarray
    origin:str
    rate:float=RATE

def seed_fixture(out):
    """Synthetic engineering fixture, NOT research data."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(31)
    for stim in range(1,7):
        n=680
        y=signal.sosfiltfilt(signal.butter(2,5,fs=RATE,output='sos'),rng.normal(size=n))
        y=(y-y.mean())/y.std()
        mel=np.log1p(np.exp(y[:,None]*np.linspace(.2,1,8)+rng.normal(size=(n,8))*.15))
        for sub in range(1,4):
            # A known eight-frame post-stimulus response.
            x=rng.normal(size=(n,4))*.35
            x[8:]+=y[:-8,None]*np.array([1,.75,-.45,.25])
            save(Run(f'sub-{sub:03}',f'{stim:02}',x,y,mel,'SYNTHETIC'),out)
def save(r,out):
    np.savez_compressed(Path(out)/f'{r.subject}_stim-{r.stimulus}.npz',subject=r.subject,stimulus=r.stimulus,eeg=r.eeg.astype('f4'),envelope=r.envelope.astype('f4'),mel=r.mel.astype('f4'),origin=r.origin,rate=r.rate)
def load(root):
    runs=[]
    for p in sorted(Path(root).glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            r=Run(str(z['subject']),str(z['stimulus']),z['eeg'],z['envelope'],z['mel'],str(z['origin']),float(z['rate']))
        if len(r.eeg)!=len(r.envelope) or len(r.eeg)!=len(r.mel) or r.eeg.ndim!=2 or r.mel.ndim!=2 or r.envelope.ndim!=1 or not np.isclose(r.rate,RATE): raise ValueError(f'Invalid geometry: {p}')
        if not all(np.isfinite(a).all() for a in (r.eeg,r.envelope,r.mel)): raise ValueError(f'Nonfinite data: {p}')
        runs.append(r)
    if not runs: raise ValueError('No prepared runs')
    if len({(r.subject,r.stimulus) for r in runs})!=len(runs): raise ValueError('Duplicate subject/stimulus')
    if len({(r.eeg.shape[1],r.mel.shape[1],r.origin) for r in runs})!=1: raise ValueError('Mixed dimensions or provenance')
    return runs
def split(runs,mode,held=None):
    stims=sorted({r.stimulus for r in runs}); subjects=sorted({r.subject for r in runs})
    if len(stims)<4: raise ValueError('Need >=4 distinct stimuli')
    # Global holdout of chapter IDs: no repeated audio across train/val/test.
    test_ids=set(stims[-2:]); val_ids={stims[-3]}
    if mode=='loso' and (held not in subjects or len(subjects)<3): raise ValueError('LOSO needs >=3 subjects')
    pool=[r for r in runs if mode!='loso' or r.subject!=held]
    train=[r for r in pool if r.stimulus not in test_ids|val_ids]
    val=[r for r in pool if r.stimulus in val_ids]
    test=[r for r in runs if r.stimulus in test_ids and (mode!='loso' or r.subject==held)]
    if not train or not val or not test: raise ValueError('Empty partition')
    assert not {r.stimulus for r in train}&{r.stimulus for r in val+test}
    if mode=='loso': assert held not in {r.subject for r in train+val}
    return train,val,test
def design(r,lags,cap=0):
    # Same interior for ALL lag grids, so direction comparisons are fair.
    margin=int(np.ceil(.45*r.rate))
    idx=np.arange(margin,len(r.eeg)-margin)
    if cap and len(idx)>cap: idx=idx[np.linspace(0,len(idx)-1,cap,dtype=int)]
    if not len(idx): raise ValueError('Run too short')
    return np.concatenate([r.eeg[idx+lag] for lag in lags],axis=1).astype('f8'),idx
def corr(a,b):
    a=np.asarray(a);b=np.asarray(b)
    a=a-a.mean(axis=0);b=b-b.mean(axis=0)
    den=np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    return float(np.mean(np.divide((a*b).sum(axis=0),den,out=np.zeros_like(den,dtype=float),where=den>1e-14)))
def ridge_fit(train,lags,target,alphas,cap,shuffle=False):
    # Stream over runs; fit intercept and regularization with train statistics only.
    gram=cross=sx=sy=None;n=0
    for i,r in enumerate(train):
        x,ix=design(r,lags,cap)
        if shuffle:
            choices=[t for t in train if t.subject==r.subject and t.stimulus!=r.stimulus]
            if not choices: raise ValueError('Need a different training stimulus for shuffle')
            t=choices[i%len(choices)]; y=getattr(t,target)
            y=y[np.linspace(0,len(y)-1,len(ix),dtype=int)]
        else:y=getattr(r,target)[ix]
        if y.ndim==1:y=y[:,None]
        a=x.T@x;b=x.T@y
        gram=a if gram is None else gram+a
        cross=b if cross is None else cross+b
        sx=x.sum(0) if sx is None else sx+x.sum(0)
        sy=y.sum(0) if sy is None else sy+y.sum(0)
        n+=len(x)
    mx=sx/n;my=sy/n
    gram-=n*np.outer(mx,mx);cross-=n*np.outer(mx,my)
    sd=np.maximum(np.sqrt(np.maximum(np.diag(gram)/n,0)),1e-8)
    gram=(gram/sd[:,None])/sd[None,:];cross=cross/sd[:,None]
    eig,v=linalg.eigh(gram,check_finite=False);eig=np.maximum(eig,0)
    return [(a,mx,sd,my,v@((v.T@cross)/(eig[:,None]+a*n))) for a in alphas]
def predict(r,lags,model):
    x,ix=design(r,lags)
    _,mx,sd,my,w=model
    return (x-mx)/sd@w+my,ix
def evaluate(runs,lags,model,target):
    pred=[]
    for r in runs:
        p,ix=predict(r,lags,model);y=getattr(r,target)[ix].reshape(p.shape)
        pred.append((r,p,y))
    return pred
def score(pairs):
    return float(np.mean([corr(p,y) for _,p,y in pairs]))
def mae(pairs):
    return float(np.mean([np.mean(np.abs(p-y)) for _,p,y in pairs]))
def select(train,val,lags,target,cap,alphas,shuffle=False):
    models=ridge_fit(train,lags,target,alphas,cap,shuffle)
    # Dynamic temporal correlation is the primary selection metric.
    return max(models,key=lambda m:score(evaluate(val,lags,m,target)))
def bootstrap_subject(pairs,seed=9,B=2000):
    values={}
    for r,p,y in pairs: values.setdefault(r.subject,[]).append(corr(p,y))
    s=np.array([np.mean(v) for v in values.values()])
    if len(s)<2:return None
    rng=np.random.default_rng(seed);boot=rng.choice(s,(B,len(s)),replace=True).mean(1)
    return np.quantile(boot,[.025,.975]).tolist()
def null_test(pairs,n,seed=43):
    # Permute within whole held-out runs preserving each prediction's autocorrelation.
    rng=np.random.default_rng(seed);obs=score(pairs);null=[]
    for _ in range(n):
        new=[]
        for r,p,y in pairs:
            margin=int(np.ceil(2*r.rate))
            if len(p)<=2*margin: raise ValueError('Too short for >2s shift')
            shift=rng.integers(margin,len(p)-margin+1)
            new.append((r,np.roll(p,shift,axis=0),y))
        null.append(score(new))
    return {'observed':obs,'p_upper':float((1+np.sum(np.array(null)>=obs))/(n+1)),'null_mean':float(np.mean(null)),'null_q95':float(np.quantile(null,.95)),'permutations':n}
def retrieval(pairs,window=344):
    """Pool-demeaned nonoverlapping fixed candidate segments; tie-aware expected ranks."""
    pp=[]; yy=[]
    for _,p,y in pairs:
        for k in range(0,len(y)-window+1,window):
            pp.append(p[k:k+window].reshape(-1));yy.append(y[k:k+window].reshape(-1))
    n=len(pp)
    if n<2:return None
    p=np.array(pp,dtype='f8');y=np.array(yy,dtype='f8')
    center=y.mean(0);p-=center;y-=center
    p/=np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
    y/=np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-12)
    sim=p@y.T;rank=[];hit={1:[],5:[],10:[]}
    for i,row in enumerate(sim):
        v=row[i];above=int(np.sum(row>v+1e-10));ties=int(np.sum(np.abs(row-v)<=1e-10))
        possible=np.arange(above+1,above+ties+1)
        rank.append(float(np.mean(1/possible)))
        for k in hit:hit[k].append(float(np.mean(possible<=k)))
    return {'candidates':n,'mrr':float(np.mean(rank)),'top_k':{str(k):float(np.mean(v)) for k,v in hit.items()},'chance_top_k':{str(k):min(k,n)/n for k in hit}}

def input_nulls(test,lags,model,target,n,seed=43):
    """Test-only surrogate perturbations; fixed fitted decoder. Computationally costly."""
    rng=np.random.default_rng(seed);actual=evaluate(test,lags,model,target);obs=score(actual);res={}
    for kind in ('channel_permutation','phase_randomization','mismatched_run'):
        vals=[]
        for _ in range(n):
            pairs=[]
            for i,r in enumerate(test):
                if kind=='mismatched_run':
                    candidates=[t for t in test if t.subject==r.subject and t.stimulus!=r.stimulus]
                    if not candidates:raise ValueError('Run mismatch needs >=2 test chapters for subject')
                    p,ix=predict(r,lags,model)
                    y=getattr(candidates[rng.integers(len(candidates))],target)
                    m=min(len(p),len(y));pairs.append((r,p[:m],y[:m].reshape(p[:m].shape)))
                else:
                    if kind=='channel_permutation':
                        x=r.eeg[:,rng.permutation(r.eeg.shape[1])]
                    else:
                        z=np.fft.rfft(r.eeg,axis=0);phase=rng.uniform(-np.pi,np.pi,z.shape)
                        phase[0]=0
                        if len(r.eeg)%2==0:phase[-1]=0
                        x=np.fft.irfft(z*np.exp(1j*phase),n=len(r.eeg),axis=0)
                    p,ix=predict(replace(r,eeg=x),lags,model)
                    y=getattr(r,target)[ix].reshape(p.shape);pairs.append((r,p,y))
            vals.append(score(pairs))
        # Mismatched-chapter comparison uses truncated common length; report as descriptive, not exchangeable permutation.
        res[kind]={'observed':obs,'null_mean':float(np.mean(vals)),'null_q95':float(np.quantile(vals,.95)),'replicates':n}
        if kind!='mismatched_run':res[kind]['p_upper']=(1+int(np.sum(np.array(vals)>=obs)))/(n+1)
    return res

def rows(pairs,model):
    return [dict(subject=r.subject,stimulus=r.stimulus,model=model,temporal_pcc=corr(p,y),mae=float(np.mean(np.abs(p-y))),rmse=float(np.sqrt(np.mean((p-y)**2)))) for r,p,y in pairs]
def baselines(train,test,lags,target,cap):
    ys=[]
    for r in train:
        _,ix=design(r,lags,cap);ys.append(getattr(r,target)[ix])
    ys=np.concatenate(ys);res={}
    for name,val in [('mean',ys.mean(0)),('median',np.median(ys,axis=0))]:
        pairs=[]
        for r in test:
            _,ix=design(r,lags);y=getattr(r,target)[ix];p=np.broadcast_to(val,y.shape)
            pairs.append((r,p.reshape(len(y),-1),y.reshape(len(y),-1)))
        res[name]=pairs
    return res
def fit_fold(train,val,test,cap,perms,do_scaling,input_perms=0):
    lagstep=4
    hi=int(np.floor(.4*RATE));positive=list(range(0,hi+1,lagstep))
    grids={'post_stimulus':positive,'pre_stimulus':[-x for x in positive],'zero':[0]}
    alphas=[.001,.01,.1,1,10]
    candidates={}; validation={}
    for name,lags in grids.items():
        model=select(train,val,lags,'envelope',cap,alphas)
        candidates[name]=(lags,model);validation[name]=score(evaluate(val,lags,model,'envelope'))
    best=max(validation,key=validation.get);lags,mod=candidates[best]
    env=evaluate(test,lags,mod,'envelope')
    shuffled=select(train,val,lags,'envelope',cap,alphas,True)
    results={'envelope_'+k:evaluate(test,lg,m,'envelope') for k,(lg,m) in candidates.items()}
    results['envelope_shuffled_train']=evaluate(test,lags,shuffled,'envelope')
    results['envelope_selected']=env
    melmodel=select(train,val,lags,'mel',cap,alphas)
    results['mel_ridge']=evaluate(test,lags,melmodel,'mel')
    results.update({'mel_'+k:v for k,v in baselines(train,test,lags,'mel',cap).items()})
    scaling=[]
    if do_scaling:
        ids=sorted({r.stimulus for r in train})
        for k in sorted({min(2,len(ids)),max(1,len(ids)//2),len(ids)}):
            subset=[r for r in train if r.stimulus in ids[:k]]
            model=select(subset,val,lags,'envelope',cap,alphas)
            pr=evaluate(test,lags,model,'envelope')
            mm=select(subset,val,lags,'mel',cap,alphas);mp=evaluate(test,lags,mm,'mel')
            scaling.append({'training_stimuli':k,'training_runs':len(subset),'envelope_test_pcc':score(pr),'envelope_test_mae':mae(pr),'mel_test_pcc':score(mp),'mel_test_mae':mae(mp)})
    return {'selected_direction':best,'lags_samples':lags,'lag_ms':[1000*x/RATE for x in lags],'validation_pcc':validation,'alpha':mod[0],'envelope_null':null_test(env,perms),'mel_null':null_test(results['mel_ridge'],perms),'scaling':scaling,'mel_retrieval':{k:retrieval(v) for k,v in results.items() if k.startswith('mel_')},'mel_input_nulls':input_nulls(test,lags,melmodel,'mel',input_perms) if input_perms else None,'splits':{k:[f'{r.subject}/{r.stimulus}' for r in v] for k,v in [('train',train),('val',val),('test',test)]}},results

def main():
    p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('--out',default='results');p.add_argument('--mode',choices=['within','loso'],default='within');p.add_argument('--subject');p.add_argument('--cap',type=int,default=1200,help='Maximum training frames per run; 0 = all');p.add_argument('--permutations',type=int,default=999);p.add_argument('--scaling',action='store_true');p.add_argument('--input-permutations',type=int,default=0);p.add_argument('--save-predictions',action='store_true');p.add_argument('--allow-synthetic',action='store_true');a=p.parse_args()
    runs=load(a.cache);origin=runs[0].origin
    if origin=='SYNTHETIC' and not a.allow_synthetic: raise SystemExit('Fixture refused without --allow-synthetic')
    subjects=sorted({r.subject for r in runs})
    folds=[a.subject] if a.subject else subjects
    if a.subject and a.subject not in subjects:raise ValueError('Unknown subject')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    reports=[];allrows=[];allpairs={}
    for sub in folds:
        train,val,test=split([r for r in runs if r.subject==sub] if a.mode=='within' else runs,a.mode,sub)
        report,res=fit_fold(train,val,test,a.cap,a.permutations,a.scaling,a.input_permutations);report['fold']=sub
        for name,pairs in res.items():
            allrows.extend(rows(pairs,name));allpairs.setdefault(name,[]).extend(pairs)
            if a.save_predictions and name.startswith('mel_'):
                dest=out/'predictions'/sub/name;dest.mkdir(parents=True,exist_ok=True)
                for r,p,y in pairs:np.savez_compressed(dest/f'{r.subject}_stim-{r.stimulus}.npz',pred=p,truth=y,subject=r.subject,stimulus=r.stimulus,start_frame=int(np.ceil(.45*r.rate)),provenance=r.origin)
        reports.append(report);print(sub,report['selected_direction'],report['envelope_null'],flush=True)
    summary={k:{'pcc_run_mean':score(v),'mae_run_mean':mae(v),'subject_bootstrap_95ci':bootstrap_subject(v)} for k,v in allpairs.items()}
    # One predeclared primary outcome per fold; aggregate correlated LOSO folds descriptively.
    result=dict(provenance=origin,mode=a.mode,subjects=folds,frame_rate=RATE,training_frame_cap=a.cap,reports=reports,summary=summary)
    (out/'report.json').write_text(json.dumps(result,indent=2))
    with (out/'run_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    print('Saved',out/'report.json')
if __name__=='__main__':main()
