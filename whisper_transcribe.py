"""Optional local Whisper ASR adapter. Explicit verified reference text required.
Never replace failed transcription with empty text. No network service receives EEG.
Model weights may need downloading on the user's machine.
"""
import argparse,csv,json
from pathlib import Path
from asr_metrics import evaluate

def join_references(index,refs):
    lookup={}
    for r in refs:
        k=tuple(r[n] for n in ('subject','stimulus','segment'))
        if k in lookup or not r['reference'].strip():raise ValueError('Duplicate/empty reference')
        lookup[k]=r['reference']
    result=[];seen=set()
    for r in index:
        k=tuple(r[n] for n in ('subject','stimulus','segment'));key=(*k,r['model'])
        if key in seen or k not in lookup:raise ValueError(f'Duplicate waveform or missing reference: {key}')
        seen.add(key);result.append(dict(r,reference=lookup[k]))
    if not result:raise ValueError('Empty waveform index')
    by={m:{(r['subject'],r['stimulus'],r['segment']) for r in result if r['model']==m} for m in {r['model'] for r in result}}
    values=list(by.values())
    if any(v!=values[0] for v in values):raise ValueError('Unmatched ASR segment coverage across models')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('waveforms');p.add_argument('references');p.add_argument('--out',required=True);p.add_argument('--model',default='base.en');p.add_argument('--device',default='cpu');p.add_argument('--language',default='en');a=p.parse_args()
    with open(a.waveforms) as f:index=list(csv.DictReader(f))
    with open(a.references) as f:refs=list(csv.DictReader(f))
    inputs=join_references(index,refs)
    for r in inputs:
        if not Path(r['audio']).is_file():raise FileNotFoundError(r['audio'])
    import whisper
    model=whisper.load_model(a.model,device=a.device);rows=[]
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with (out/'transcripts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['subject','stimulus','segment','model','reference','hypothesis','status']);writer.writeheader()
        for r in inputs:
            res=model.transcribe(r['audio'],language=a.language,task='transcribe',temperature=0,fp16=a.device.startswith('cuda'))
            row={k:r[k] for k in ['subject','stimulus','segment','model','reference']}
            row.update(hypothesis=res['text'],status='completed');writer.writerow(row);f.flush();rows.append(row)
    (out/'asr_metrics.json').write_text(json.dumps({'asr_model':a.model,'language':a.language,'results':evaluate(rows)},indent=2))
if __name__=='__main__':main()
