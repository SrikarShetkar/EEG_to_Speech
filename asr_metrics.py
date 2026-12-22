"""WER/CER for explicit paired reference and ASR hypothesis CSVs.
No ASR model execution; unavailable hypotheses must not be treated as empty predictions.
"""
import argparse,csv,json,re,unicodedata
from pathlib import Path

def normalize(s):
    s=unicodedata.normalize('NFKC',s).casefold()
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)?",s,flags=re.UNICODE))
def edit_distance(a,b):
    old=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(new[-1]+1,old[j]+1,old[j-1]+(x!=y)))
        old=new
    return old[-1]
def evaluate(rows):
    seen=set();detail=[]
    for r in rows:
        key=(r['subject'],r['stimulus'],r['segment'],r['model'])
        if key in seen:raise ValueError(f'Duplicate ASR row: {key}')
        seen.add(key)
        if r.get('status')!='completed':raise ValueError(f'Missing ASR output: {key}')
        ref=normalize(r['reference']);hyp=normalize(r['hypothesis'])
        rw=ref.split();hw=hyp.split();rc=ref.replace(' ','');hc=hyp.replace(' ','')
        if not rw:raise ValueError(f'Empty reference: {key}')
        detail.append(dict(subject=key[0],stimulus=key[1],segment=key[2],model=key[3],word_errors=edit_distance(rw,hw),word_count=len(rw),char_errors=edit_distance(rc,hc),char_count=len(rc),reference_normalized=ref))
    models=sorted({r['model'] for r in detail})
    if not models:raise ValueError('No transcript rows')
    keys=[{(r['subject'],r['stimulus'],r['segment'],r['reference_normalized']) for r in detail if r['model']==m} for m in models]
    if any(k!=keys[0] for k in keys):raise ValueError('ASR models must share identical reference segment coverage')
    def score(rr):
        return {'segments':len(rr),'wer':sum(r['word_errors'] for r in rr)/sum(r['word_count'] for r in rr),'cer':sum(r['char_errors'] for r in rr)/sum(r['char_count'] for r in rr)}
    summary={m:score([r for r in detail if r['model']==m]) for m in models}
    return {'corpus':summary,'per_subject':{m:{s:score([r for r in detail if r['model']==m and r['subject']==s]) for s in sorted({r['subject'] for r in detail})} for m in models},'segments':detail}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--out',required=True);a=p.parse_args()
    with open(a.csv) as f:report=evaluate(list(csv.DictReader(f)))
    Path(a.out).write_text(json.dumps(report,indent=2))
