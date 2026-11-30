"""Select one of three action-prior corrections on validation data only."""
from pathlib import Path
import os, json, hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

p=Path(__file__).resolve().parent
rows=np.load(p/'opponent-training-data.npz')['rows']
m=dict(np.load(p/'opponent-model.npz'))
def quantize(w):
    s=np.max(np.abs(w),axis=0)/127
    return np.clip(np.rint(w/s),-127,127)*s
raw=np.maximum(0,rows[:,10:]@quantize(m['w1'])+m['b1'])@quantize(m['w2'])+m['b2']
y=rows[:,5].astype(int)
def weights(ix):
    w=np.zeros(len(ix))
    for teacher in np.unique(rows[ix,2]):
        games=np.unique(rows[ix[rows[ix,2]==teacher],3])
        for game in games:
            sel=rows[ix,3]==game
            w[sel]=(2 if teacher==0 else 1)/len(games)/sel.sum()
    return w/w.sum()
tr=np.flatnonzero(rows[:,1]==0);va=np.flatnonzero(rows[:,1]==1)
freq=np.bincount(y[tr],weights=weights(tr),minlength=5)
def evaluate(ix,offset):
    w=weights(ix);pred=(raw[ix,:5]+offset).argmax(axis=1)
    c=np.zeros((5,5))
    for a,b,v in zip(y[ix],pred,w):c[a,b]+=v
    support=c.sum(axis=1); precision=np.diag(c)/np.maximum(c.sum(axis=0),1e-12)
    recall=np.diag(c)/np.maximum(support,1e-12)
    f1=2*precision*recall/np.maximum(precision+recall,1e-12)
    return {'macro_f1':float(f1[support>0].mean()),'accuracy':float(np.trace(c)),
            'class_recall':recall.tolist(),'weighted_confusion':c.tolist()}
search=[]
for alpha in [0,.5,1.]:
    offset=alpha*np.log(freq[0]/np.maximum(freq,1e-8))
    search.append({'alpha':alpha,'validation':evaluate(va,offset)})
best=max(search,key=lambda x:x['validation']['macro_f1'])
offset=(best['alpha']*np.log(freq[0]/np.maximum(freq,1e-8))).astype(np.float32)
m['b2']=m['b2'].copy();m['b2'][:5]+=offset
np.savez(p/'opponent-action-calibrated.npz',**m)
report={'selection_split':'validation only; same existing grouped split, not a new independent predictive test',
        'candidates':[0,.5,1.],'training_prior':freq.tolist(),'chosen_alpha':best['alpha'],
        'search':search,'offset':offset.tolist(),
        'model_sha256':hashlib.sha256((p/'opponent-action-calibrated.npz').read_bytes()).hexdigest(),
        'gate':'Must meet both current public and historical v22 development points before any new game holdout. No change to the frozen v22 release gate.'}
(p/'action-calibration-review.json').write_text(json.dumps(report,indent=2),'utf8')
print(json.dumps({k:v for k,v in report.items() if k!='search'},indent=2))
print(json.dumps([{'alpha':r['alpha'],'f1':r['validation']['macro_f1'],'recall':r['validation']['class_recall']} for r in search],indent=2))
