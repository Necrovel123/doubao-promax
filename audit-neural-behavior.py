"""Evaluate the frozen predictor in game-normalized movement space, without fitting."""
from pathlib import Path
import hashlib, json, os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

p=Path(__file__).resolve().parent
data_path=p/'opponent-training-data.npz'
rows=np.load(data_path)['rows']
model_path=p/'opponent-model.npz'
model=np.load(model_path)
def quantize(w):
    scale=np.max(np.abs(w),axis=0)/127
    return np.clip(np.rint(w/scale),-127,127)*scale
raw=np.maximum(0,rows[:,10:]@quantize(model['w1'])+model['b1'])@quantize(model['w2'])+model['b2']
prob=np.exp(raw[:,:5]-raw[:,:5].max(axis=1,keepdims=True));prob/=prob.sum(axis=1,keepdims=True)
pred=prob.argmax(axis=1); target=rows[:,5].astype(int)
def normalized(v):
    length=np.linalg.norm(v,axis=1)
    return v/np.maximum(length,1e-9)[:,None]
def weights(idx):
    out=np.zeros(len(idx))
    for teacher in np.unique(rows[idx,2]):
        trajectories=np.unique(rows[idx[rows[idx,2]==teacher],3])
        for trajectory in trajectories:
            mask=rows[idx,3]==trajectory
            out[mask]=(2 if teacher==0 else 1)/len(trajectories)/mask.sum()
    return out/out.sum()
names=['NONE','THROW','MELEE','DASH','RECALL']
def metrics(idx):
    w=weights(idx); y=target[idx]; action=pred[idx]
    confusion=np.zeros((5,5))
    for a,b,c in zip(y,action,w):confusion[a,b]+=c
    support=confusion.sum(axis=1);recall=np.diag(confusion)/np.maximum(support,1e-12)
    source=rows[idx,6:8]; forecast=raw[idx,5:7]
    executed_error=((normalized(source)-normalized(forecast))**2).sum(axis=1)
    stop=np.linalg.norm(source,axis=1)<1e-9
    high=prob[idx].max(axis=1)>=.75
    bins=[]
    for lo,hi in [(0,.5),(.5,.75),(.75,.9),(.9,1.000001)]:
        selected=(prob[idx].max(axis=1)>=lo)&(prob[idx].max(axis=1)<hi)
        if not selected.any():continue
        mass=w[selected].sum()
        bins.append({'range':[lo,min(1,hi)],'samples':int(selected.sum()),'weight':float(mass),
                     'mean_softmax':float(np.sum(w[selected]*prob[idx][selected].max(axis=1))/mass),
                     'accuracy':float(np.sum(w[selected]*(y[selected]==action[selected]))/mass)})
    return {'samples':len(idx),'pairs':len(np.unique(rows[idx,0])),
            'continuous_move_mse':float(np.sum(w*((source-forecast)**2).sum(axis=1))),
            'normalized_move_squared_error':float(np.sum(w*executed_error)),
            'target_stop_fraction':float(np.sum(w*stop)),
            'predicted_exact_stop_fraction':float(np.sum(w*(np.linalg.norm(forecast,axis=1)<1e-9))),
            'action_accuracy':float(np.sum(w*(y==action))),
            'class_recall':dict(zip(names,map(float,recall))),
            'weighted_confusion':confusion.tolist(),'confidence_bins':bins,
            'high_confidence_weight':float(w[high].sum())}
report={'dataset_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'scope':'Frozen quantized model; no fitting or decoder calibration. Grouped teacher/trajectory weights. Normalization approximates the movement command semantics; it does not simulate acceleration, state restrictions, collisions, or integer rotation rounding.',
        'groups':{}}
for split,value in [('validation',1),('test',2)]:
    ix=np.flatnonzero(rows[:,1]==value)
    for label,idx in [('all',ix),('U2',ix[rows[ix,2]==0]),('others',ix[rows[ix,2]!=0])]:
        report['groups'][split+'-'+label]=metrics(idx)
(p/'neural-behavior-diagnostics.json').write_text(json.dumps(report,indent=2),'utf8')
print(json.dumps({k:{a:b for a,b in v.items() if a not in ('weighted_confusion','confidence_bins')} for k,v in report['groups'].items()},indent=2))
