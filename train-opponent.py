"""Train a small, independently learned opponent model; split by complete mirror pair."""
from pathlib import Path
import os,sys,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
p=Path(__file__).resolve().parent
data=np.load(p/'opponent-training-data.npz')['rows']
rows=np.zeros((len(data),51),np.float32);rows[:,:10]=data[:,:10];rows[:,19:]=data[:,10:]
manifest=json.loads((p/'learning-replays.json').read_text('utf8'))
names={r['teacher_index']:r['teacher'] for r in manifest['rows']}
for pair in np.unique(rows[:,0]):
    assert len(np.unique(rows[rows[:,0]==pair,1]))==1
X=rows[:,19:]; label=rows[:,5].astype(int); vectors=rows[:,6:10]
aimmask=np.isin(label,[1,2,3]).astype(np.float32)
tr=np.where(rows[:,1]==0)[0]; va=np.where(rows[:,1]==1)[0]; te=np.where(rows[:,1]==2)[0]

def weights(indices):
    # Equal influence per teacher and trajectory, with U2 receiving twice a teacher's weight.
    w=np.zeros(len(indices),np.float32)
    for teacher in np.unique(rows[indices,2]):
        trajectories=np.unique(rows[indices[rows[indices,2]==teacher],3])
        for trajectory in trajectories:
            mask=rows[indices,3]==trajectory
            w[mask]=(2 if teacher==0 else 1)/len(trajectories)/sum(mask)
    return w/w.mean()
wt=weights(tr); wv=weights(va)
frequencies=np.bincount(label[tr],weights=wt,minlength=5)
cw=np.clip(np.sqrt(frequencies.sum()/5/np.maximum(1,frequencies)),.5,2.)
cw=cw/(cw@frequencies/frequencies.sum())

def forward(x,params):
    hidden=np.maximum(0,x@params[0]+params[1]); raw=hidden@params[2]+params[3]
    logits=raw[:,:5]; probs=np.exp(logits-logits.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
    return hidden,raw,probs

def objective(indices,params,weight):
    hidden,raw,prob=forward(X[indices],params)
    y=label[indices]; w=weight/weight.sum(); a=aimmask[indices]
    ce=-np.log(prob[np.arange(len(y)),y]+1e-8)*cw[y]
    difference=raw[:,5:]-vectors[indices]
    loss=(w*(ce+np.sum(difference[:,:2]**2,axis=1)+.5*a*np.sum(difference[:,2:]**2,axis=1))).sum()
    return float(loss)

history=[]; winner=None
for width in [12,16]:
    rng=np.random.default_rng(220301+width)
    params=[(rng.normal(size=(32,width))*.18).astype(np.float32),np.zeros(width,np.float32),
            (rng.normal(size=(width,9))*.08).astype(np.float32),np.zeros(9,np.float32)]
    params[3][:5]=np.log(frequencies/frequencies.sum()+1e-8)
    moments=[np.zeros_like(a) for a in params]; variances=[np.zeros_like(a) for a in params]
    best=(1e9,None,0); step=0; log=[]
    for epoch in range(1,401):
        order=rng.permutation(len(tr))
        for start in range(0,len(order),256):
            select=order[start:start+256]; idx=tr[select]; x=X[idx]; y=label[idx]
            h,out,prob=forward(x,params); weight=wt[select]/wt[select].sum()
            gradient=np.zeros_like(out);prob[np.arange(len(y)),y]-=1
            gradient[:,:5]=prob*(weight*cw[y])[:,None]
            gradient[:,5:7]=2*(out[:,5:7]-vectors[idx,:2])*weight[:,None]
            gradient[:,7:]=(out[:,7:]-vectors[idx,2:])*(weight*aimmask[idx])[:,None]
            hidden_gradient=(gradient@params[2].T)*(h>0)
            grads=[x.T@hidden_gradient,hidden_gradient.sum(axis=0),h.T@gradient,gradient.sum(axis=0)]
            step+=1
            for k in range(4):
                grads[k]+=.002*params[k] if k%2==0 else 0
                moments[k]=.9*moments[k]+.1*grads[k]
                variances[k]=.999*variances[k]+.001*grads[k]**2
                params[k]-=.002*(moments[k]/(1-.9**step))/(np.sqrt(variances[k]/(1-.999**step))+1e-8)
        validation=objective(va,params,wv)
        if validation<best[0]-1e-5:best=(validation,[x.copy() for x in params],epoch)
        if epoch%20==0:log.append({'epoch':epoch,'validation_loss':validation})
        if epoch-best[2]>=45:break
    record={'width':width,'best_epoch':best[2],'validation_loss':best[0],'history':log}
    history.append(record);print(record,flush=True)
    if winner is None or best[0]<winner[0]:winner=(best[0],width,best[1],best[2])
loss,width,params,epoch=winner
np.savez(p/'opponent-model.npz',w1=params[0],b1=params[1],w2=params[2],b2=params[3])

def metrics(indices,raw,actions):
    y=label[indices]; w=weights(indices); w/=w.sum()
    confusion=np.zeros((5,5))
    for target,pred,weight in zip(y,actions,w):confusion[target,pred]+=weight
    support=confusion.sum(axis=1); recall=np.diag(confusion)/np.maximum(support,1e-9)
    precision=np.diag(confusion)/np.maximum(confusion.sum(axis=0),1e-9)
    active=support>0; f1=2*precision*recall/np.maximum(precision+recall,1e-9)
    aim=raw[:,2:]; target=vectors[indices,2:]; mask=aimmask[indices]>0
    cosine=(aim*target).sum(axis=1)/np.maximum(1e-8,np.linalg.norm(aim,axis=1)*np.linalg.norm(target,axis=1))
    return {'samples':len(indices),'pairs':len(np.unique(rows[indices,0])),
      'accuracy':float((w*(y==actions)).sum()),'balanced_accuracy':float(recall[active].mean()),
      'macro_f1':float(f1[active].mean()),'class_recall':recall.tolist(),
      'move_mse':float((w*np.sum((raw[:,:2]-vectors[indices,:2])**2,axis=1)).sum()),
      'aim_cosine':float((cosine[mask]*w[mask]).sum()/max(1e-8,w[mask].sum())),
      'confusion':confusion.tolist()}

# Freeze the validation-selected checkpoint before accessing the predictive test metrics.
audit={'architecture':[32,width,9],'epochs':epoch,'selection':'minimum pair-grouped validation loss; two widths, one deterministic seed each',
       'data_sha256':hashlib.sha256((p/'opponent-training-data.npz').read_bytes()).hexdigest(),
       'model_sha256':hashlib.sha256((p/'opponent-model.npz').read_bytes()).hexdigest(),
       'train_samples':len(tr),'validation_samples':len(va),'test_samples':len(te),'search':history,'metrics':{}}
for split,indices in [('validation',va),('test',te)]:
    for group,idx in [('all',indices),('U2',indices[rows[indices,2]==0]),('others',indices[rows[indices,2]!=0])]:
        _,raw,prob=forward(X[idx],params)
        motion=rows[idx,20:22].copy(); motion/=np.maximum(1.,np.linalg.norm(motion,axis=1))[:,None]
        simple=np.concatenate([motion,np.tile([1.,0.],(len(idx),1))],axis=1)
        audit['metrics'][split+'-'+group]={
          'learned':metrics(idx,raw[:,5:],prob.argmax(axis=1)),
          'constant_velocity':metrics(idx,simple,np.zeros(len(idx),int))}
audit['test_teachers']={names[int(t)]:int(sum(rows[te,2]==t)) for t in sorted(names)}
(p/'reproduced-training-audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),'utf8')
print(json.dumps({k:{model:{a:b for a,b in result.items() if a not in ('class_recall','confusion')} for model,result in v.items()} for k,v in audit['metrics'].items()},ensure_ascii=False,indent=2))
