from support import *
from learn import Adam,forward,back,soft
from models import emit
from matches import PANEL,DEV,matches
import re
def datasets():
    data=read_json(LAB/'coach-games.json')['games']
    assert len(data)==1200
    train=[];valid=[];tr=set();va=set()
    for r in data:
        target=valid if r['valid'] else train
        (va if r['valid'] else tr).add(r['seed'])
        target.append(np.fromfile(LAB/'coach-games'/f"{r['id']:04d}.bin",'<f4').reshape(-1,414))
    assert not tr&va
    return np.concatenate(train),np.concatenate(valid)
def train(warm,epochs):
    rng=np.random.default_rng(971621+warm)
    tr,va=datasets()
    if warm:
        old=np.load(lg.PREVIOUS/'school-closed.npz')
        mu,sd=old['mean'],old['scale'];p=[old[f'p{i}'].copy() for i in range(6)]
    else:
        mu=tr[:,8:].mean(0);sd=1/np.maximum(tr[:,8:].std(0),.21)
        def init(a,b):return rng.normal(size=(a,b)).astype('f')*np.sqrt(np.float32(2/a))
        p=[init(406,352),np.zeros(352,'f'),init(352,192),np.zeros(192,'f'),init(192,265)*.07,np.zeros(265,'f')]
    def unpack(a):
        return ((a[:,8:]-mu)*sd,a[:,1].astype(int),a[:,2].astype(int),a[:,3].astype(int),a[:,4].astype(int),a[:,5],a[:,6].astype(bool))
    x,mask,kind,mv,aim,speed,steer=unpack(tr)
    vx,vm,vk,vv,vaim,vsp,vst=unpack(va)
    opt=Adam(p)
    def step(x,mask,k,m,aim,speed,steer,rate):
        h,j,z=forward(p,x);g=np.zeros_like(z);loss=0.;n=len(x)
        lateral=np.where(m==32,0,np.sin(m*np.pi/16)).astype('f')
        for start,count,y,on,wt in [(0,5,k,mask!=1,1.25),(5,33,m,(k!=1)&steer,1.),(38,33,m,k==1,.85),(71,64,aim,k==1,2.5),(135,32,aim,k==2,1.6),(167,32,aim,k==3,1.6)]:
            ids=np.flatnonzero(on)
            if not len(ids):continue
            score=z[ids,start:start+count]
            if start==0:score=np.where(mask[ids,None]&(1<<np.arange(5)),score,-90)
            if start==71:score=score+lateral[ids,None]*z[ids,201:265]
            a=soft(score);idx=np.arange(len(ids));yy=y[ids]
            loss-=float(wt*np.log(a[idx,yy]+1e-9).sum()/n)
            cyc=32 if count==33 else count;blend=.20*(yy<cyc) if count>5 else 0
            a[idx,yy]-=1-blend
            for d in (1,-1):a[idx,(yy+d)%cyc]-=.5*blend
            g[ids,start:start+count]=a*(wt/n)
            if start==71:g[ids,201:265]=g[ids,71:135]*lateral[ids,None]
        if rate:
            for off,on in [(199,(k!=1)&steer),(200,k==1)]:
                ok=on&(m!=32);g[ok,off]=np.clip(z[ok,off]-speed[ok],-1,1)/n
            opt.update(p,back(p,x,h,j,g),rate)
        return loss
    def test():
        return sum(step(vx[q],vm[q],vk[q],vv[q],vaim[q],vsp[q],vst[q],0)*len(q) for q in np.array_split(np.arange(len(vx)),max(1,len(vx)//768)))/len(vx)
    history=[test()];best=history[0];label='warm' if warm else 'fresh';weights=LAB/f'coach-{label}.npz'
    for ep in range(epochs):
        ids=rng.choice(len(x),min(76000,len(x)),replace=False)
        for j in range(0,len(ids),640):
            q=ids[j:j+640];step(x[q],mask[q],kind[q],mv[q],aim[q],speed[q],steer[q],(.00060 if warm else .0013)*.965**ep)
        loss=test();history.append(loss)
        if loss<best:
            best=loss;np.savez(weights,mean=mu,scale=sd,**{f'p{i}':w for i,w in enumerate(p)})
        if ep%8==0:print(label,ep,loss,flush=True)
    save(f'coach-{label}-fit.json',dict(seed=971621+warm,train=len(tr),valid=len(va),train_games=1080,valid_games=120,history=history,weight_hash=sha(weights),initial=sha(lg.PREVIOUS/'school-closed.npz') if warm else 'independent random normal'))
def source(label,style,forecast):
    weights=LAB/f'coach-{label}.npz';q=np.load(weights);network=emit(weights)
    start=network.index('        for(float& v:z)');end=network.index('        return z;',start)
    network=network[:start]+network[end:];idx=network.index('static const TrajectoryNet&')
    h,j=q['p0'].shape[1],q['p2'].shape[1]
    network=network[:idx].replace('144',str(h)).replace('96',str(j)).replace('146','265')+network[idx:]
    network=network.replace('TrajectoryNet','SchoolPolicy').replace('trajectoryNet','schoolPolicy')
    body=(F/'hit-0-fast.cpp').read_text('utf8');a=body.index('struct SchoolPolicy {');b=body.index('struct FlightModel {')
    body=body[:a]+network+body[b:]
    if not style:body=body.replace('        adapt(o,f,z,style);','')
    if not forecast:
        a=body.index('struct FlightModel {');b=body.index('    static constexpr std::array<float,20> style',a)
        body=body[:a]+'struct Controller {\n'+body[b:];body=body.replace('        forecastScores(o,f,z);','')
    def compact(m):
        n=np.float32(m.group()[:-1]);v=np.format_float_positional(n,unique=True,trim='-')
        if len(v)>14:v=np.format_float_scientific(n,unique=True,trim='-',exp_digits=1)
        return v+('f' if '.' in v or 'e' in v else '.0f')
    body=re.sub(r'-?\d+\.\d+e[+-]\d+f',compact,body)
    assert len(body.encode('utf-16-le'))//2<=262144
    path=LAB/f'coach-{label}-{style}{forecast}.cpp';path.write_text(body,'utf8');return path
if __name__=='__main__':
    which=sys.argv[1];train(which=='warm',26 if which=='warm' else 45)
    for style,fc in [(0,0),(1,1),(0,1)]:matches(source(which,style,fc),PANEL,DEV,'screen')

