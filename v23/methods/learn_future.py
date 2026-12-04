from league import *
from learn import Adam,forward,back,soft
from phase import encode_matrix
from export import floats
K=4
H=9
N=K*H*2+K+6
def load(split):
    a=np.concatenate([np.fromfile(f,'<f4').reshape(-1,443) for f in sorted(W.glob(split+'-*.bin'))])
    return a[:,2:408].copy(),a[:,408:].copy()
def train():
    tr,y=load('train');va,vy=load('valid')
    mu=tr.mean(0);scale=1/np.maximum(.21,tr.std(0));tr-=mu;tr*=scale;va-=mu;va*=scale
    rng=np.random.default_rng(125197)
    def mat(a,b,m=1.):return (rng.normal(size=(a,b))*np.sqrt(2/a)*m).astype('f')
    p=[mat(406,128),np.zeros(128,'f'),mat(128,96),np.zeros(96,'f'),mat(96,N,.05),np.zeros(N,'f')]
    p[-1][K*H*2+K]=-2.5
    opt=Adam(p);sc=np.array([.40,.47,.55,.63,.73,.84,.95,1.12,1.37],'f')
    def step(x,y,rate):
        h,j,z=forward(p,x);n=len(x);g=np.zeros_like(z)
        yloc=y[:,:27].reshape(n,1,H,3);on=yloc[:,:,:,2]
        pred=z[:,:72].reshape(n,K,H,2)
        d=(pred-yloc[:,:,:,:2])/sc[None,None,:,None]
        unit=np.sqrt(.10+d*d)
        scores=(unit.sum(3)*on).sum(2)/np.maximum(1,on.sum(2))
        mix=soft(z[:,72:76]);resp=soft(np.log(mix+1e-9)-scores*2.2)
        nll=-np.log((mix*np.exp(-np.minimum(scores*2.2,70))).sum(1)+1e-16).mean()/2.2
        g[:,:72]=((d/unit/sc[None,None,:,None])*on[:,:,:,None]/np.maximum(on.sum(2)[:,:,None,None],1)*resp[:,:,None,None]).reshape(n,72)
        g[:,72:76]=(mix-resp)/2.2
        shot=y[:,27];valid=y[:,28]
        pr=1/(1+np.exp(-np.clip(z[:,76],-25,25)))
        ce=-(shot*np.log(pr+1e-8)+(1-shot)*np.log(1-pr+1e-8))*valid
        g[:,76]=.7*(pr-shot)*valid
        target=y[:,29:34].copy();target[:,0]/=5.
        delta=z[:,77:82]-target
        mult=np.array([.4,.6,.6,1.7,1.7],'f')
        g[:,77:82]=(delta/np.sqrt(.09+delta*delta))*mult*shot[:,None]*3.
        if rate:opt.update(p,back(p,x,h,j,g/n),rate)
        point=(mix[:,:,None,None]*pred).sum(1)
        err=np.linalg.norm(point-yloc[:,0,:,:2],axis=2)
        mask=on[:,0,:]
        ade=(err*mask).sum()/max(mask.sum(),1)
        return [float(nll),float(ce.mean()),float(ade)]
    best=100;hist=[]
    for ep in range(40):
        ids=rng.choice(len(tr),min(85000,len(tr)),replace=False)
        for i in range(0,len(ids),512):
            q=ids[i:i+512];step(tr[q],y[q],.0012*.962**ep)
        parts=np.array_split(np.arange(len(va)),16)
        metrics=np.average([step(va[q],vy[q],0.) for q in parts],axis=0,weights=list(map(len,parts))).tolist()
        hist.append(metrics);obj=metrics[0]+.7*metrics[1]
        if obj<best:
            best=obj;np.savez(W/'forecast.npz',mean=mu,scale=scale,**{f'p{i}':a for i,a in enumerate(p)})
        if ep%10==0:print(ep,metrics,flush=True)
    save('fit.json',dict(training=len(tr),validation=len(va),history=hist,seed=125197,sha=sha(W/'forecast.npz')))
def model():
    q=np.load(W/'forecast.npz')
    s='struct FlightModel {\n'
    for i in (0,2,4):s+=encode_matrix(q[f'p{i}'],f'm{i}')
    s+='    static auto predict(const Frame& f){\n'
    for key,row in [('mu',q['mean']),('scale',q['scale']),('b0',q['p1']),('b1',q['p3']),('b2',q['p5'])]:
        s+=f'        static constexpr std::array<float,{len(row)}> {key}='+floats(row)+';\n'
    s+='''        auto x=f.x;for(size_t i=0;i<x.size();++i)x[i]=(x[i]-mu[i])*scale[i];
        std::array<float,128> h;std::array<float,96> j;std::array<float,82> result;
        TrackNet::layer(x,m0(),b0,h,true);TrackNet::layer(h,m2(),b1,j,true);TrackNet::layer(j,m4(),b2,result,false);
        return result;
    }
};
'''
    return s
if __name__=='__main__':train()

