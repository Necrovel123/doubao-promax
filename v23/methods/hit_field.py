from league import *
from learn_future import load,model
from learn import Adam
from phase import encode_matrix
from export import floats

ANGLES=np.array([np.cos(np.arange(64)*np.pi/32),np.sin(np.arange(64)*np.pi/32)],dtype='f').T
HORIZONS=np.array([0,2,4,6,8,10,12,15,19])
def targets(x,y):
    path=y[:,:27].reshape(-1,9,3).copy()
    path[:,:,0]+=6.2*x[:,0:1]
    origin=x[:,5:7]*.25
    # Minimize swept separation for the simulated outward flight and a moving target.
    response=np.zeros((len(x),64),'f');distance=0
    for tick in range(3,20):
        i=np.searchsorted(HORIZONS,tick)-1
        def pos(t):
            u=(t-HORIZONS[i])/(HORIZONS[i+1]-HORIZONS[i])
            return path[:,i,:2]*(1-u)+path[:,i+1,:2]*u
        step=min(7.2-distance,max(.2,.9-(tick-3)*.05))
        if step<=0:break
        start=origin[:,None,:]+distance*ANGLES-pos(tick-1)[:,None,:]
        diff=step*ANGLES-(pos(tick)-pos(tick-1))[:,None,:]
        u=np.clip(-np.sum(start*diff,2)/np.maximum(1e-8,np.sum(diff*diff,2)),0,1)
        clearance=np.sqrt(np.sum((start+diff*u[:,:,None])**2,2))
        response=np.maximum(response,np.clip((.90-clearance)/.32,0,1)*path[:,i+1,2:3])
        distance+=step
    return response

def examples(split,model):
    x,y=load(split)
    # Censor incomplete flights. All nine time stamps are present in retained samples.
    keep=(x[:,0]<1.40)&(y[:,26]>0)
    x=x[keep];y=y[keep]
    truth=np.concatenate([targets(x[a:a+512],y[a:a+512]) for a in range(0,len(x),512)])
    wx=(x-model['mean'])*model['scale']
    def quant(i):
        mat=model['p'+str(i)];scale=np.maximum(1e-8,abs(mat).max(0))/31
        return np.rint(mat/scale)*scale
    h=np.maximum(0,wx@quant(0)+model['p1']);j=np.maximum(0,h@quant(2)+model['p3'])
    return j,truth
def fit():
    forecast=np.load(W/'forecast.npz')
    x,y=examples('train',forecast);v,t=examples('valid',forecast)
    rng=np.random.default_rng(596103)
    weights=[(rng.normal(size=(96,64))*.075).astype('f'),np.zeros(64,'f'),
             (rng.normal(size=(64,64))*.015).astype('f'),np.full(64,-3.,'f')]
    opt=Adam(weights);hist=[];best=np.inf
    def run(a,b,lr=0):
        h=np.maximum(0,a@weights[0]+weights[1]);z=h@weights[2]+weights[3]
        p=1/(1+np.exp(-np.clip(z,-40,40)))
        loss=np.mean(np.logaddexp(0,z)-z*b)
        if lr:
            g=(p-b)/(len(a)*8);dh=(g@weights[2].T)*(h>0)
            opt.update(weights,[a.T@dh,dh.sum(0),h.T@g,g.sum(0)],lr)
        return float(loss),float(b[np.arange(len(b)),z.argmax(1)].mean())
    for ep in range(32):
        ix=rng.permutation(len(x))
        for i in range(0,len(x),768):
            j=ix[i:i+768];run(x[j],y[j],.0015*.966**ep)
        loss,hit=run(v,t);hist.append((loss,hit))
        if loss<best:
            best=loss;np.savez(W/'hit-field.npz',**{f'p{i}':w for i,w in enumerate(weights)})
    save('hit-fit.json',dict(forecast=sha(W/'forecast.npz'),hash=sha(W/'hit-field.npz'),training=len(x),validation=len(v),history=hist,straight=float(t[:,0].mean())))
    print('aim supervision',len(x),len(v),hist[-1],flush=True)
def candidate(ii,gain,fire,cutoff,blend):
    src=(W/'track-2.cpp').read_text('utf8');q=np.load(W/'hit-field.npz')
    method=encode_matrix(q['p0'],'aim0')+encode_matrix(q['p2'],'aim2')
    for i in (1,3):method+='    static constexpr std::array<float,64> hb'+str(i)+'='+floats(q[f'p{i}'])+';\n'
    old=model();new=old.replace('    static auto predict(const Frame& f){',method+'    static auto predict(const Frame& f,std::array<float,64>& hit){').replace('        return result;', '''        std::array<float,64> hidden;
        TrackNet::layer(j,aim0(),hb1,hidden,true);TrackNet::layer(hidden,aim2(),hb3,hit,false);
        return result;''')
    assert src.count(old)==1
    src=src.replace(old,new).replace('auto pred=FlightModel::predict(f);','std::array<float,64> hit;auto pred=FlightModel::predict(f,hit);')
    tag='            float bestShot='
    assert src.count(tag)==1
    src=src.replace(tag,f'''            for(int a=0;a<64;a++){{
                int offset=304+(a/2)*3+2;
                float chance=1.f/(1.f+std::exp(-std::clamp(hit[a],-20.f,20.f)));
                if(f.x[offset]>.5f)chance*=.32f;
                quality[a]={blend:.4f}f*quality[a]+{gain:.4f}f*chance;
            }}
'''+tag)
    src=src.replace('3.00000f*(bestShot-0.75000f)',f'{fire:.4f}f*(bestShot-{cutoff:.4f}f)')
    return source('hit-'+str(ii),src)
if __name__=='__main__':
    if not (W/'hit-fit.json').exists():fit()
    for i,params in enumerate([(.60,3,.70,.4),(1.,4,.64,0.),(.85,6,.73,.30),(.65,5,.85,.7),(.9,9,.55,.15)]):
        tour(candidate(i,*params),HARD,DEV,'field')
