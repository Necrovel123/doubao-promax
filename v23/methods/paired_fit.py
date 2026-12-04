from support import *
from learn import Adam
from export import floats
from exact_arrays import encode_arrays
from paired_history import BANK,GATE
from matches import PUB
from collections import Counter

def dataset(split):
    fixtures=read_json(BANK/(split+'-fixtures.json'))
    rows=np.concatenate([np.fromfile(BANK/f'{split}-{i}.bin','<f4').reshape(-1,52) for i in range(12)])
    rows=rows[np.argsort(rows[:,0])]
    public=read_json(BANK/(split+'-public.json'))
    pubrows=np.fromfile(BANK/(split+'-public.bin'),'<f4').reshape(-1,52)
    assert list(rows[:,0])==list(range(len(fixtures))) and list(pubrows[:,0])==list(range(len(public)))
    return np.vstack((rows,pubrows)),fixtures+public

def rates(outcomes,ops):
    return {k:float(outcomes[ops==k].mean()) for k in sorted(set(ops))}

def fit():
    tr,trainjobs=dataset('train');va,validjobs=dataset('valid')
    assert {r['seed'] for r in trainjobs}.isdisjoint(r['seed'] for r in validjobs)
    ops=np.array([r['op'] for r in trainjobs]);vo=np.array([r['op'] for r in validjobs])
    # Both seats of each public seed stay on the same side of this split.
    calibrate=np.array([r['seed']%5==0 for r in trainjobs])
    use=(tr[:,1]>=0)&~calibrate
    x=tr[:,4:];y=tr[:,2:4];v=va[:,4:];vy=va[:,2:4]
    mu=x[use].mean(0);scale=1/np.maximum(x[use].std(0),.12)
    x=(x-mu)*scale;v=(v-mu)*scale
    # Shrink noisy paired outcomes toward each training opponent's average.
    # IDs are training labels only. Neither the exporter nor inference receives them.
    target=y.copy();weight=np.ones(len(y),'f')
    for op in sorted(set(ops)):
        ids=np.flatnonzero(use&(ops==op));n=len(ids)
        target[ids]=.52*y[ids]+.48*(y[ids].sum(0)-y[ids])/max(1,n-1)
        weight[ids]=(2.4 if op in ('21','22') else 1.45 if op in ('18','20') else 1.0)
    rng=np.random.default_rng(863981)
    p=[rng.normal(0,.12,(48,24)).astype('f'),np.zeros(24,'f'),rng.normal(0,.035,(24,2)).astype('f'),np.zeros(2,'f')]
    opt=Adam(p);best=float('inf');saved=None
    calibration=calibrate&(tr[:,1]>=0)
    for epoch in range(65):
        ids=rng.permutation(np.flatnonzero(use))
        for j in range(0,len(ids),128):
            q=ids[j:j+128];h=np.tanh(x[q]@p[0]+p[1]);z=h@p[2]+p[3]
            g=(1/(1+np.exp(-z))-target[q])*weight[q,None]/len(q)
            d=(g@p[2].T)*(1-h*h)
            opt.update(p,[x[q].T@d+.0007*p[0],d.sum(0),h.T@g+.0007*p[2],g.sum(0)],.0032*.975**epoch)
        z=np.tanh(x[calibration]@p[0]+p[1])@p[2]+p[3]
        loss=float(np.mean(np.logaddexp(0,z)-z*y[calibration]))
        if loss<best:
            best=loss;saved=[a.copy() for a in p];best_epoch=epoch
    p=saved
    def margin(xx):
        z=np.tanh(xx@p[0]+p[1])@p[2]+p[3]
        return z[:,1]-z[:,0]
    train_margin=margin(x)
    rows=[]
    for threshold in np.arange(-.45,.451,.05):
        action=(train_margin>threshold)&(tr[:,1]>=0)
        gains=y[np.arange(len(y)),action.astype(int)]
        rr=rates(gains[calibrate],ops[calibrate])
        late=[rr[k] for k in ('18','20','21','22')]
        objective=.30*min(late)+.33*np.mean(late)+.20*np.mean([rr[k] for k in PUB])+.17*np.mean(list(rr.values()))
        rows.append((float(threshold),float(objective)))
    smooth=np.convolve([val for _,val in rows],[.25,.5,.25],'valid')
    ix=1+int(np.argmax(smooth));threshold=round(rows[ix][0],4)
    chosen=(margin(v)>threshold)&(va[:,1]>=0)
    gains=vy[np.arange(len(vy)),chosen.astype(int)]
    np.savez(LAB/'paired-net.npz',mu=mu,sc=scale,**{f'p{i}':a for i,a in enumerate(p)})
    src=export(threshold)
    fit=dict(train_games=len(tr),validation_games=len(va),fitted=int(use.sum()),calibration_games=int(calibrate.sum()),seed=863981,
        history=read_json(LAB/'paired-history.json'),public=read_json(LAB/'paired-public.json'),best_epoch=best_epoch,
        calibration_ce=best,threshold=threshold,calibration_sweep=rows,valid_base=float(vy[:,0].mean()),
        valid_alternate=float(vy[:,1].mean()),valid_selected=float(gains.mean()),selected_by_opponent=rates(gains,vo),
        base_by_opponent=rates(vy[:,0],vo),alternate_by_opponent=rates(vy[:,1],vo),switch_frequency=float(chosen.mean()),
        all_valid_games=int(len(vy)),weight=sha(LAB/'paired-net.npz'),source=src.name,sha256=sha(src))
    save('paired-fit.json',fit);print(best_epoch,threshold,fit['valid_base'],fit['valid_selected'],flush=True)

def export(threshold):
    source=(LAB/'style-2.cpp').read_text('utf8');offset=source.index('struct MatchPolicy {')
    start=source.index('\n',offset);end=source.index('    const dart::GameInfo* info',start)
    q=np.load(LAB/'paired-net.npz');decl=''
    for k in ('mu','sc','p0','p1','p2','p3'):
        arr=q[k].ravel()
        decl+=f'    static constexpr std::array<float,{len(arr)}> {k}='+floats(arr)+';\n'
    decl=encode_arrays(decl).replace('static const std::array','inline static const std::array').replace('=decodeScales(','=tracking::decodeScales(')
    body=source[:start]+'\n'+decl+source[end:]
    body=body[:offset]+body[offset:].replace('std::array<float,16> h','std::array<float,24> h').replace('window.observe(o,*info,20)',f'window.observe(o,*info,{GATE})').replace('>-0.140f',f'>{threshold:.4f}f')
    assert len(body.encode('utf-16-le'))//2<=262144
    dest=LAB/'paired-policy.cpp';dest.write_text(body,'utf8');return dest

if __name__=='__main__':
    import time
    while not all((LAB/f).is_file() for f in ('paired-history.json','paired-public.json')):time.sleep(8)
    fit()
