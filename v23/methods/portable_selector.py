from paired_fit import *
from paired_league import *
from exact_arrays import encode_arrays
from export import floats
# Inputs capture observed motion and action state in a player-relative frame.
INPUTS=[0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,37,38,39]
def fit_one(tr,jobs,va,evaljobs,omit=None):
    public=set(PUB)
    x=tr[:,4:][:,INPUTS];v=va[:,4:][:,INPUTS];y=tr[:,2:4]
    op=np.array([r['op'] for r in jobs]);maps=np.array([r['map'] for r in jobs]);sd=np.array([r['seed'] for r in jobs])
    use=tr[:,1]>=0
    if omit:use&=(op!=omit[1])&(maps!=omit[0])
    train=use&(sd%5!=0);tune=use&~train
    avg=x[train].mean(0);scale=1/np.maximum(.22,x[train].std(0));x=(x-avg)*scale;v=(v-avg)*scale
    gain=y[:,1]-y[:,0];target=gain.copy();pool=np.flatnonzero(train)
    # Estimate matchup priors on other seeds only, averaging per map to limit map-frequency bias.
    for k in set(op[train]):
        for fold in range(3):
            prior_rows=train&(op==k)&((sd//5)%3!=fold);take=train&(op==k)&((sd//5)%3==fold)
            priors=[(gain[prior_rows&(maps==m)].sum()+5*gain[prior_rows].mean())/((prior_rows&(maps==m)).sum()+5) for m in MAPS if np.any(prior_rows&(maps==m))]
            target[take]=.34*gain[take]+.66*np.mean(priors)
    rng=np.random.default_rng(660259)
    p=[rng.normal(0,.10,(len(INPUTS),12)).astype('f'),np.zeros(12,'f'),rng.normal(0,.025,(12,1)).astype('f'),np.zeros(1,'f')]
    opt=Adam(p);best=1e9
    sampling=np.array([2.0 if k in ('21','22') else 1.3 if k in ('18','20') else 1 for k in op],dtype='f')
    for ep in range(46):
        order=rng.permutation(pool)
        for j in range(0,len(order),128):
            q=order[j:j+128];batch=x[q].copy()
            # Independent feature masking reduces reliance on any single opening cue.
            batch*=((rng.random(batch.shape)>.13)/.87).astype('f')
            h=np.tanh(batch@p[0]+p[1]);z=(h@p[2]+p[3]).ravel()
            g=((z-target[q])*sampling[q]/len(q))[:,None];dh=(g@p[2].T)*(1-h*h)
            opt.update(p,[batch.T@dh+.001*p[0],dh.sum(0),h.T@g+.001*p[2],g.sum(0)],.0028*.974**ep)
        z=(np.tanh(x[tune]@p[0]+p[1])@p[2]+p[3]).ravel();loss=float(np.mean((z-gain[tune])**2))
        if loss<best:best=loss;checkpoint=[a.copy() for a in p]
    p=checkpoint
    pred=(np.tanh(x[tune]@p[0]+p[1])@p[2]+p[3]).ravel();grid=np.arange(-.10,.101,.015);rank=[]
    for t in grid:
        choice=(pred>t).astype(int);out=y[tune][np.arange(tune.sum()),choice]
        rr=rates(out,op[tune]);late=[rr[k] for k in ('18','20','21','22')]
        rank.append(.34*min(late)+.25*np.mean(late)+.20*np.mean(list(rr.values()))+.21*np.mean([rr[k] for k in public if k in rr]))
    threshold=float(grid[1+np.argmax(np.convolve(rank,[.25,.5,.25],'valid'))])
    vv=(np.tanh(v@p[0]+p[1])@p[2]+p[3]).ravel();choices=(vv>threshold)&(va[:,1]>=0)
    score=np.where(choices,va[:,3],va[:,2])
    return avg,scale,p,threshold,score
def emit(base,q,threshold,name):
    src=base.read_text('utf8');at=src.index('struct MatchPolicy {');start=src.index('\n',at);end=src.index('    const dart::GameInfo* info',start)
    decl='\n'
    for key in q:
        arr=q[key].ravel();decl+=f'    static constexpr std::array<float,{len(arr)}> {key}='+floats(arr)+';\n'
    decl=encode_arrays(decl).replace('static const std::array','inline static const std::array').replace('=decodeScales(','=tracking::decodeScales(')
    src=src[:start]+decl+src[end:];a=src.index('            auto x=window.x;',at);b=src.index('selected=true;',a)
    code=f'''            constexpr int inputs[]={{{','.join(map(str,INPUTS))}}};
            std::array<float,{len(INPUTS)}> features;
            for(size_t j=0;j<features.size();j++)features[j]=(window.x[inputs[j]]-mu[j])*sc[j];
            std::array<float,12> hidden;std::array<float,1> value;
            tracking::TrackNet::layer(features,p0,p1,hidden,false);for(float& h:hidden)h=std::tanh(h);
            tracking::TrackNet::layer(hidden,p2,p3,value,false);
            switchToAlternate=value[0]>{threshold:.8f}f;'''
    src=src[:a]+code+src[b:];src=src.replace('window.observe(o,*info,20)','window.observe(o,*info,18)')
    assert len(src.encode('utf-16-le'))//2<=262144
    out=LAB/(name+'.cpp');out.write_text(src,'utf8');return out
def run():
    tr,j=dataset('train');va,vj=dataset('valid');data={}
    mu,sc,p,threshold,score=fit_one(tr,j,va,vj)
    q=dict(mu=mu,sc=sc,**{f'p{i}':z for i,z in enumerate(p)})
    np.savez(LAB/'portable-net.npz',**q)
    by=np.array([r['op'] for r in vj]);maps=np.array([r['map'] for r in vj])
    pooled={'map':[],'public':[]}
    for m,op in zip(MAPS,PUB):
        *_,s=fit_one(tr,j,va,vj,(m,op))
        for key,mask in [('map',maps==m),('public',by==op)]:
            pooled[key].extend(np.stack([va[mask,2],s[mask]],axis=1).tolist())
    src=emit(LAB/'aligned-shot-1.cpp',q,threshold,'portable-aligned')
    save('portable-fit.json',dict(inputs=INPUTS,weight=sha(LAB/'portable-net.npz'),candidate=src.name,sha256=sha(src),fit_rows=len(tr),valid=len(va),validation=float(score.mean()),threshold=threshold,transfer={k:np.mean(vals,axis=0).tolist() for k,vals in pooled.items()}))
    qualifier=matches(src,HARD+[PUB[0],PUB[2]],seeds(1740000000,8),'portable-check',6)
    # Confirm on a new panel irrespective of other qualification results when history is individually above half.
    if min(qualifier[k] for k in HARD)>.5:
        sd=seeds(3490000000,12);save('portable-freeze.json',dict(source=sha(src),seeds=sd,opponents=HISTORY+ARCHIVE+PUB+['style-2']))
        matches(src,HISTORY+ARCHIVE+PUB+['style-2'],sd,'portable-test',7)
        from eligibility import run as check
        check(src.name)
if __name__=='__main__':run()
