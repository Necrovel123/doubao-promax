from matches import LAB,F,BASE,fb,KIT,MAPS,read_json,sha,np,ThreadPoolExecutor,matches
from support import compile_exe,save,subprocess
from policy_variation import PANEL,PRACTICE
from export import floats
BANK=LAB/'residual-search'
def code(p=None):
    body=(LAB/'coach-fresh-01.cpp').read_text('utf8')
    a=body.index('    static constexpr std::array<float,20> style');b=body.index('    const GameInfo* gi=',a)
    helper=(LAB/'duel_residual.hpp').read_text('utf8')
    if p is not None:helper=helper.replace('std::array<float,16> tuning{};', 'static constexpr std::array<float,16> tuning='+floats(p)+';')
    tag='        forecastScores(o,f,z);'
    return (body[:a]+helper+'\n'+body[b:]).replace(tag,tag+'\n        adjustTimings(o,f,z);')
def source(index,p):
    path=LAB/f'residual-{index}.cpp';path.write_text(code(p),'utf8');return path
def run():
    BANK.mkdir(exist_ok=True)
    header=LAB/'residual-training.hpp';header.write_text(code(),'utf8')
    body=(F/'tuning-rollout.cpp').read_text('utf8').replace('tuning-trainer.hpp','residual-training.hpp').replace('learner.gain=weights;','learner.tuning=weights;')
    (LAB/'residual-rollout.cpp').write_text(body,'utf8');compile_exe('residual-rollout')
    pool=read_json(BASE/'test-modules.json');cache=next(iter(pool.values()))
    from pathlib import Path
    cache=Path(cache).parent;pool['coach']=str(fb.build(LAB/'coach-fresh-01.cpp'))
    rng=np.random.default_rng(50781232)
    loc=np.zeros(16);sigma=np.array([1.8,2.,2.,1.5,2.,1.7,1.9,1.8,1.,1.4,1.5,1.8,1.4,1.8,1.8,1.5])
    momentum=np.zeros(16);hist=[]
    for epoch in range(18):
        perturb=rng.normal(size=(6,16));perturb/=np.sqrt(np.mean(perturb**2,axis=1,keepdims=True))
        spread=sigma*(.96**epoch)
        candidates=np.concatenate([loc[None,:],loc+perturb*spread,loc-perturb*spread])
        # All directions see the same maps, starting sides and opponent draws.
        fixtures=[]
        for op in ['18','20','21','22','21','22',rng.choice(['1','3','6','7']),rng.choice(['9','12','16','coach'])]:
            levels=rng.choice(MAPS,3,replace=False)
            for m in levels:
                sd=int(rng.integers(1010000000,1035000000))
                for seat in (0,1):fixtures.append((op,m,sd,seat))
        cases=[(j,k) for j in range(len(candidates)) for k in range(len(fixtures))]
        rng.shuffle(cases);jobs=[[] for _ in range(8)]
        for i,(j,k) in enumerate(cases):
            op,m,sd,seat=fixtures[k];args=' '.join(f'{v:.5f}' for v in candidates[j])
            jobs[i%8].append(f'{k} {j} {seat} {m} {sd} {Path(pool[op]).name} {args}')
        def play(k):
            f=BANK/f'epoch{epoch}-{k}.txt';out=f.with_suffix('.out');f.write_text('\n'.join(jobs[k]),'utf8')
            subprocess.run([LAB/'residual-rollout.exe',KIT/'maps',cache,f,out],check=True,cwd=LAB)
            return np.loadtxt(out,ndmin=2)
        with ThreadPoolExecutor(6) as workers: rows=np.concatenate(list(workers.map(play,range(8))))
        assert len(rows)==len(cases)
        scores=np.full((len(candidates),len(fixtures)),np.nan);scores[rows[:,1].astype(int),rows[:,0].astype(int)]=rows[:,2];assert np.isfinite(scores).all()
        by_op={k:scores[:,[i for i,p in enumerate(fixtures) if p[0]==k]].mean(1) for k in set(r[0] for r in fixtures)}
        late=np.stack([by_op[k] for k in ('18','20','21','22')])
        values=scores.mean(1)*.60+late.min(0)*.25+by_op['21']*.15
        diff=values[1:7]-values[7:];g=diff@perturb/(6*max(.10,np.std(values)))
        momentum=.42*momentum+.58*g
        loc=np.clip(loc+.43*spread*momentum,-4.,4.)
        hist.append(dict(epoch=epoch,center=loc.tolist(),rate=float(scores[0].mean()),scores=values.tolist(),paired=len(fixtures)))
        save('residual-fit.json',dict(training_games=sum(len(x['scores'])*x['paired'] for x in hist),history=hist,random_seed=50781232))
        if epoch in (3,8,13,17):
            src=source(epoch,loc);matches(src,PANEL,PRACTICE,'residual-dev',5)
        print('epoch',epoch,round(float(scores[0].mean()),4),flush=True)
if __name__=='__main__':run()

