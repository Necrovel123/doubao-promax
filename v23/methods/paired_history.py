from support import *
from arbitration_data import POOL
BANK=LAB/'paired'
GATE=18

def collect():
    BANK.mkdir(exist_ok=True)
    mods=read_json(BASE/'test-modules.json')
    base=LAB/'residual-8.cpp'
    alternate=LAB/'route-prior-1.cpp'
    pair=[fb.build(p) for p in (base,alternate)]
    rng=random.Random(782113577)
    records={}
    for split,n,low in [('train',5400,1610000000),('valid',1440,1630000000)]:
        shards=[[] for _ in range(12)]
        roster=[]
        for i,seed in enumerate(rng.sample(range(low,low+10000000),n)):
            op=rng.choice(POOL+(['5','8','15','19'] if split=='valid' else ['4','6','13','17']))
            m=MAPS[i%6]
            s=(i//6)%2
            shards[i%12].append(f'{i} {s} {seed} {m} {Path(mods[op]).name} {GATE}')
            roster.append(dict(id=i,seed=seed,map=m,seat=s,op=op,gate=GATE))
        def run(k):
            jobs=BANK/f'{split}-{k}.txt'
            out=jobs.with_suffix('.bin')
            jobs.write_text('\n'.join(shards[k]),'utf8')
            subprocess.run([LAB/'arbitration_rollout.exe',jobs,out,KIT/'maps',Path(mods['21']).parent,*pair],check=True,cwd=LAB)
            assert out.stat().st_size==52*4*len(shards[k])
        with ThreadPoolExecutor(6) as pool:list(pool.map(run,range(12)))
        save('paired/'+split+'-fixtures.json',roster)
        records[split]=n
        print(split,n,flush=True)
    save('paired-history.json',dict(samples=records,primary=sha(base),alternate=sha(alternate),gate=GATE))
if __name__=='__main__':collect()
