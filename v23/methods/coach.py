from support import *
from public_games import ASSETS
def main():
    folder=LAB/'coach-games';folder.mkdir(exist_ok=True)
    rival=lg.PUBLIC['furnace'];weights=sha(ASSETS/rival/'bot.wasm')
    mods=read_json(BASE/'test-modules.json');dll=fb.build(BASELINE);snap=fb.build(PREV/'doubao_promax_v23_candidate.cpp')
    options=[mods[str(i)] for i in [1,4,7,9,10,12,15,16,17,18,20,21,22]]+[str(dll)]*5+[str(snap)]
    rng=random.Random(1207123);jobs=[];seen=set()
    for group in range(100):
        for m in MAPS:
            sd=rng.randrange(254000000,269000000)
            assert sd not in seen;seen.add(sd);op=rng.choice(options)
            for s in (0,1):jobs.append((group,m,sd,s,op))
    def run(item):
        i,(group,m,sd,s,op)=item;out=folder/f'{i:04d}.bin'
        # DAgger uses the student's reachable positions with this same coach labelling both execution modes.
        closed=group%3==2
        cmd=['node',lg.PREVIOUS/'closed_teacher.mjs' if closed else OLD/'fast-challenge.mjs',ASSETS/rival/'bot.mjs',ASSETS/rival/'bot.wasm',lg.PREVIOUS/('closed_teacher.exe' if closed else 'sample_challenge.exe'),op,KIT/'maps'/(m+'.txt'),str(sd),str(s),out]
        if closed:cmd.append(dll)
        p=subprocess.run(cmd,cwd=LAB,check=True,capture_output=True,timeout=180)
        _,win,steps,dig,c,b,ob=p.stdout.split()
        assert b==ob==b'0' and out.stat().st_size%1656==0 and out.stat().st_size>0
        return dict(id=i,group=group,map=m,seat=1-s,op=Path(op).name,seed=sd,won=int(win)==1-s,closed=closed,valid=group%10==0,rows=out.stat().st_size//1656)
    with ThreadPoolExecutor(9) as pool: data=list(pool.map(run,enumerate(jobs)))
    save('coach-games.json',dict(teacher=rival,teacher_sha=weights,games=data))
if __name__=='__main__':main()

