from league import *
def main():
    compile_cpp('future');d=read_json(BASE/'test-modules.json');cache=Path(d['21']).parent
    current=fb.build(INC).name;actors=[current]*5+[Path(d[str(i)]).name for i in [9,18,20,21,22]]
    rng=np.random.default_rng(839114);seen=set();stats=[]
    for split,n,lo in [('valid',312,1190000000),('train',2232,1120000000)]:
        jobs=[[] for _ in range(8)]
        for i in range(n):
            seed=int(rng.integers(lo,lo+33000000))
            while seed in seen:seed=int(rng.integers(lo,lo+33000000))
            seen.add(seed);enemy=int(rng.choice([3,5,7,9,10,11,12,15,17,18,20,21,22,18,20,21]))
            jobs[i%8].append(f'{i} {(i//6)%2} {seed} {MAPS[i%6]} {rng.choice(actors)} {Path(d[str(enemy)]).name}')
        def shard(k):
            job=W/f'{split}-{k}.txt';job.write_text('\n'.join(jobs[k]),'utf8');out=job.with_suffix('.bin')
            subprocess.run([W/'future.exe',job,out,KIT/'maps',cache],cwd=W,check=True)
            assert out.stat().st_size%(443*4)==0
            return out.stat().st_size//(443*4)
        with ThreadPoolExecutor(8) as pool:rows=sum(pool.map(shard,range(8)))
        stats.append(dict(split=split,games=n,rows=rows));print(stats[-1],flush=True)
    save('corpus.json',stats)
if __name__=='__main__':main()

