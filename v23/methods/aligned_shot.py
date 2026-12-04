from paired_league import *
def create(base,name,trust,reaim):
    body=base.read_text('utf8')
    def sub(a,b):
        nonlocal body
        assert body.count(a)==1,a
        body=body.replace(a,b)
    sub('Shot aimShot(Vec origin) const {','Shot aimShot(Vec origin,Vec requested={}) const {')
    sub('            Vec average{};\n            for(int m=0;m<MODES;', '            if(requested.sq()>.5){add(requested);}else{\n            Vec average{};\n            for(int m=0;m<MODES;')
    sub('            for(int i=0;i<count;++i) {\n                Vec aim=dirs[i],end=origin', '            }\n            for(int i=0;i<count;++i) {\n                Vec aim=dirs[i],end=origin')
    sub('        bool budgetSpent=false;','        bool budgetSpent=false;\n        Shot cachedShot;Vec cachedAim{};')
    sub('            r.value=evaluate(r,shot)+learnedCost(r);','''            const Shot* assessed=&shot;
            if(action==A_THROW && shot.target>=0 && aim.dot(shot.dir)<.99985){
                if(aim.dot(cachedAim)<.99999){
                    cachedAim=aim;Vec release=here+vel(o.me())*(c->throw_move*.01*c->throw_pre);
                    cachedShot=aimShot(release,aim);
                    cachedShot.quality=TRUST*cachedShot.quality+(1.-TRUST)*shot.quality;
                }
                assessed=&cachedShot;
            }
            r.value=evaluate(r,*assessed)+learnedCost(r);'''.replace('TRUST',f'{trust:.3f}'))
    if reaim:
        sub('if(corrected.target>=0 && best.aim.sq()<.1) best.aim=corrected.dir;', '''if(corrected.target>=0 && best.aim.dot(corrected.dir)<.99985){
                Shot previous=aimShot(release,best.aim);
                const int oldBin=sector(best.aim,64),newBin=sector(corrected.dir,64);
                const double neural=std::clamp(double(preference[71+oldBin]-preference[71+newBin]),-7.,7.);
                if(corrected.quality-previous.quality>.06+.035*neural)best.aim=corrected.dir;
            }''')
    else:sub('if(best.action==A_THROW && !budgetSpent) {','if(best.action==A_THROW && best.aim.sq()<.1 && !budgetSpent) {')
    assert len(body.encode('utf-16-le'))//2<=262144
    path=LAB/(name+'.cpp');path.write_text(body,'utf8');return path
def run():
    rows={}
    for i,(trust,aim) in enumerate([(.75,0),(.70,1)]):
        src=create(LAB/'style-2.cpp','aligned-shot-'+str(i),trust,aim)
        rows[src.stem]=matches(src,DEVELOP,seeds(1720000000,6),'paired-design',5)
    chosen=max(rows,key=lambda n:objective(rows[n]))
    matches(LAB/(chosen+'.cpp'),HARD+[PUB[0],PUB[2]],seeds(1740000000,8),'paired-qualify',5)
if __name__=='__main__':run()
