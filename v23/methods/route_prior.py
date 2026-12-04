from matches import LAB,BASELINE,MAPS,matches,sha,read_json,np
from policy_variation import PRACTICE,PANEL
from weight_storage import pack_scales
OFFICIAL=next((LAB.parent/'20261129版本/meow-ai-arena/official').glob('boomerang/bots/gpt-6.2-astra/player.cpp'))
def build(i,gain,firing,actor=None):
    src=actor or LAB/'coach-fresh-01.cpp'
    network=src.read_text('utf8').split('struct FlightModel {',1)[0]+'}\n'
    network=pack_scales(network)
    body=OFFICIAL.read_text('utf8')
    start=body.index('struct Bot {')+len('struct Bot {')
    code="""
    tracking::Memory observed{};
    arena_policy::V basis{1,0};
    std::array<float,265> preference{};
    std::array<float,6> ceiling{};
    void readPolicy(const Obs& o){
        observed.push(o);
        tracking::Frame frame(o,*gi,observed,1);
        basis=frame.st.axis;preference=tracking::schoolPolicy().predict(frame);
        const int starts[]={0,5,38,71,135,167},width[]={5,33,33,64,32,32};
        for(int j=0;j<6;j++)ceiling[j]=*std::max_element(preference.begin()+starts[j],preference.begin()+starts[j]+width[j]);
    }
    int sector(Vec vec,int bins)const{
        arena_policy::V v{vec.x,vec.y};
        return (int(std::lround(std::atan2(v.dot(basis.left()),v.dot(basis))*bins/(2*arena_policy::pi)))+bins)%bins;
    }
    Vec heading(int k,int bins)const{
        double theta=2*arena_policy::pi*k/bins;
        auto point=basis*std::cos(theta)+basis.left()*std::sin(theta);
        return {point.x,point.y};
    }
    int peak(int start,int width)const{
        return int(std::max_element(preference.begin()+start,preference.begin()+start+width)-preference.begin())-start;
    }
    double learnedCost(const Route& r)const{
        int act=r.action,slot=act==A_THROW?2:1,base=act==A_THROW?38:5;
        int m=r.move.sq()<.01?32:sector(r.move,32);
        double action=std::clamp(preference[act]-ceiling[0],-9.f,0.f);
        double walk=std::clamp(preference[base+m]-ceiling[slot],-7.f,0.f);
        double aim=0;
        if(act==A_DASH||act==A_MELEE){
            int start=act==A_DASH?167:135,ix=sector(r.aim,32);
            aim=std::clamp(preference[start+ix]-ceiling[act==A_DASH?5:4],-8.f,0.f);
        }
        if(act==A_THROW){
            int ix=sector(r.aim,64);float steer=m==32?0.f:float(arena_policy::rings()[m].y);
            aim=std::clamp(preference[71+ix]+steer*preference[201+ix]-ceiling[3],-7.f,2.f);
        }
        return GAIN*(action+.56*walk+.55*aim);
    }
"""
    code=code.replace('GAIN',f'{gain:.4f}');body=body[:start]+code+body[start:]
    tag='        trackPeople();';assert body.count(tag)==1;body=body.replace(tag,'        readPolicy(o);\n'+tag)
    body=body.replace('r.value=evaluate(r,shot);','r.value=evaluate(r,shot)+learnedCost(r);')
    tag='        vector<Vec> dirs;'
    add="""
        unsigned legalMask=tracking::legal(o,*c);
        for(int k=0;k<4;k++)if(legalMask&(1u<<k)){
            int offset=k==A_THROW?38:5;
            int m=peak(offset,33);Vec move=m==32?Vec{}:heading(m,32);
            Vec aim{};
            if(k==A_THROW){
                float lateral=m==32?0.f:float(arena_policy::rings()[m].y);int bestBin=0;
                for(int j=1;j<64;j++)if(preference[71+j]+lateral*preference[201+j]>preference[71+bestBin]+lateral*preference[201+bestBin])bestBin=j;
                aim=heading(bestBin,64);
            }else if(k==A_DASH||k==A_MELEE)aim=heading(peak(k==A_DASH?167:135,32),32);
            if(k!=A_DASH||!o.me().cd)consider(move,k,aim);
        }
"""
    assert body.count(tag)==1; body=body.replace(tag,add+tag)
    if not firing:body=body.replace('if(corrected.target>=0) best.aim=corrected.dir;', 'if(corrected.target>=0 && best.aim.sq()<.1) best.aim=corrected.dir;')
    combined=network+body;assert len(combined.encode('utf-16-le'))//2<=262144,len(combined)
    p=LAB/f'route-prior-{i}.cpp';p.write_text(combined,'utf8');return p
if __name__=='__main__':
    for i,(gain,fire) in enumerate([(2.5,0),(8,0),(16,0),(.35,1),(28,0)]):
        matches(build(i,gain,fire),PANEL,PRACTICE,'prior-dev',6)

