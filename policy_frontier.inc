struct PolicyWeights {
    std::array<double,64> mass{};
    int size=0;
    double sum=0;
    void assign(const float* logits,int count,double temperature) {
        size=count;
        sum=0;
        float peak=*std::max_element(logits,logits+count);
        for (int index=0; index<count; ++index) {
            mass[index]=std::exp(temperature*(double(logits[index])-peak));
            sum+=mass[index];
        }
    }
    int sample(SplitMix64& random)const {
        double remaining=double(random.next()>>11)*0x1p-53*sum;
        int fallback=0;
        for (int index=0; index<size; ++index) {
            if (mass[index]>0) fallback=index;
            if (remaining<mass[index]) return index;
            remaining-=mass[index];
        }
        return fallback;
    }
};
struct PolicyFrontier {
    PolicyWeights action;
    std::array<PolicyWeights,5> translation,bearing;
    PolicyFrontier(const Heads& output,const bi& observation) {
        action.assign(output.act.data(),5,6.);
        for (int kind=0; kind<5; ++kind) {
            translation[kind].assign(output.move.data()+17*kind,observation.moves[kind]?17:1,6.);
            bearing[kind].assign(output.aim.data()+64*kind,kind==1?64:kind==2||kind==3?32:1,6.);
        }
    }
    Choice draw(SplitMix64& random)const {
        int kind=action.sample(random);
        int movement=translation[kind].sample(random);
        int direction=bearing[kind].sample(random);
        return {kind,movement,direction};
    }
    std::vector<Action> best(int requested)const {
        struct Ranked {double probability; int key; Choice choice;};
        std::array<Ranked,16> selected;
        int count=0,limit=std::clamp(requested,0,16);
        if (!limit) return {};
        for (int kind=0; kind<5; ++kind) {
            if (!(action.mass[kind]>0)) continue;
            double directions[64];
            const auto& motions=translation[kind];
            const auto& angles=bearing[kind];
            for (int direction=0; direction<angles.size; ++direction)
                directions[direction]=angles.mass[direction]/angles.sum;
            for (int movement=0; movement<motions.size; ++movement) {
                if (!(motions.mass[movement]>0)) continue;
                double joint=action.mass[kind]*(motions.mass[movement]/motions.sum);
                for (int direction=0; direction<angles.size; ++direction) {
                    if (!(angles.mass[direction]>0)) continue;
                    Ranked item{joint*directions[direction],(kind*17+movement)*64+direction,{kind,movement,direction}};
                    auto better=[](const Ranked& lhs,const Ranked& rhs) {
                        return lhs.probability>rhs.probability || (lhs.probability==rhs.probability&&lhs.key<rhs.key);
                    };
                    if (count==limit&&!better(item,selected[count-1])) continue;
                    int position=std::min(count,limit-1);
                    while (position>0&&better(item,selected[position-1])) {
                        selected[position]=selected[position-1];
                        --position;
                    }
                    selected[position]=item;
                    if (count<limit) ++count;
                }
            }
        }
        std::vector<Action> result;
        result.reserve(count);
        for (int index=0; index<count; ++index) result.push_back(decode(selected[index].choice));
        return result;
    }
};
