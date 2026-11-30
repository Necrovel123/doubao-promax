from pathlib import Path
import os,sys,json,re,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
p=Path(__file__).resolve().parent
m=np.load(p/'opponent-model.npz'); H=len(m['b1']); assert H==12
arrays=[];scales=[];biases=[];qparams=[]
for w,b in [(m['w1'].T,m['b1']),(m['w2'].T,m['b2'])]:
    scale=np.max(np.abs(w),axis=1)/127
    quantized=np.clip(np.rint(w/scale[:,None]),-127,127).astype(np.int8)
    arrays.append(quantized.tobytes());scales.extend(scale);biases.extend(b);qparams.append((quantized*scale[:,None]).T)
hexdata=b''.join(arrays).hex()
def floats(v):return ','.join(format(float(x),'.8g')+'f' if '.' in format(float(x),'.8g') or 'e' in format(float(x),'.8g') else format(float(x),'.8g')+'.f' for x in v)
weights='static constexpr char opponent_weights[]="'+hexdata+'";\n'
weights+='static constexpr float opponent_scales[]={'+floats(scales)+'};\n'
weights+='static constexpr float opponent_biases[]={'+floats(biases)+'};\n'
(p/'opponent_weights.inc').write_text(weights,'utf8')
inference='''struct OpponentNetwork {
    static void forward(const float* features,float* output) {
        float hidden[12]{};
        int cursor=0;
        auto nibble=[](char c){return c<='9'?c-'0':c-'a'+10;};
        auto weight=[&](){int value=nibble(opponent_weights[cursor])*16+nibble(opponent_weights[cursor+1]);cursor+=2;return value>127?value-256:value;};
        for(int unit=0;unit<21;++unit) {
            float value=0;
            const float* input=unit<12?features:hidden;
            for(int index=0;index<(unit<12?32:12);++index)value+=input[index]*weight();
            value=value*opponent_scales[unit]+opponent_biases[unit];
            if(unit<12)hidden[unit]=std::max(0.f,value);else output[unit-12]=value;
        }
    }
    static dart::Action predict(const dart::Obs& observation,const dart::GameInfo& info) {
        dart::Action action;
        const auto& enemy=observation.p[1-observation.seat];
        if(!enemy.vis){action.mx=4*enemy.vx;action.my=4*enemy.vy;return action;}
        OpponentFeatures features(observation,info);
        float output[9];forward(features.values,output);
        action.act=std::max_element(output,output+5)-output;
        auto rotate=[&](float x,float y,dart::i64& xx,dart::i64& yy){
            double scale=1000/std::max(1.,std::hypot(double(x),double(y)));
            xx=std::lround((x*features.ux-y*features.uy)*scale);
            yy=std::lround((x*features.uy+y*features.ux)*scale);
        };
        rotate(output[5],output[6],action.mx,action.my);
        double length=std::hypot(output[7],output[8]);
        if(length<.2)rotate(1,0,action.ax,action.ay);
        else rotate(output[7]/length,output[8]/length,action.ax,action.ay);
        return action;
    }
};
'''
(p/'opponent_network.inc').write_text(inference,'utf8')
