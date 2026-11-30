S31_HOT Heads forward(const bi& observation,const Grid& terrain)const {
    NeuralWorkspace scratch;
    for (int index=0; index<426; ++index) {
        float value=observation.x[index];
        if (dX) value=(value-mean[index])*dV[index];
        scratch.features[index]=std::clamp(value,-8.f,8.f);
    }
    int cursor=426;
    for (int cell:observation.cells) {
        if (cell<0) std::fill_n(scratch.features+cursor,32,0.f);
        else std::copy_n(terrain.local.data()+32*cell,32,scratch.features+cursor);
        cursor+=32;
    }
    std::copy_n(terrain.pool.data(),64,scratch.features+cursor);
    scratch.project(input,scratch.features,scratch.state);
    scratch.rectify(scratch.state,320);
    for (const auto& block:blocks) {
        scratch.project(block[0],scratch.state,scratch.intermediate);
        scratch.rectify(scratch.intermediate,320);
        scratch.project(block[1],scratch.intermediate,scratch.residual);
        for (int index=0; index<320; ++index)
            scratch.state[index]=std::max(0.f,scratch.state[index]+scratch.residual[index]);
    }
    for (int family=0; family<4; ++family) {
        float* pooled=scratch.state+320+family*32;
        std::fill_n(pooled,32,0.f);
        int option=0;
        for (const auto& values:observation.options[family]) {
            scratch.project(options[family][0],values.data(),scratch.intermediate);
            scratch.rectify(scratch.intermediate,32);
            float* encoded=scratch.embeddings[family][option++];
            scratch.project(options[family][1],scratch.intermediate,encoded);
            for (int channel=0; channel<32; ++channel)
                pooled[channel]=std::max(pooled[channel],encoded[channel]);
        }
    }
    scratch.project(ea,scratch.state,scratch.context);
    scratch.rectify(scratch.context,160);
    scratch.project(offset,scratch.context,scratch.offsets);
    scratch.project(act,scratch.context,scratch.actions);
    scratch.project(move,scratch.context,scratch.movement);
    scratch.project(dQ,scratch.context,scratch.bearings);
    for (int family=0; family<4; ++family) {
        int option_count=int(observation.options[family].size());
        for (int option=0; option<option_count; ++option) {
            float* encoded=scratch.embeddings[family][option];
            for (int channel=0; channel<32; ++channel)
                encoded[channel]=std::max(0.f,encoded[channel]+scratch.offsets[32*family+channel]);
            scratch.project(options[family][2],encoded,scratch.intermediate);
            if (family==0) {
                for (int action=0; action<5; ++action)
                    scratch.movement[17*action+option]+=scratch.intermediate[action];
            } else {
                int output=(family==1?0:family==2?64:96)+option;
                scratch.bearings[output]+=scratch.intermediate[0];
            }
        }
    }
    Heads result{Floats(scratch.actions,scratch.actions+5),
                 Floats(scratch.movement,scratch.movement+85),Floats(320,0)};
    for (int action=0; action<5; ++action)
        if (!observation.acts[action]) result.act[action]=-1e9f;
    if (observation.acts[4]&&!observation.moves[1]) result.move[0]=-1e9f;
    for (int action=1; action<=3; ++action) {
        int offset=action==1?0:action==2?64:96;
        for (int bearing=0; bearing<64; ++bearing)
            result.aim[64*action+bearing]=(action>1&&bearing>=32)?-1e9f:scratch.bearings[offset+bearing];
    }
    return result;
}
