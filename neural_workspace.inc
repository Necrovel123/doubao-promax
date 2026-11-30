struct NeuralWorkspace {
    float rounded[640];
    float features[618], state[448], intermediate[320], residual[320];
    float embeddings[4][64][32];
    float context[160], offsets[128], actions[8], movement[88], bearings[128];

    S31_HOT void project(const Layer& layer, const float* values, float* result) {
        for (int i=0; i<layer.in; ++i) rounded[i]=bf(values[i]);
        std::fill_n(result,layer.stride,0.f);
        kernel(rounded,layer.w.data(),result,layer.in,layer.stride);
        for (int i=0; i<layer.out; ++i) result[i]+=layer.bias[i];
    }
    static void rectify(float* values,int count) {
        for (int i=0; i<count; ++i) values[i]=std::max(0.f,values[i]);
    }
};
