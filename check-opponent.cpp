#include "dart.hpp"
#include <cmath>
#include "opponent_features.inc"
#include "opponent_weights.inc"
#include "opponent_network.inc"
int main(){float input[32]{},output[9];OpponentNetwork::forward(input,output);for(float x:output)if(!std::isfinite(x))return 1;}
