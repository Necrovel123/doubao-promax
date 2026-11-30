template<class Features, class Heads>
void mask_unsafe_recall(const Features& features, Heads& logits) {
    // Adapter for an encoder whose stationary movement row exposes blind-shot collision at index 7.
    if (features.acts[dart::A_RECALL] && features.options[0][0][7] > 0.f)
        logits.act[dart::A_RECALL] = -1e9f;
}
