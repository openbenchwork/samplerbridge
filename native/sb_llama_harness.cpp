// SamplerBridge native llama.cpp sampler harness.
//
// This is a thin C ABI around the real llama.cpp sampler implementation
// (src/llama-sampler.cpp).  It constructs real llama_sampler components
// (temp, top-k, top-p, min-p), chains them in the requested order, applies
// the chain to a synthetic logits array, and returns the resulting
// probability distribution.  No sampler semantics are implemented here.

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int32_t SB_ORDER_TEMP  = 0;
constexpr int32_t SB_ORDER_TOP_K = 1;
constexpr int32_t SB_ORDER_TOP_P = 2;
constexpr int32_t SB_ORDER_MIN_P = 3;

} // namespace

extern "C" {

const char * sb_llama_version(void) {
    return llama_version();
}

// Apply real llama.cpp samplers to logits.
//
// order codes: 0=temp, 1=top_k, 2=top_p, 3=min_p.  The final distribution
// sampler (llama_sampler_init_dist) is appended natively so the chain
// produces normalized probabilities exactly as in llama_sampler_sample().
//
// Returns 0 on success, negative on invalid arguments / native failure.
int sb_llama_apply(
        const float * logits,
        int32_t       n_vocab,
        float         temperature,
        int32_t       top_k,
        float         top_p,
        float         min_p,
        int32_t       min_keep,
        const int32_t * order,
        int32_t         order_len,
        uint32_t        seed,
        float         * out_probs,
        int32_t       * out_selected) {
    if (!logits || !out_probs || n_vocab <= 0 || order_len < 0) {
        return -1;
    }
    if (min_keep < 0) {
        return -2;
    }
    if (order_len > 0 && !order) {
        return -3;
    }

    bool seen[4] = {false, false, false, false};
    for (int32_t i = 0; i < order_len; ++i) {
        const int32_t code = order[i];
        if (code < 0 || code > 3 || seen[code]) {
            return -4;
        }
        seen[code] = true;
    }

    std::vector<llama_token_data> cur(static_cast<size_t>(n_vocab));
    for (int32_t i = 0; i < n_vocab; ++i) {
        cur[static_cast<size_t>(i)] = llama_token_data{
            static_cast<llama_token>(i), logits[i], 0.0f};
    }

    llama_token_data_array cur_p = {
        cur.data(),
        cur.size(),
        -1,
        false,
    };

    llama_sampler_chain_params params = llama_sampler_chain_default_params();
    params.no_perf = true;
    llama_sampler * chain = llama_sampler_chain_init(params);
    if (!chain) {
        return -5;
    }

    for (int32_t i = 0; i < order_len; ++i) {
        llama_sampler * component = nullptr;
        switch (order[i]) {
            case SB_ORDER_TEMP:
                component = llama_sampler_init_temp(temperature);
                break;
            case SB_ORDER_TOP_K:
                component = llama_sampler_init_top_k(top_k);
                break;
            case SB_ORDER_TOP_P:
                component = llama_sampler_init_top_p(top_p, static_cast<size_t>(min_keep));
                break;
            case SB_ORDER_MIN_P:
                component = llama_sampler_init_min_p(min_p, static_cast<size_t>(min_keep));
                break;
            default:
                llama_sampler_free(chain);
                return -4;
        }
        if (!component) {
            llama_sampler_free(chain);
            return -6;
        }
        llama_sampler_chain_add(chain, component);
    }

    llama_sampler * dist = llama_sampler_init_dist(seed);
    if (!dist) {
        llama_sampler_free(chain);
        return -7;
    }
    llama_sampler_chain_add(chain, dist);

    llama_sampler_apply(chain, &cur_p);

    if (cur_p.size == 0 || cur_p.size > static_cast<size_t>(n_vocab) ||
        cur_p.selected < 0 || cur_p.selected >= static_cast<int64_t>(cur_p.size)) {
        llama_sampler_free(chain);
        return -8;
    }

    std::memset(out_probs, 0, sizeof(float) * static_cast<size_t>(n_vocab));
    double sum = 0.0;
    for (size_t i = 0; i < cur_p.size; ++i) {
        const llama_token id = cur_p.data[i].id;
        const float p = cur_p.data[i].p;
        if (id < 0 || id >= n_vocab || !std::isfinite(p) || p < 0.0f) {
            llama_sampler_free(chain);
            return -9;
        }
        out_probs[id] = p;
        sum += p;
    }
    if (!std::isfinite(sum) || std::fabs(sum - 1.0) > 1e-3) {
        llama_sampler_free(chain);
        return -10;
    }
    if (out_selected) {
        *out_selected = static_cast<int32_t>(cur_p.data[cur_p.selected].id);
    }

    llama_sampler_free(chain);
    return 0;
}

} // extern "C"
