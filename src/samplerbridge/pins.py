"""Pinned native dependency versions, source revisions and hashes."""

from __future__ import annotations

LLAMA_CPP_TAG = "v1.2.0"
LLAMA_CPP_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
LLAMA_CPP_URL = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.tar.gz"
LLAMA_TARBALL_SHA256 = "f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0"
LLAMA_SAMPLER_SOURCE_SHA256 = "4ebee0f29e27d356433811f6724959d4d96b89d968f6e38faa3747972bab00d2"
LLAMA_HEADER_SHA256 = "e2659bfcc2b84af14beba0839be386cac364756e106273a0390de6c27d84c9b8"
LLAMA_SAMPLER_SOURCE_REL = "src/llama-sampler.cpp"
LLAMA_HEADER_REL = "include/llama.h"

TRANSFORMERS_VERSION = "4.57.1"
TRANSFORMERS_LOGITS_PROCESS_SHA256 = (
    "6481506629ff6f021157e893fc64c4e7b5b06a72072771809d679387cb54a4b1"
)
TRANSFORMERS_UTILS_SHA256 = (
    "a20024b1e82ed5361a524d238d2197be5407abc91297dd9888c57e8284d63fef"
)
TORCH_VERSION_PREFIX = "2.7.1"
NUMPY_VERSION = "2.5.5"

REQUIRED_LLAMA_SYMBOLS = (
    "llama_sampler_apply",
    "llama_sampler_chain_add",
    "llama_sampler_chain_default_params",
    "llama_sampler_chain_init",
    "llama_sampler_free",
    "llama_sampler_init_dist",
    "llama_sampler_init_min_p",
    "llama_sampler_init_temp",
    "llama_sampler_init_top_k",
    "llama_sampler_init_top_p",
)
