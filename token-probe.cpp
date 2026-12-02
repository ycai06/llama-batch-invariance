// Local model-only latency probe. One process per configuration because backend flags may persist.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double>(end - begin).count();
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    llama_backend_init();
    const auto model_params = [] {
        auto p = llama_model_default_params();
        p.n_gpu_layers = 99;
        return p;
    }();
    auto *model = llama_model_load_from_file(argv[1], model_params);
    if (!model) return 1;
    const auto *vocab = llama_model_get_vocab(model);
    const int invariant = std::stoi(argv[2]);
    const int ubatch = std::stoi(argv[3]);
    const std::string prompt = std::getenv("STUDY_PROMPT") ? std::getenv("STUDY_PROMPT") : "Explain in simple terms why the order of additions can affect floating point results. Give one example.";
    std::vector<llama_token> input(prompt.size() + 8);
    int n = llama_tokenize(vocab, prompt.data(), prompt.size(), input.data(), input.size(), true, false);
    if (n <= 0) return 1;
    input.resize(n);

    const int generated = std::getenv("STUDY_TOKENS") ? std::stoi(std::getenv("STUDY_TOKENS")) : 32;
    if (generated < 2 || generated > 1024 || n > 4096) return 2;
    for (int rep = 0; rep <= 3; ++rep) {
        auto p = llama_context_default_params();
        p.n_ctx = std::max(256, n + generated + 8);
        p.n_batch = std::max(128, n);
        p.n_ubatch = ubatch;
        p.batch_invariant = invariant;
        auto *ctx = llama_init_from_model(model, p);
        if (!ctx) return 1;
        auto *batch = llama_batch_ext_init(ctx);
        std::vector<llama_token> ids;
        auto previous = input;
        int pos = 0;
        Clock::time_point first;
        const auto start = Clock::now();
        for (int step = 0; step < generated; ++step) {
            llama_batch_ext_clear(batch);
            for (auto token : previous) {
                auto index = llama_batch_ext_add_token(batch, 0, token);
                llama_batch_ext_set_pos(batch, index, &pos);
                ++pos;
            }
            llama_batch_ext_set_output_logits(batch, previous.size() - 1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
            const auto *logits = llama_get_logits_ith(ctx, -1);
            if (!logits) return 1;
            llama_token next = std::max_element(logits, logits + llama_vocab_n_tokens(vocab)) - logits;
            if (step == 0) first = Clock::now();
            ids.push_back(next);
            previous.assign(1, next);
        }
        const auto end = Clock::now();
        if (rep > 0) {
            std::printf("%d,%d,%d,%d,%.3f,%.3f,", invariant, ubatch, rep, n,
                seconds(start, first)*1000, (generated - 1)/seconds(first, end));
            for (auto id : ids) std::printf("%d ", id);
            std::puts("");
        }
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
}
