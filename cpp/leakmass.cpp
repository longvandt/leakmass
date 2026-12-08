// leakmass: teacher-forced script-class probability mass on fixed answers.
//
// For every answer token, given the chat prompt and the answer so far, it reads the model's full next-token
// distribution (before any sampler) and writes how much probability goes to each script class of the vocabulary
// (class ids come from a mask file, one byte per token id, built by `python -m leakmass mask`).
//
//   leakmass --lm-dump-vocab vocab.hex -m model.gguf
//   leakmass --lm-in answers.jsonl --lm-mask mask.bin --lm-out scores.tsv -m model.gguf [-ngl 99] [--ple ...] [-c 4096]
//
// answers.jsonl: one object per line: {"id": "...", "prompt": "<chat-templated prompt text>", "answer": "<text>"}
// scores.tsv:    id, i, token, logp, rank, top1, mass_0 ... mass_{K-1}   (one row per answer token)
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

static std::string to_hex(const std::string & s) {
    static const char * d = "0123456789abcdef";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(d[c >> 4]);
        out.push_back(d[c & 15]);
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string in_path, mask_path, out_path, vocab_path;

    // take our own flags out, pass the rest to llama.cpp's parser
    std::vector<char *> rest = {argv[0]};
    for (int i = 1; i < argc; i++) {
        auto take = [&](std::string & dst) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", argv[i]);
                exit(1);
            }
            dst = argv[++i];
        };
        if      (!strcmp(argv[i], "--lm-in"))         take(in_path);
        else if (!strcmp(argv[i], "--lm-mask"))       take(mask_path);
        else if (!strcmp(argv[i], "--lm-out"))        take(out_path);
        else if (!strcmp(argv[i], "--lm-dump-vocab")) take(vocab_path);
        else rest.push_back(argv[i]);
    }

    common_params params;
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    if (params.n_ctx == 0) params.n_ctx = 4096;   // not the model's training context
    params.n_batch  = std::min(params.n_batch, 512); // logits of every answer token are kept: n_batch * n_vocab floats
    params.n_ubatch = std::min(params.n_ubatch, params.n_batch);
    params.n_parallel = 1;
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    if (!vocab_path.empty()) {
        // tokenizer only: no weights are read
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model * vm = llama_model_load_from_file(params.model.path.c_str(), mp);
        if (!vm) {
            LOG_ERR("failed to load vocabulary from %s\n", params.model.path.c_str());
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(vm);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::ofstream f(vocab_path);
        for (int t = 0; t < n_vocab; t++) {
            f << to_hex(common_token_to_piece(vocab, t, /*special=*/false)) << "\n";
        }
        LOG_INF("wrote %d pieces to %s\n", n_vocab, vocab_path.c_str());
        llama_model_free(vm);
        llama_backend_free();
        return 0;
    }

    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    if (!model) {
        LOG_ERR("failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    if (in_path.empty() || mask_path.empty() || out_path.empty()) {
        LOG_ERR("need --lm-in, --lm-mask and --lm-out\n");
        return 1;
    }

    std::vector<uint8_t> mask(n_vocab, 0);
    {
        std::ifstream f(mask_path, std::ios::binary);
        f.read((char *) mask.data(), n_vocab);
        if (f.gcount() != n_vocab) {
            LOG_ERR("mask has %lld bytes, vocabulary has %d tokens\n", (long long) f.gcount(), n_vocab);
            return 1;
        }
    }
    const int n_cls = 1 + *std::max_element(mask.begin(), mask.end());

    llama_context * ctx = init->context();
    const int n_ctx   = llama_n_ctx(ctx);
    const int n_batch = std::min<int>(params.n_batch, n_ctx);

    std::ifstream fin(in_path);
    FILE * fout = fopen(out_path.c_str(), "w");
    fprintf(fout, "id\ti\ttoken\tlogp\trank\ttop1");
    for (int c = 0; c < n_cls; c++) fprintf(fout, "\tmass_%d", c);
    fprintf(fout, "\n");

    common_batch batch(ctx);
    std::vector<double> cls(n_cls);
    std::string line;
    int n_rec = 0, n_skip = 0;
    long long n_scored = 0;

    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        const json rec = json::parse(line);
        const std::string id = rec.at("id").get<std::string>();
        const auto p_tok = common_tokenize(vocab, rec.at("prompt").get<std::string>(), /*add_special=*/true, /*parse_special=*/true);
        const auto a_tok = common_tokenize(vocab, rec.at("answer").get<std::string>(), false, false);

        std::vector<llama_token> toks = p_tok;
        toks.insert(toks.end(), a_tok.begin(), a_tok.end());
        const int n_p = (int) p_tok.size();
        const int n   = (int) toks.size();
        if (n > n_ctx || a_tok.empty() || n_p == 0) {
            LOG_WRN("skip %s: %d tokens (n_ctx %d)\n", id.c_str(), n, n_ctx);
            n_skip++;
            continue;
        }

        llama_memory_clear(llama_get_memory(ctx), true);

        // logits at position j predict token j+1; we need j = n_p-1 .. n-2
        for (int b0 = 0; b0 < n; b0 += n_batch) {
            const int b1 = std::min(n, b0 + n_batch);
            batch.clear();
            std::vector<int> outs;
            for (int j = b0; j < b1; j++) {
                const bool out = j >= n_p - 1 && j <= n - 2;
                batch.add(toks[j], j, 0, out);
                if (out) outs.push_back(j);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("decode failed on %s\n", id.c_str());
                return 1;
            }
            for (size_t k = 0; k < outs.size(); k++) {
                const int j = outs[k];
                const float * lg = llama_get_logits_ith(ctx, (int32_t) (j - b0)); // batch index
                const llama_token next = toks[j + 1];

                float mx = lg[0];
                int top1 = 0;
                for (int t = 1; t < n_vocab; t++) if (lg[t] > mx) { mx = lg[t]; top1 = t; }
                std::fill(cls.begin(), cls.end(), 0.0);
                double z = 0.0;
                int rank = 0;
                const float ln = lg[next];
                for (int t = 0; t < n_vocab; t++) {
                    const double e = std::exp((double) (lg[t] - mx));
                    z += e;
                    cls[mask[t]] += e;
                    rank += lg[t] > ln;
                }
                fprintf(fout, "%s\t%d\t%d\t%.6f\t%d\t%d", id.c_str(), j + 1 - n_p, next,
                        (double) (ln - mx) - std::log(z), rank, top1);
                for (int c = 0; c < n_cls; c++) fprintf(fout, "\t%.4e", cls[c] / z);
                fprintf(fout, "\n");
                n_scored++;
            }
        }
        n_rec++;
        if (n_rec % 10 == 0) LOG_INF("%d answers, %lld tokens scored\n", n_rec, n_scored);
    }
    fclose(fout);
    LOG_INF("done: %d answers, %d skipped, %lld tokens scored -> %s\n", n_rec, n_skip, n_scored, out_path.c_str());
    llama_perf_context_print(ctx);
    llama_backend_free();
    return 0;
}
