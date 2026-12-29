#include "gguf.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

// Exact in-place GGUF LoRA baker for 2D dense and 3D MoE routed-expert tensors.
// Preserves every tensor's exact upstream ggml_type (Q5_K, Q6_K, Q8_0, BF16, F16, Q4_K, etc.)
// and exact upstream byte size, leaving all non-LoRA tensors 100% bit-for-bit identical!
//
// Usage:
//   bake_cyber_lora_inplace <orig.gguf> <lora.gguf> <out.gguf> [scale_override]
int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "usage: %s <orig.gguf> <lora.gguf> <out.gguf> [scale_mul=1.0]\n", argv[0]);
        return 1;
    }
    const char* orig_path = argv[1];
    const char* lora_path = argv[2];
    const char* out_path  = argv[3];
    const float scale_mul = (argc == 5) ? strtof(argv[4], nullptr) : 1.0f;

    ggml_context* mctx_o = nullptr;
    gguf_init_params po = { /*no_alloc=*/true, &mctx_o };
    gguf_context* g_orig = gguf_init_from_file(orig_path, po);
    if (!g_orig) { fprintf(stderr, "failed to open orig %s\n", orig_path); return 1; }

    ggml_context* mctx_l = nullptr;
    gguf_init_params pl = { /*no_alloc=*/true, &mctx_l };
    gguf_context* g_lora = gguf_init_from_file(lora_path, pl);
    if (!g_lora) { fprintf(stderr, "failed to open lora %s\n", lora_path); return 1; }

    float alpha = 1.0f;
    int64_t aid = gguf_find_key(g_lora, "adapter.lora.alpha");
    if (aid >= 0) {
        alpha = gguf_get_val_f32(g_lora, aid);
    }
    printf("Opened LoRA %s: n_tensors=%lld, adapter.lora.alpha=%.4f, scale_mul=%.4f\n",
           lora_path, (long long)gguf_get_n_tensors(g_lora), alpha, scale_mul);

    // Map base tensor name -> (tid_a, tid_b)
    struct Pair { int64_t a = -1; int64_t b = -1; };
    std::unordered_map<std::string, Pair> pairs;
    const int64_t n_lt = gguf_get_n_tensors(g_lora);
    for (int64_t i = 0; i < n_lt; ++i) {
        std::string name = gguf_get_tensor_name(g_lora, i);
        const std::string sa = ".lora_a";
        const std::string sb = ".lora_b";
        if (name.size() > sa.size() && name.compare(name.size() - sa.size(), sa.size(), sa) == 0) {
            pairs[name.substr(0, name.size() - sa.size())].a = i;
        } else if (name.size() > sb.size() && name.compare(name.size() - sb.size(), sb.size(), sb) == 0) {
            pairs[name.substr(0, name.size() - sb.size())].b = i;
        }
    }

    // Copy orig file to out file first, then patch each target tensor in-place at its exact byte offset!
    {
        std::ifstream src(orig_path, std::ios::binary);
        std::ofstream dst(out_path, std::ios::binary);
        if (!src || !dst) { fprintf(stderr, "failed opening copy streams\n"); return 1; }
        const size_t BUF = 64 * 1024 * 1024;
        std::vector<char> buf(BUF);
        while (src) {
            src.read(buf.data(), BUF);
            std::streamsize n = src.gcount();
            if (n > 0) dst.write(buf.data(), n);
        }
        dst.flush();
    }

    auto read_lora_f32 = [&](int64_t tid) -> std::vector<float> {
        const char* name = gguf_get_tensor_name(g_lora, tid);
        ggml_tensor* t = ggml_get_tensor(mctx_l, name);
        enum ggml_type ty = gguf_get_tensor_type(g_lora, tid);
        size_t off = gguf_get_data_offset(g_lora) + gguf_get_tensor_offset(g_lora, tid);
        size_t sz  = gguf_get_tensor_size(g_lora, tid);
        int64_t nelem = ggml_nelements(t);
        std::vector<uint8_t> raw(sz);
        std::ifstream f(lora_path, std::ios::binary);
        f.seekg(off);
        f.read(reinterpret_cast<char*>(raw.data()), sz);
        std::vector<float> out(nelem);
        if (ty == GGML_TYPE_F32) {
            memcpy(out.data(), raw.data(), (size_t)nelem * sizeof(float));
        } else {
            const auto* tr = ggml_get_type_traits(ty);
            tr->to_float(raw.data(), out.data(), nelem);
        }
        return out;
    };

    std::fstream out_f(out_path, std::ios::in | std::ios::out | std::ios::binary);
    if (!out_f) { fprintf(stderr, "failed opening %s for in-place update\n", out_path); return 1; }

    int n_baked = 0;
    for (const auto& kv : pairs) {
        const std::string& tname = kv.first;
        const Pair& pr = kv.second;
        if (pr.a < 0 || pr.b < 0) {
            fprintf(stderr, "incomplete lora pair for %s\n", tname.c_str());
            return 1;
        }
        int64_t tid_o = gguf_find_tensor(g_orig, tname.c_str());
        if (tid_o < 0) {
            fprintf(stderr, "WARN: target tensor %s not found in %s (skipping)\n", tname.c_str(), orig_path);
            continue;
        }

        ggml_tensor* to = ggml_get_tensor(mctx_o, tname.c_str());
        ggml_tensor* ta = ggml_get_tensor(mctx_l, gguf_get_tensor_name(g_lora, pr.a));
        ggml_tensor* tb = ggml_get_tensor(mctx_l, gguf_get_tensor_name(g_lora, pr.b));

        const int64_t ncols  = to->ne[0];
        const int64_t nrows  = to->ne[1];
        const int64_t nslices = (to->ne[2] > 0) ? to->ne[2] : 1; // 1 for 2D, 256 for 3D MoE experts
        const int64_t rank   = ta->ne[1];

        if (ta->ne[0] != ncols || tb->ne[0] != rank || tb->ne[1] != nrows ||
            ((ta->ne[2] > 0 ? ta->ne[2] : 1) != nslices) ||
            ((tb->ne[2] > 0 ? tb->ne[2] : 1) != nslices)) {
            fprintf(stderr, "SHAPE MISMATCH on %s: orig=[%lld,%lld,%lld] A=[%lld,%lld,%lld] B=[%lld,%lld,%lld]\n",
                    tname.c_str(),
                    (long long)to->ne[0], (long long)to->ne[1], (long long)to->ne[2],
                    (long long)ta->ne[0], (long long)ta->ne[1], (long long)ta->ne[2],
                    (long long)tb->ne[0], (long long)tb->ne[1], (long long)tb->ne[2]);
            return 1;
        }

        const float scale = (alpha / (float)rank) * scale_mul;
        std::vector<float> A = read_lora_f32(pr.a); // [nslices, rank, ncols]
        std::vector<float> B = read_lora_f32(pr.b); // [nslices, nrows, rank]

        enum ggml_type orig_ty = gguf_get_tensor_type(g_orig, tid_o);
        size_t orig_off = gguf_get_data_offset(g_orig) + gguf_get_tensor_offset(g_orig, tid_o);
        size_t orig_sz  = gguf_get_tensor_size(g_orig, tid_o);

        std::vector<uint8_t> raw(orig_sz);
        out_f.seekg(orig_off);
        out_f.read(reinterpret_cast<char*>(raw.data()), orig_sz);
        if (!out_f) { fprintf(stderr, "read failed on %s\n", tname.c_str()); return 1; }

        const auto* traits = ggml_get_type_traits(orig_ty);
        const auto* cpu    = ggml_get_type_traits_cpu(orig_ty);
        const size_t row_bytes = ggml_row_size(orig_ty, ncols);
        const size_t slice_bytes = row_bytes * (size_t)nrows;

        double sq_w = 0.0, sq_dw = 0.0;

        #pragma omp parallel reduction(+:sq_w, sq_dw)
        {
            std::vector<float> row(ncols);
            #pragma omp for schedule(static) collapse(2)
            for (int64_t s = 0; s < nslices; ++s) {
                for (int64_t r = 0; r < nrows; ++r) {
                    uint8_t* ptr = raw.data() + (size_t)s * slice_bytes + (size_t)r * row_bytes;
                    traits->to_float(ptr, row.data(), ncols);
                    const float* b_row = B.data() + ((size_t)s * nrows + (size_t)r) * rank;
                    const float* a_slice = A.data() + (size_t)s * rank * ncols;
                    for (int64_t c = 0; c < ncols; ++c) {
                        float delta = 0.0f;
                        for (int64_t k = 0; k < rank; ++k) {
                            delta += b_row[k] * a_slice[(size_t)k * ncols + c];
                        }
                        delta *= scale;
                        sq_w  += (double)row[c] * row[c];
                        sq_dw += (double)delta * delta;
                        row[c] += delta;
                    }
                    cpu->from_float(row.data(), ptr, ncols);
                }
            }
        }

        out_f.seekp(orig_off);
        out_f.write(reinterpret_cast<const char*>(raw.data()), orig_sz);
        if (!out_f) { fprintf(stderr, "write failed on %s\n", tname.c_str()); return 1; }
        n_baked += 1;
        if (n_baked <= 6 || n_baked == (int)pairs.size()) {
            printf("  [%2d/%zu] Baked %-32s [%lldx%lldx%lld] (%s) | scale=%.3f | ||dW||/||W||=%.5f\n",
                   n_baked, pairs.size(), tname.c_str(),
                   (long long)ncols, (long long)nrows, (long long)nslices,
                   ggml_type_name(orig_ty), scale, sqrt(sq_dw / (sq_w + 1e-12)));
        }
    }

    out_f.flush();
    printf("Successfully baked %d LoRA tensors in-place into %s (exact byte size preserved)\n", n_baked, out_path);
    ggml_free(mctx_o); gguf_free(g_orig);
    ggml_free(mctx_l); gguf_free(g_lora);
    return 0;
}
