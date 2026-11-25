#include "log.h"
#include "gguf.h"
#include "quant_ref.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <map>

using namespace fnx;

static void usage() {
    printf("fnx_quant <shard.gguf> --all-types [--sample N]\n");
    printf("fnx_quant <shard.gguf> --tensor <name> [--full] [--out file.f32]\n");
}

struct Stats {
    double mn = 1e300, mx = -1e300, sum = 0, sumsq = 0;
    int64_t n = 0, zeros = 0;
    bool bad = false;
    void add(float v) {
        if (std::isnan(v) || std::isinf(v)) { bad = true; return; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v; sumsq += (double)v * v;
        if (v == 0.0f) zeros++;
        n++;
    }
    void report(const char* name, const char* type) {
        double mean = n ? sum / n : 0;
        double var  = n ? sumsq / n - mean * mean : 0;
        if (var < 0) var = 0;
        LOGI("%-42s %-8s n=%lld min=%.5f max=%.5f mean=%.6f std=%.6f zeros=%.2f%%%s",
             name, type, (long long)n, mn, mx, mean, sqrt(var),
             n ? 100.0 * zeros / n : 0, bad ? "  *** NaN/Inf PRESENT ***" : "");
    }
};

int main(int argc, char** argv) {
    Log::inst().open("quant");
    Log::inst().set_level(LogLevel::Debug);
    LOGI("fnx_quant | backend: %s", quant_ref_backend());
    if (argc < 3) { usage(); return 1; }

    std::string path = argv[1], tname, out;
    bool all_types = false, full = false;
    int64_t sample = 262144;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--all-types")) all_types = true;
        else if (!strcmp(argv[i], "--full")) full = true;
        else if (!strcmp(argv[i], "--tensor") && i + 1 < argc) tname = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--sample") && i + 1 < argc) sample = atoll(argv[++i]);
    }

    GgufFile g;
    std::string err;
    gguf_register_type(42, "Q2_0");
    if (!g.open(path, err)) { LOGE("open failed: %s", err.c_str()); return 2; }
    g.refresh_tensor_sizes();

    auto decode_and_stat = [&](const TensorInfo& t, bool do_full, const std::string& dump_path) -> int {
        int64_t bs = type_block_size(t.type);
        if (bs <= 0) { LOGW("%s: unknown block size for type %u, skipping", t.name.c_str(), t.type); return 0; }
        int64_t n = (int64_t)t.n_elem();
        if (n % bs) { LOGE("%s: elem count %lld not multiple of block %lld", t.name.c_str(), (long long)n, (long long)bs); return 3; }
        int64_t k = do_full ? n : (sample / bs) * bs;
        if (k <= 0) k = bs;
        if (k > n) k = n;

        std::vector<float> buf((size_t)k);
        if (!dequantize_row(t.type, g.tensor_data(t), buf.data(), k)) {
            LOGE("%s: dequant failed", t.name.c_str()); return 3;
        }
        Stats st;
        for (float v : buf) st.add(v);
        st.report(t.name.c_str(), quant_name(t.type));

        if (!dump_path.empty()) {
            FILE* f = fopen(dump_path.c_str(), "wb");
            if (f) { fwrite(buf.data(), sizeof(float), buf.size(), f); fclose(f);
                     LOGI("wrote %lld floats to %s", (long long)buf.size(), dump_path.c_str()); }
            else LOGW("cannot write %s", dump_path.c_str());
        }
        return st.bad ? 4 : 0;
    };

    int rc = 0;
    if (all_types) {
        std::map<uint32_t, const TensorInfo*> first_of_type;
        for (const auto& t : g.tensors())
            if (t.nbytes && first_of_type.find(t.type) == first_of_type.end())
                first_of_type[t.type] = &t;
        LOGI("=== decoding one tensor per quant type (sample=%lld elems each) ===", (long long)sample);
        for (auto& kv : first_of_type) {
            int r = decode_and_stat(*kv.second, false, "");
            if (r) rc = r;
        }
        LOGI("checked %zu distinct types", first_of_type.size());
    } else if (!tname.empty()) {
        const TensorInfo* found = nullptr;
        for (const auto& t : g.tensors()) if (t.name == tname) { found = &t; break; }
        if (!found) { LOGE("tensor not found: %s", tname.c_str()); return 2; }
        rc = decode_and_stat(*found, full, out);
    } else {
        usage(); return 1;
    }

    LOGI("exit code %d", rc);
    Log::inst().close();
    return rc;
}