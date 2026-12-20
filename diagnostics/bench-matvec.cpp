// Compare Citri's submit-to-completion latency with a single GGML Vulkan
// MUL_MAT graph using the same packed matrix and the same float32 input.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static double ggml_matvec_median(int type, int cols, int rows, const void *weight, const float *input) {
    char device[256] = {};
    if (!ggml_backend_vk_reg() || ggml_backend_vk_get_device_count() == 0) return -1;
    ggml_backend_vk_get_device_description(0, device, sizeof(device));
    if (!strstr(device, "7900 XTX")) {
        std::fprintf(stderr, "expected RX 7900 XTX, GGML selected %s\n", device);
        return -1;
    }
    auto backend = ggml_backend_vk_init(0);
    if (!backend) return -1;
    auto ctx = ggml_init({1024 * 1024, nullptr, true});
    auto weights = ggml_new_tensor_2d(ctx, static_cast<ggml_type>(type), cols, rows);
    auto x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
    auto y = ggml_mul_mat(ctx, weights, x);
    auto graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, y);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<double> times;
    if (buffer && ggml_backend_supports_op(backend, y)) {
        ggml_backend_tensor_set(weights, weight, 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
        for (int i = 0; i < 36; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) break;
            ggml_backend_synchronize(backend);
            const auto end = std::chrono::steady_clock::now();
            if (i >= 5) times.push_back(std::chrono::duration<double, std::milli>(end-begin).count());
        }
    }
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::sort(times.begin(), times.end());
    return times.size() == 31 ? times[15] : -1;
}

int main(int argc, char **argv) {
    if (argc != 6) return 1;
    std::ifstream model(argv[1], std::ios::binary);
    model.seekg(std::stoll(argv[2]));
    int type = std::stoi(argv[3]), cols = std::stoi(argv[4]), rows = std::stoi(argv[5]);
    if (type < 0 || type >= GGML_TYPE_COUNT || cols <= 0 || rows <= 0) return 1;
    size_t bytes = ggml_row_size(static_cast<ggml_type>(type), cols) * rows;
    std::vector<char> weights(bytes);
    std::vector<float> input(cols);
    if (!model.read(weights.data(), bytes) || std::fread(input.data(), sizeof(float), cols, stdin) != size_t(cols))
        return 1;
    double ms = ggml_matvec_median(type, cols, rows, weights.data(), input.data());
    if (ms <= 0) return 1;
    std::printf("%.9f\n", ms);
    return 0;
}
