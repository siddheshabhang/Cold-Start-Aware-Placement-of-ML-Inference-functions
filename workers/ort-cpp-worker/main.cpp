// ============================================================================
//  workers/ort-cpp-worker/main.cpp
//  Minimal native C++17 ONNX Runtime MobileNetV2 worker (zero Python overhead)
//  implementing the identical `--serve` NDJSON protocol for Item 5.
// ============================================================================
#include <onnxruntime_c_api.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static const OrtApi* g_ort = nullptr;

static void check_status(OrtStatus* status) {
    if (status != nullptr) {
        const char* msg = g_ort->GetErrorMessage(status);
        std::fprintf(stderr, "ORT error: %s\n", msg);
        g_ort->ReleaseStatus(status);
        std::exit(1);
    }
}

static std::vector<uint8_t> base64_decode(const std::string& in) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        std::memset(T, -1, sizeof(T));
        const char* alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[static_cast<unsigned char>(alpha[i])] = static_cast<int8_t>(i);
        init = true;
    }
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) {
            if (c == '=') break;
            continue;
        }
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

static bool extract_pixels_b64(const std::string& line, std::string& out_b64) {
    auto pos = line.find("\"pixels\"");
    if (pos == std::string::npos) return false;
    auto colon = line.find(':', pos);
    if (colon == std::string::npos) return false;
    auto q1 = line.find('"', colon);
    if (q1 == std::string::npos) return false;
    auto q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out_b64 = line.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

int main(int argc, char** argv) {
    bool serve_mode = false;
    int threads = 1;
    std::string model_path = "/models/mobilenetv2-int8.onnx";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serve") {
            serve_mode = true;
        } else if (arg.rfind("--threads=", 0) == 0) {
            threads = std::atoi(arg.substr(10).c_str());
        } else if (arg.rfind("--model=", 0) == 0) {
            model_path = arg.substr(8);
        }
    }

    auto t_load0 = std::chrono::steady_clock::now();
    g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!g_ort) {
        std::fprintf(stderr, "Failed to init ORT C API\n");
        return 1;
    }

    OrtEnv* env = nullptr;
    check_status(g_ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "ort-cpp-worker", &env));

    OrtSessionOptions* opts = nullptr;
    check_status(g_ort->CreateSessionOptions(&opts));
    check_status(g_ort->SetIntraOpNumThreads(opts, threads));
    check_status(g_ort->SetInterOpNumThreads(opts, 1));
    check_status(g_ort->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

    OrtSession* session = nullptr;
    check_status(g_ort->CreateSession(env, model_path.c_str(), opts, &session));

    OrtAllocator* allocator = nullptr;
    check_status(g_ort->GetAllocatorWithDefaultOptions(&allocator));
    char* input_name = nullptr;
    char* output_name = nullptr;
    check_status(g_ort->SessionGetInputName(session, 0, allocator, &input_name));
    check_status(g_ort->SessionGetOutputName(session, 0, allocator, &output_name));

    OrtMemoryInfo* mem_info = nullptr;
    check_status(g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info));

    double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_load0).count();

    if (serve_mode) {
        std::printf("{\"status\":\"ready\",\"load_ms\":%.3f}\n", load_ms);
        std::fflush(stdout);
    }

    const int64_t input_shape[4] = {1, 3, 224, 224};
    const size_t num_floats = 1 * 3 * 224 * 224;
    std::vector<float> input_tensor(num_floats, 0.5f);
    const char* input_names[] = {input_name};
    const char* output_names[] = {output_name};

    std::string line;
    std::string b64;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line.find("\"mock\":true") != std::string::npos || line.find("\"mock\": true") != std::string::npos) {
            std::fill(input_tensor.begin(), input_tensor.end(), 0.5f);
        } else if (extract_pixels_b64(line, b64)) {
            auto raw = base64_decode(b64);
            if (raw.size() != num_floats * sizeof(float)) {
                std::printf("{\"error\":\"expected 602112 bytes, got %zu\"}\n", raw.size());
                std::fflush(stdout);
                continue;
            }
            std::memcpy(input_tensor.data(), raw.data(), raw.size());
        } else {
            std::printf("{\"error\":\"missing pixels or mock\"}\n");
            std::fflush(stdout);
            continue;
        }

        auto t0 = std::chrono::steady_clock::now();
        OrtValue* in_val = nullptr;
        check_status(g_ort->CreateTensorWithDataAsOrtValue(
            mem_info, input_tensor.data(), num_floats * sizeof(float),
            input_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val));

        OrtValue* out_val = nullptr;
        check_status(g_ort->Run(session, nullptr, input_names, &in_val, 1, output_names, 1, &out_val));

        float* logits = nullptr;
        check_status(g_ort->GetTensorMutableData(out_val, reinterpret_cast<void**>(&logits)));
        double infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();

        int best_idx = 0;
        float best_val = logits[0];
        for (int i = 1; i < 1000; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_idx = i;
            }
        }

        g_ort->ReleaseValue(out_val);
        g_ort->ReleaseValue(in_val);

        std::printf("{\"class_id\":%d,\"confidence\":%.6f,\"inference_ms\":%.3f}\n",
                    best_idx, best_val, infer_ms);
        std::fflush(stdout);

        if (!serve_mode) break;
    }

    check_status(g_ort->AllocatorFree(allocator, input_name));
    check_status(g_ort->AllocatorFree(allocator, output_name));
    g_ort->ReleaseMemoryInfo(mem_info);
    g_ort->ReleaseSession(session);
    g_ort->ReleaseSessionOptions(opts);
    g_ort->ReleaseEnv(env);
    return 0;
}
