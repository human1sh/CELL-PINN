// CELL-PINN C++17 ONNX Runtime Inference & Latency Benchmark Wrapper
// Runs FP32 or INT8 exported CELL-PINN ONNX models with zero Python overhead.

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t kNumFeatures = 7;

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = (p / 100.0) * static_cast<double>(vals.size() - 1);
    const auto lo = static_cast<size_t>(std::floor(idx));
    const auto hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::vector<float> make_nasa_battery_batch(int64_t batch_size) {
    // 7 strictly causal features:
    // [cycle, t_amb_c, i_dis_a, c0_ah, t_rise_init, v_mean_init, soh_slope_init]
    std::vector<float> x(static_cast<size_t>(batch_size * kNumFeatures));
    for (int64_t i = 0; i < batch_size; ++i) {
        const size_t base = static_cast<size_t>(i * kNumFeatures);
        x[base + 0] = 20.0f + static_cast<float>(i % 150);  // cycle
        x[base + 1] = 24.0f;                                // t_amb_c
        x[base + 2] = 2.01f;                                // i_dis_a
        x[base + 3] = 1.856f;                               // c0_ah
        x[base + 4] = 9.8f;                                 // t_rise_init
        x[base + 5] = 3.52f;                                // v_mean_init
        x[base + 6] = -0.11f;                               // soh_slope_init
    }
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.onnx> [batch_size=256] [warmup=15] [runs=100] [threads=4]\n";
        return 1;
    }

    const std::string model_path = argv[1];
    const int64_t batch_size = (argc >= 3) ? std::stoll(argv[2]) : 256;
    const int warmup_runs = (argc >= 4) ? std::stoi(argv[3]) : 15;
    const int bench_runs = (argc >= 5) ? std::stoi(argv[4]) : 100;
    const int intra_threads = (argc >= 6) ? std::stoi(argv[5]) : 4;

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "cell_pinn_cpp");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(intra_threads);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        Ort::Session session(env, model_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name_alloc = session.GetInputNameAllocated(0, allocator);
        auto out_name_alloc = session.GetOutputNameAllocated(0, allocator);
        const char* input_names[] = {in_name_alloc.get()};
        const char* output_names[] = {out_name_alloc.get()};

        std::vector<float> input_data = make_nasa_battery_batch(batch_size);
        const std::vector<int64_t> input_shape = {batch_size, kNumFeatures};
        auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_data.data(), input_data.size(), input_shape.data(), input_shape.size());

        // Warmup
        for (int i = 0; i < warmup_runs; ++i) {
            auto outputs = session.Run(
                Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
            (void)outputs;
        }

        // Timed benchmark
        std::vector<double> latencies_ms;
        latencies_ms.reserve(static_cast<size_t>(bench_runs));
        float sample_soh_early = 0.0f;
        float sample_soh_late = 0.0f;

        for (int i = 0; i < bench_runs; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            auto outputs = session.Run(
                Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            latencies_ms.push_back(ms);

            if (i == bench_runs - 1) {
                const float* out_ptr = outputs[0].GetTensorData<float>();
                sample_soh_early = out_ptr[0];
                sample_soh_late = out_ptr[std::min<int64_t>(batch_size - 1, 100)];
            }
        }

        const double p50_ms = percentile(latencies_ms, 50.0);
        const double p95_ms = percentile(latencies_ms, 95.0);
        const double throughput = static_cast<double>(batch_size) / (p50_ms / 1000.0);

        std::cout << std::fixed << std::setprecision(4)
                  << "{\n"
                  << "  \"model\": \"" << model_path << "\",\n"
                  << "  \"batch_size\": " << batch_size << ",\n"
                  << "  \"warmup_runs\": " << warmup_runs << ",\n"
                  << "  \"benchmark_runs\": " << bench_runs << ",\n"
                  << "  \"intra_op_threads\": " << intra_threads << ",\n"
                  << "  \"p50_ms\": " << p50_ms << ",\n"
                  << "  \"p95_ms\": " << p95_ms << ",\n"
                  << "  \"throughput_samples_per_sec\": " << std::setprecision(1) << throughput << ",\n"
                  << "  \"sample_soh_cycle20\": " << std::setprecision(4) << sample_soh_early << ",\n"
                  << "  \"sample_soh_cycle120\": " << sample_soh_late << "\n"
                  << "}\n";
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 3;
    }
    return 0;
}
