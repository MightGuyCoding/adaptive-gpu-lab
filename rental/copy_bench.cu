// Directional copy benchmark for rental session A/B: H2D, D2H and D2D at 1-256 MB.
// Build: nvcc -O3 -o copy_bench copy_bench.cu
// Prints CSV: direction,bytes,us,gbps
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
    std::exit(1); } } while (0)

int main() {
    int device = 0, count = 0;
    CHECK(cudaGetDeviceCount(&count));
    if (count < 1) { std::fprintf(stderr, "no CUDA device\n"); return 1; }
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, device));
    std::fprintf(stderr, "device: %s, %d SMs, compute capability %d.%d\n", prop.name,
                 prop.multiProcessorCount, prop.major, prop.minor);
    const size_t sizes_mb[] = {1, 4, 16, 64, 256};
    const int warmup = 2, iters = 10;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    std::printf("direction,bytes,us,gbps\n");
    for (size_t mb : sizes_mb) {
        const size_t bytes = mb * 1024ULL * 1024ULL;
        void *d_a = nullptr, *d_b = nullptr, *h_pinned = nullptr;
        CHECK(cudaMalloc(&d_a, bytes));
        CHECK(cudaMalloc(&d_b, bytes));
        CHECK(cudaHostAlloc(&h_pinned, bytes, cudaHostAllocDefault));
        std::memset(h_pinned, 1, bytes);
        CHECK(cudaMemset(d_a, 1, bytes));
        CHECK(cudaMemcpy(d_b, d_a, bytes, cudaMemcpyDeviceToDevice));
        struct Case { const char* name; cudaMemcpyKind kind; void* dst; void* src; };
        Case cases[] = {
            {"H2D", cudaMemcpyHostToDevice, d_a, h_pinned},
            {"D2H", cudaMemcpyDeviceToHost, h_pinned, d_a},
            {"D2D", cudaMemcpyDeviceToDevice, d_b, d_a},
        };
        for (const Case& c : cases) {
            for (int i = 0; i < warmup; i++) CHECK(cudaMemcpy(c.dst, c.src, bytes, c.kind));
            CHECK(cudaDeviceSynchronize());
            CHECK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++) CHECK(cudaMemcpy(c.dst, c.src, bytes, c.kind));
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            const double us = ms * 1000.0 / iters;
            const double gbps = (double)bytes / (us * 1e-6) / 1e9;
            std::printf("%s,%zu,%.1f,%.2f\n", c.name, bytes, us, gbps);
        }
        CHECK(cudaFreeHost(h_pinned));
        CHECK(cudaFree(d_a));
        CHECK(cudaFree(d_b));
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return 0;
}
