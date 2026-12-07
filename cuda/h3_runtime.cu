#include "h3_common.cuh"
#include <cstring>

struct H3DeviceInfo {
    int device_id;
    int major;
    int minor;
    int sm_count;
    int pci_bus_id;
    uint64_t total_vram;
    uint64_t free_vram;
    char name[128];
};

__global__ void h3_noop_reset_kernel(uint32_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && out) {
        *out = 0x48334F4Bu; // "H3OK"
    }
}

extern "C" {

int h3_get_device_count(int* out_count) {
    H3_CUDA_CHECK(cudaGetDeviceCount(out_count));
    return 0;
}

// Find CUDA device index by PCI bus ID using ONLY cudaGetDeviceProperties:
// NEVER initializes CUDA primary contexts on non-target GPUs!
int h3_find_device_by_pci_bus(int pci_bus_id, int* out_device_id) {
    int count = 0;
    H3_CUDA_CHECK(cudaGetDeviceCount(&count));
    for (int id = 0; id < count; ++id) {
        cudaDeviceProp prop;
        H3_CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        if (prop.pciBusID == pci_bus_id) {
            *out_device_id = id;
            return 0;
        }
    }
    *out_device_id = -1;
    return -1;
}

int h3_get_device_info(int device_id, H3DeviceInfo* out_info) {
    cudaDeviceProp prop;
    H3_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    H3_CUDA_CHECK(cudaSetDevice(device_id));
    cudaError_t flag_err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (flag_err == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    }
    size_t free_mem = 0, total_mem = 0;
    H3_CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

    out_info->device_id = device_id;
    out_info->major = prop.major;
    out_info->minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    out_info->pci_bus_id = prop.pciBusID;
    out_info->total_vram = (uint64_t)total_mem;
    out_info->free_vram = (uint64_t)free_mem;
    std::memset(out_info->name, 0, sizeof(out_info->name));
    std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    return 0;
}

int h3_ctx_create(int device_id, H3Context** out_ctx) {
    H3_CUDA_CHECK(cudaSetDevice(device_id));
    // Prefer blocking sync over busy-spin on Windows WDDM; ignore if context is already active
    cudaError_t flag_err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (flag_err != cudaSuccess && flag_err != cudaErrorSetOnActiveProcess) {
        H3_CUDA_CHECK(flag_err);
    }
    if (flag_err == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    }

    auto* ctx = new H3Context();
    ctx->device_id = device_id;
    ctx->cublas_workspace_bytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB cuBLASLt workspace

    H3_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking));
    H3_CUDA_CHECK(cudaStreamCreateWithFlags(&ctx->transfer_stream, cudaStreamNonBlocking));
    H3_CUBLAS_CHECK(cublasCreate(&ctx->cublas));
    H3_CUBLAS_CHECK(cublasSetStream(ctx->cublas, ctx->compute_stream));
    H3_CUBLAS_CHECK(cublasSetMathMode(ctx->cublas, CUBLAS_DEFAULT_MATH));
    H3_CUBLAS_CHECK(cublasLtCreate(&ctx->cublas_lt));
    H3_CUDA_CHECK(cudaMalloc(&ctx->cublas_workspace, ctx->cublas_workspace_bytes));

    *out_ctx = ctx;
    return 0;
}

int h3_ctx_destroy(H3Context* ctx) {
    if (!ctx) return 0;
    int dev_id = ctx->device_id;
    (void)cudaSetDevice(dev_id);
    // Explicitly drain all GPU work before releasing handles & tearing down the WDDM context
    if (ctx->compute_stream) (void)cudaStreamSynchronize(ctx->compute_stream);
    if (ctx->transfer_stream) (void)cudaStreamSynchronize(ctx->transfer_stream);
    (void)cudaDeviceSynchronize();

    if (ctx->cublas_workspace) (void)cudaFree(ctx->cublas_workspace);
    if (ctx->cublas_lt) (void)cublasLtDestroy(ctx->cublas_lt);
    if (ctx->cublas) (void)cublasDestroy(ctx->cublas);
    if (ctx->transfer_stream) (void)cudaStreamDestroy(ctx->transfer_stream);
    if (ctx->compute_stream) (void)cudaStreamDestroy(ctx->compute_stream);
    delete ctx;

    // Cleanly reset the primary context on this device so WDDM returns to P8 / 0% idle immediately
    (void)cudaDeviceReset();
    return 0;
}

// Submit a tiny 1-thread compute kernel + sync + cudaDeviceReset() on ONLY device_id.
// Recovers Windows WDDM Blackwell GPUs stuck at 0 MiB / 100% / ~118 W after an abrupt TerminateProcess.
int h3_reset_device(int device_id) {
    H3_CUDA_CHECK(cudaSetDevice(device_id));
    cudaError_t flag_err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (flag_err == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    }
    uint32_t* d_flag = nullptr;
    H3_CUDA_CHECK(cudaMalloc(&d_flag, sizeof(uint32_t)));
    h3_noop_reset_kernel<<<1, 1>>>(d_flag);
    H3_CUDA_CHECK(cudaGetLastError());
    H3_CUDA_CHECK(cudaDeviceSynchronize());
    (void)cudaFree(d_flag);
    H3_CUDA_CHECK(cudaDeviceReset());
    return 0;
}

int h3_ctx_sync(H3Context* ctx) {
    H3_CUDA_CHECK(cudaStreamSynchronize(ctx->compute_stream));
    return 0;
}

int h3_ctx_sync_transfer(H3Context* ctx) {
    H3_CUDA_CHECK(cudaStreamSynchronize(ctx->transfer_stream));
    return 0;
}

void* h3_ctx_compute_stream(H3Context* ctx) { return (void*)ctx->compute_stream; }
void* h3_ctx_transfer_stream(H3Context* ctx) { return (void*)ctx->transfer_stream; }

int h3_cuda_malloc(void** ptr, size_t bytes) {
    H3_CUDA_CHECK(cudaMalloc(ptr, bytes));
    return 0;
}

int h3_cuda_free(void* ptr) {
    if (!ptr) return 0;
    H3_CUDA_CHECK(cudaFree(ptr));
    return 0;
}

int h3_cuda_malloc_host(void** ptr, size_t bytes) {
    H3_CUDA_CHECK(cudaMallocHost(ptr, bytes));
    return 0;
}

int h3_cuda_free_host(void* ptr) {
    if (!ptr) return 0;
    H3_CUDA_CHECK(cudaFreeHost(ptr));
    return 0;
}

int h3_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    H3_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream));
    return 0;
}

int h3_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    H3_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream));
    return 0;
}

int h3_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    H3_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream));
    return 0;
}

int h3_cuda_memset_async(void* dst, int value, size_t bytes, void* stream) {
    H3_CUDA_CHECK(cudaMemsetAsync(dst, value, bytes, (cudaStream_t)stream));
    return 0;
}

int h3_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    H3_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    *out_event = (void*)ev;
    return 0;
}

int h3_event_destroy(void* event) {
    if (!event) return 0;
    H3_CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event));
    return 0;
}

int h3_event_record(void* event, void* stream) {
    H3_CUDA_CHECK(cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream));
    return 0;
}

int h3_event_sync(void* event) {
    H3_CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event));
    return 0;
}

int h3_stream_wait_event(void* stream, void* event) {
    H3_CUDA_CHECK(cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)event, 0));
    return 0;
}

} // extern "C"
