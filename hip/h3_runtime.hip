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
    H3_HIP_CHECK(hipGetDeviceCount(out_count));
    return 0;
}

int h3_find_device_by_pci_bus(int pci_bus_id, int* out_device_id) {
    int count = 0;
    H3_HIP_CHECK(hipGetDeviceCount(&count));
    for (int id = 0; id < count; ++id) {
        hipDeviceProp_t prop;
        H3_HIP_CHECK(hipGetDeviceProperties(&prop, id));
        if (prop.pciBusID == pci_bus_id) {
            *out_device_id = id;
            return 0;
        }
    }
    *out_device_id = -1;
    return -1;
}

int h3_get_device_info(int device_id, H3DeviceInfo* out_info) {
    hipDeviceProp_t prop;
    H3_HIP_CHECK(hipGetDeviceProperties(&prop, device_id));
    H3_HIP_CHECK(hipSetDevice(device_id));
    hipError_t flag_err = hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
    if (flag_err == hipErrorSetOnActiveProcess) {
        (void)hipGetLastError();
    }
    size_t free_mem = 0, total_mem = 0;
    H3_HIP_CHECK(hipMemGetInfo(&free_mem, &total_mem));

    out_info->device_id = device_id;
    out_info->major = prop.major;
    out_info->minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    out_info->pci_bus_id = prop.pciBusID;
    out_info->total_vram = (uint64_t)total_mem;
    out_info->free_vram = (uint64_t)free_mem;
    std::memset(out_info->name, 0, sizeof(out_info->name));
    if (prop.gcnArchName[0] != '\0') {
        std::snprintf(out_info->name, sizeof(out_info->name), "%s (%s)", prop.name, prop.gcnArchName);
    } else {
        std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    }
    return 0;
}

int h3_ctx_create(int device_id, H3Context** out_ctx) {
    H3_HIP_CHECK(hipSetDevice(device_id));
    hipError_t flag_err = hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
    if (flag_err != hipSuccess && flag_err != hipErrorSetOnActiveProcess) {
        H3_HIP_CHECK(flag_err);
    }
    if (flag_err == hipErrorSetOnActiveProcess) {
        (void)hipGetLastError();
    }

    hipDeviceProp_t prop;
    H3_HIP_CHECK(hipGetDeviceProperties(&prop, device_id));

    auto* ctx = new H3Context();
    ctx->device_id = device_id;
    ctx->arch_major = prop.major;
    ctx->arch_minor = prop.minor;
    ctx->cublas_workspace_bytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB scratch + 32 MiB dedicated rocBLAS workspace

    H3_HIP_CHECK(hipStreamCreateWithFlags(&ctx->compute_stream, hipStreamNonBlocking));
    H3_HIP_CHECK(hipStreamCreateWithFlags(&ctx->transfer_stream, hipStreamNonBlocking));
    H3_ROCBLAS_CHECK(rocblas_create_handle(&ctx->blas));
    H3_ROCBLAS_CHECK(rocblas_set_stream(ctx->blas, ctx->compute_stream));
    H3_ROCBLAS_CHECK(rocblas_set_pointer_mode(ctx->blas, rocblas_pointer_mode_host));
    H3_HIP_CHECK(hipMalloc(&ctx->cublas_workspace, 64ULL * 1024ULL * 1024ULL));
    void* rocblas_ws = reinterpret_cast<char*>(ctx->cublas_workspace) + ctx->cublas_workspace_bytes;
    H3_ROCBLAS_CHECK(rocblas_set_workspace(ctx->blas, rocblas_ws, 32ULL * 1024ULL * 1024ULL));

    *out_ctx = ctx;
    return 0;
}

int h3_ctx_destroy(H3Context* ctx) {
    if (!ctx) return 0;
    int dev_id = ctx->device_id;
    (void)hipSetDevice(dev_id);
    if (ctx->compute_stream) (void)hipStreamSynchronize(ctx->compute_stream);
    if (ctx->transfer_stream) (void)hipStreamSynchronize(ctx->transfer_stream);
    (void)hipDeviceSynchronize();

    if (ctx->cublas_workspace) (void)hipFree(ctx->cublas_workspace);
    if (ctx->blas) (void)rocblas_destroy_handle(ctx->blas);
    if (ctx->transfer_stream) (void)hipStreamDestroy(ctx->transfer_stream);
    if (ctx->compute_stream) (void)hipStreamDestroy(ctx->compute_stream);
    delete ctx;

    (void)hipDeviceReset();
    return 0;
}

int h3_reset_device(int device_id) {
    H3_HIP_CHECK(hipSetDevice(device_id));
    hipError_t flag_err = hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
    if (flag_err == hipErrorSetOnActiveProcess) {
        (void)hipGetLastError();
    }
    uint32_t* d_flag = nullptr;
    H3_HIP_CHECK(hipMalloc(&d_flag, sizeof(uint32_t)));
    hipLaunchKernelGGL(h3_noop_reset_kernel, dim3(1), dim3(1), 0, 0, d_flag);
    H3_HIP_CHECK(hipGetLastError());
    H3_HIP_CHECK(hipDeviceSynchronize());
    (void)hipFree(d_flag);
    H3_HIP_CHECK(hipDeviceReset());
    return 0;
}

int h3_ctx_sync(H3Context* ctx) {
    H3_HIP_CHECK(hipStreamSynchronize(ctx->compute_stream));
    return 0;
}

int h3_ctx_sync_transfer(H3Context* ctx) {
    H3_HIP_CHECK(hipStreamSynchronize(ctx->transfer_stream));
    return 0;
}

void* h3_ctx_compute_stream(H3Context* ctx) { return (void*)ctx->compute_stream; }
void* h3_ctx_transfer_stream(H3Context* ctx) { return (void*)ctx->transfer_stream; }

int h3_cuda_malloc(void** ptr, size_t bytes) {
    H3_HIP_CHECK(hipMalloc(ptr, bytes));
    return 0;
}

int h3_cuda_free(void* ptr) {
    if (!ptr) return 0;
    H3_HIP_CHECK(hipFree(ptr));
    return 0;
}

int h3_cuda_malloc_host(void** ptr, size_t bytes) {
    H3_HIP_CHECK(hipHostMalloc(ptr, bytes, hipHostMallocDefault));
    return 0;
}

int h3_cuda_free_host(void* ptr) {
    if (!ptr) return 0;
    H3_HIP_CHECK(hipHostFree(ptr));
    return 0;
}

int h3_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    H3_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, (hipStream_t)stream));
    return 0;
}

int h3_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    H3_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, (hipStream_t)stream));
    return 0;
}

int h3_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    H3_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, (hipStream_t)stream));
    return 0;
}

int h3_cuda_memset_async(void* dst, int value, size_t bytes, void* stream) {
    H3_HIP_CHECK(hipMemsetAsync(dst, value, bytes, (hipStream_t)stream));
    return 0;
}

int h3_event_create(void** out_event) {
    hipEvent_t ev = nullptr;
    H3_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    *out_event = (void*)ev;
    return 0;
}

int h3_event_destroy(void* event) {
    if (!event) return 0;
    H3_HIP_CHECK(hipEventDestroy((hipEvent_t)event));
    return 0;
}

int h3_event_record(void* event, void* stream) {
    H3_HIP_CHECK(hipEventRecord((hipEvent_t)event, (hipStream_t)stream));
    return 0;
}

int h3_event_sync(void* event) {
    H3_HIP_CHECK(hipEventSynchronize((hipEvent_t)event));
    return 0;
}

int h3_stream_wait_event(void* stream, void* event) {
    H3_HIP_CHECK(hipStreamWaitEvent((hipStream_t)stream, (hipEvent_t)event, 0));
    return 0;
}

} // extern "C"
