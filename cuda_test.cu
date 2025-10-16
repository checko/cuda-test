#include <stdio.h>
#include <cuda_runtime.h>

// CUDA kernel to perform vector addition on GPU
__global__ void vectorAdd(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// Helper function to check CUDA errors
#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA Error: %s:%d, %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

int main() {
    printf("=== CUDA Test Program ===\n\n");

    // Get GPU device properties
    int deviceCount;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    printf("Number of CUDA devices: %d\n\n", deviceCount);

    if (deviceCount == 0) {
        printf("No CUDA-capable device found!\n");
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("GPU Device 0: %s\n", prop.name);
    printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("  Total Global Memory: %.2f GB\n", prop.totalGlobalMem / 1024.0 / 1024.0 / 1024.0);
    printf("  Multiprocessors: %d\n", prop.multiProcessorCount);
    printf("  Max Threads per Block: %d\n", prop.maxThreadsPerBlock);
    printf("  Memory Clock Rate: %.2f GHz\n", prop.memoryClockRate / 1e6);
    printf("  Memory Bus Width: %d-bit\n", prop.memoryBusWidth);
    printf("\n");

    // Vector addition test
    int n = 10000000; // 10 million elements
    size_t bytes = n * sizeof(float);

    printf("Testing vector addition with %d elements (%.2f MB per vector)\n",
           n, bytes / 1024.0 / 1024.0);

    // Allocate host memory
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);

    // Initialize vectors
    printf("Initializing vectors on CPU...\n");
    for (int i = 0; i < n; i++) {
        h_a[i] = (float)i;
        h_b[i] = (float)i * 2.0f;
    }

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float milliseconds = 0;

    // Allocate device memory
    float *d_a, *d_b, *d_c;
    printf("Allocating %.2f MB on GPU...\n", (bytes * 3) / 1024.0 / 1024.0);
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // Copy data to device (with timing)
    printf("\nCopying data to GPU...\n");
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    printf("  Time for H2D copy: %.3f ms (Bandwidth: %.2f GB/s)\n",
           milliseconds, (bytes * 2 / 1e9) / (milliseconds / 1000.0));

    // Launch kernel (with timing)
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    printf("\nLaunching kernel with %d blocks and %d threads per block...\n",
           blocksPerGrid, threadsPerBlock);

    CUDA_CHECK(cudaEventRecord(start));
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    printf("  Kernel execution time: %.3f ms\n", milliseconds);
    printf("  Throughput: %.2f GFLOPS (%.2f GB/s memory bandwidth)\n",
           (n / 1e9) / (milliseconds / 1000.0),
           (bytes * 3 / 1e9) / (milliseconds / 1000.0));

    // Copy result back to host (with timing)
    printf("\nCopying results back to CPU...\n");
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    printf("  Time for D2H copy: %.3f ms (Bandwidth: %.2f GB/s)\n",
           milliseconds, (bytes / 1e9) / (milliseconds / 1000.0));

    // Verify results
    printf("Verifying results...\n");
    bool success = true;
    for (int i = 0; i < n; i++) {
        float expected = h_a[i] + h_b[i];
        if (fabs(h_c[i] - expected) > 1e-5) {
            printf("Error at index %d: expected %.2f, got %.2f\n", i, expected, h_c[i]);
            success = false;
            break;
        }
    }

    if (success) {
        printf("\n✓ SUCCESS! All results are correct.\n");
        printf("GPU computation completed successfully!\n");
    } else {
        printf("\n✗ FAILED! Results are incorrect.\n");
    }

    // Cleanup
    free(h_a);
    free(h_b);
    free(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    printf("\n=== Test Complete ===\n");

    return success ? 0 : 1;
}
