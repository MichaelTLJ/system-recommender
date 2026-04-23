#include "../include/cuda_kernel.cuh"
#include <device_launch_parameters.h>
#include <cmath>

__global__ void euclidean_kernel(const float* d_matrix, const float* d_target, float* d_results, 
                                  int num_users, int num_features) {
    int user_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (user_idx < num_users) {
        float sum = 0.0f;
        for (int j = 0; j < num_features; ++j) {
            float diff = d_matrix[user_idx * num_features + j] - d_target[j];
            sum += diff * diff;
        }
        d_results[user_idx] = sqrtf(sum);
    }
}

void launch_distance_kernel(const float* d_matrix, const float* d_target, float* d_results, 
                            int num_users, int num_features) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_users + threadsPerBlock - 1) / threadsPerBlock;

    euclidean_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_matrix, d_target, d_results, num_users, num_features);
    
    // Sincronizar para asegurar que el cálculo terminó
    cudaDeviceSynchronize();
}