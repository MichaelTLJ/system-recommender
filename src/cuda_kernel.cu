#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

// Kernel para calcular Distancia Euclidiana en paralelo
__global__ void euclidean_distance_kernel(const float* d_matrix, const float* d_target, float* d_results, int num_users, int num_features) {
    int u_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (u_idx < num_users) {
        float accumulated_dist = 0.0f;
        for (int i = 0; i < num_features; ++i) {
            float diff = d_matrix[u_idx * num_features + i] - d_target[i];
            accumulated_dist += diff * diff;
        }
        d_results[u_idx] = sqrtf(accumulated_dist);
    }
}

// Función puente para lanzar el kernel desde C++
void launch_euclidean_kernel(const float* d_matrix, const float* d_target, float* d_results, int num_users, int num_features) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (num_users + threadsPerBlock - 1) / threadsPerBlock;

    euclidean_distance_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_matrix, d_target, d_results, num_users, num_features);
    
    cudaDeviceSynchronize(); // Esperar a que la GPU termine
}