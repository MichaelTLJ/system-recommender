#include <vector>
#include <cuda_runtime.h>
#include <iostream>

// Declaración de la función que está en el archivo .cu
void launch_euclidean_kernel(const float* d_matrix, const float* d_target, float* d_results, int num_users, int num_features);

std::vector<float> run_cuda_recommendation(const float* h_matrix, const float* h_target, int num_users, int num_features) {
    float *d_matrix, *d_target, *d_results;
    std::vector<float> h_results(num_users);

    // 1. Reservar memoria en la GPU
    cudaMalloc(&d_matrix, num_users * num_features * sizeof(float));
    cudaMalloc(&d_target, num_features * sizeof(float));
    cudaMalloc(&d_results, num_users * sizeof(float));

    // 2. Copiar datos de la RAM a la VRAM (Host to Device)
    cudaMemcpy(d_matrix, h_matrix, num_users * num_features * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target, h_target, num_features * sizeof(float), cudaMemcpyHostToDevice);

    // 3. Ejecutar el cálculo en la GPU
    launch_euclidean_kernel(d_matrix, d_target, d_results, num_users, num_features);

    // 4. Traer resultados de vuelta a la RAM (Device to Host)
    cudaMemcpy(h_results.data(), d_results, num_users * sizeof(float), cudaMemcpyDeviceToHost);

    // 5. Liberar memoria de la GPU
    cudaFree(d_matrix);
    cudaFree(d_target);
    cudaFree(d_results);

    return h_results;
}