#ifndef CUDA_KERNELS_CUH
#define CUDA_KERNELS_CUH

#include <cuda_runtime.h>

// Lanza el kernel para calcular distancias en la GPU
void launch_distance_kernel(const float* d_matrix, const float* d_target, float* d_results, 
                            int num_users, int num_features);

#endif