#pragma once

#include <vector>

void launch_euclidean_kernel(
    const float* d_matrix,
    const float* d_target,
    float* d_results,
    int num_users,
    int num_features
);

std::vector<float> run_cuda_recommendation(
    const float* h_matrix,
    const float* h_target,
    int num_users,
    int num_features
);
