#include "cuda_bridge.hpp"
#include <cuda_runtime.h>
#include <iostream>

CudaEngine g_engine;

void init_cuda_engine(UserRatings& userRatings) {
    std::vector<int> h_row_ptr;
    std::vector<int> h_col_idx;
    std::vector<float> h_values;
    
    h_row_ptr.push_back(0);
    g_engine.num_users = userRatings.size();
    g_engine.index_to_userId.reserve(g_engine.num_users);

    for (auto& pair : userRatings) {
        int userId = pair.first;
        auto& ratings = pair.second;
        
        // CRÍTICO: Ordenar por movieId para el Two-Pointers
        std::sort(ratings.begin(), ratings.end(), [](const Rating& a, const Rating& b) {
            return a.movieId < b.movieId;
        });

        g_engine.index_to_userId.push_back(userId);

        for (const auto& r : ratings) {
            h_col_idx.push_back(r.movieId);
            h_values.push_back(r.rating);
        }
        h_row_ptr.push_back(h_col_idx.size());
    }

    // Copiar a la GPU
    cudaMalloc(&g_engine.d_row_ptr, h_row_ptr.size() * sizeof(int));
    cudaMalloc(&g_engine.d_col_idx, h_col_idx.size() * sizeof(int));
    cudaMalloc(&g_engine.d_values, h_values.size() * sizeof(float));
    
    cudaMemcpy(g_engine.d_row_ptr, h_row_ptr.data(), h_row_ptr.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(g_engine.d_col_idx, h_col_idx.data(), h_col_idx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(g_engine.d_values, h_values.data(), h_values.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Reservar memoria para resultados
    cudaMalloc(&g_engine.d_out_scores, g_engine.num_users * sizeof(float));
    cudaMalloc(&g_engine.d_out_common, g_engine.num_users * sizeof(int));
    
    std::cout << "CUDA Engine Inicializado con " << g_engine.num_users << " usuarios." << std::endl;
}