#pragma once
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include "data_loader.hpp" // Ajusta la ruta a tus dependencias

// Variables Globales (o miembros de clase) para mantener la memoria GPU persistente
struct CudaEngine {
    int* d_row_ptr = nullptr;
    int* d_col_idx = nullptr;
    float* d_values = nullptr;
    std::vector<int> index_to_userId; // Para mapear indice CSR de vuelta a UserId real
    int num_users = 0;
    
    // Arrays de salida en dispositivo
    float* d_out_scores = nullptr;
    int* d_out_common = nullptr;
};

extern CudaEngine g_engine;

// Declaración de la función que compilará NVCC
void launch_similarity_kernel(
    const int* d_row_ptr, const int* d_col_idx, const float* d_values,
    const int* d_target_cols, const float* d_target_vals, int target_size,
    float* d_out_scores, int* d_out_common, int num_users, int metric_int);

// Función para inicializar la memoria en la GPU una sola vez
void init_cuda_engine(UserRatings& userRatings);