#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

// Enum para seleccionar la métrica desde C++
enum MetricType { EUCLIDEAN = 0, MANHATTAN = 1, COSINE = 2, PEARSON = 3 };

__global__ void compute_similarity_kernel(
    const int* row_ptr,         // Punteros de inicio de cada usuario en CSR
    const int* col_idx,         // IDs de películas (ordenados)
    const float* values,        // Ratings
    const int* target_cols,     // Películas del usuario objetivo
    const float* target_vals,   // Ratings del usuario objetivo
    int target_size,            // Cuántas películas vio el objetivo
    float* out_scores,          // Similitud/Distancia calculada
    int* out_common,            // Películas en común calculadas
    int num_users,
    MetricType metric) 
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= num_users) return;

    int ptr1 = row_ptr[u];      // Inicio de películas del usuario actual
    int end1 = row_ptr[u + 1];  // Fin de películas del usuario actual
    int ptr2 = 0;               // Inicio del usuario objetivo

    int common = 0;

    // Acumuladores según la métrica
    float sum_diff_sq = 0.0f;     // Para Euclidean
    float sum_abs_diff = 0.0f;    // Para Manhattan
    float dot = 0.0f, normA = 0.0f, normB = 0.0f; // Para Cosine
    float sum_x = 0.0f, sum_y = 0.0f, sum_x2 = 0.0f, sum_y2 = 0.0f, sum_xy = 0.0f; // Para Pearson

    // Algoritmo Two-Pointers (Intersección de arrays ordenados)
    while (ptr1 < end1 && ptr2 < target_size) {
        int m1 = col_idx[ptr1];
        int m2 = target_cols[ptr2];

        if (m1 == m2) {
            float r1 = values[ptr1];
            float r2 = target_vals[ptr2];
            common++;

            if (metric == EUCLIDEAN) {
                float diff = r1 - r2;
                sum_diff_sq += diff * diff;
            } 
            else if (metric == MANHATTAN) {
                sum_abs_diff += fabsf(r1 - r2);
            } 
            else if (metric == COSINE) {
                dot += r1 * r2;
                normA += r1 * r1;
                normB += r2 * r2;
            } 
            else if (metric == PEARSON) {
                sum_x += r1;
                sum_y += r2;
                sum_x2 += r1 * r1;
                sum_y2 += r2 * r2;
                sum_xy += r1 * r2;
            }
            ptr1++; ptr2++;
        } 
        else if (m1 < m2) { ptr1++; } 
        else { ptr2++; }
    }

    out_common[u] = common;

    // Calcular el resultado final según la métrica
    if (metric == EUCLIDEAN) {
        out_scores[u] = (common == 0) ? 1e9f : sqrtf(sum_diff_sq);
    } 
    else if (metric == MANHATTAN) {
        out_scores[u] = (common == 0) ? 1e9f : sum_abs_diff;
    } 
    else if (metric == COSINE) {
        if (normA == 0.0f || normB == 0.0f || common == 0) out_scores[u] = 0.0f;
        else out_scores[u] = dot / (sqrtf(normA) * sqrtf(normB));
    } 
    else if (metric == PEARSON) {
        if (common < 2) {
            out_scores[u] = 0.0f;
        } else {
            float n = (float)common;
            float num = n * sum_xy - (sum_x * sum_y);
            float denA = n * sum_x2 - (sum_x * sum_x);
            float denB = n * sum_y2 - (sum_y * sum_y);
            if (denA <= 0.0f || denB <= 0.0f) out_scores[u] = 0.0f;
            else out_scores[u] = num / (sqrtf(denA) * sqrtf(denB));
        }
    }
}

// Función puente que llamaremos desde C++
void launch_similarity_kernel(
    const int* d_row_ptr, const int* d_col_idx, const float* d_values,
    const int* d_target_cols, const float* d_target_vals, int target_size,
    float* d_out_scores, int* d_out_common, int num_users, int metric_int) 
{
    int threads = 256;
    int blocks = (num_users + threads - 1) / threads;
    
    MetricType metric = static_cast<MetricType>(metric_int);

    compute_similarity_kernel<<<blocks, threads>>>(
        d_row_ptr, d_col_idx, d_values, 
        d_target_cols, d_target_vals, target_size, 
        d_out_scores, d_out_common, num_users, metric
    );
    cudaDeviceSynchronize();
}