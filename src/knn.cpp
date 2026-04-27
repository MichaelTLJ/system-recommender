
#include "../include/knn.hpp"
#include "../include/similarity.hpp"
#include "cuda_bridge.hpp" // Incluimos el puente CUDA
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cuda_runtime.h>
#include <iostream>


namespace {
constexpr int kMinReliableCommon = 5;

float calculate_confidence_factor(int moviesCommon) {
    constexpr float lambda = 5.0f;         // Suavizado: evita confiar demasiado con pocas coincidencias.
    constexpr float minConfidence = 0.05f; // Evita división por cero y castigos infinitos.

    if (moviesCommon <= 0) {
        return minConfidence;
    }

    float common = static_cast<float>(moviesCommon);
    return std::max(minConfidence, common / (common + lambda));
}

float calculate_adjusted_score(
    float score,
    float confidenceFactor,
    bool higherIsBetter,
    int moviesCommon
) {
    constexpr float sparsePenaltyScale = 0.25f;

    float sparsePenalty = 0.0f;
    if (moviesCommon < kMinReliableCommon) {
        sparsePenalty = static_cast<float>(kMinReliableCommon - moviesCommon) * sparsePenaltyScale;
    }

    if (higherIsBetter) {
        constexpr float similarityPenaltyScale = 0.10f;
        float evidencePenalty = ((1.0f - confidenceFactor) * similarityPenaltyScale)
            + (sparsePenalty * 0.20f);

        return score >= 0.0f
            ? (score * confidenceFactor) - evidencePenalty
            : (score / confidenceFactor) - evidencePenalty;
    }

    constexpr float distancePenaltyScale = 2.0f;
    float evidencePenalty = ((1.0f - confidenceFactor) * distancePenaltyScale)
        + sparsePenalty;

    return (score / confidenceFactor) + evidencePenalty;
}
}


std::vector<Neighbor> find_knn(
    const UserRatings& userRatings,
    int targetUserId,
    int k,
    const std::string& metric
) {
    if (!userRatings.count(targetUserId)) {
        throw std::runtime_error("Usuario objetivo no existe");
    }

    // El vector ya fue ordenado en init_cuda_engine
    const auto& targetRatings = userRatings.at(targetUserId);
    int target_size = targetRatings.size();

    

    // 1. Preparar datos del target para la GPU
    std::vector<Rating> sortedTarget = targetRatings;
    std::sort(sortedTarget.begin(), sortedTarget.end(), [](const Rating& a, const Rating& b) {
        return a.movieId < b.movieId;
    });

    // 1. Preparar datos del target para la GPU
    std::vector<int> target_cols(target_size);
    std::vector<float> target_vals(target_size);
    
    for (int i = 0; i < target_size; ++i) {
        target_cols[i] = sortedTarget[i].movieId; // <--- Ojo, usamos sortedTarget
        target_vals[i] = sortedTarget[i].rating;  // <--- Ojo, usamos sortedTarget
    }

    int *d_target_cols;
    float *d_target_vals;
    cudaMalloc(&d_target_cols, target_size * sizeof(int));
    cudaMalloc(&d_target_vals, target_size * sizeof(float));
    
    cudaMemcpy(d_target_cols, target_cols.data(), target_size * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target_vals, target_vals.data(), target_size * sizeof(float), cudaMemcpyHostToDevice);

    // 2. Mapear métrica
    int metric_int = 0; // Euclidean
    if (metric == "manhattan") metric_int = 1;
    else if (metric == "cosine") metric_int = 2;
    else if (metric == "pearson") metric_int = 3;

    // 3. ¡LANZAR KERNEL CUDA! Esto procesa a todos los usuarios en milisegundos
    launch_similarity_kernel(
        g_engine.d_row_ptr, g_engine.d_col_idx, g_engine.d_values,
        d_target_cols, d_target_vals, target_size,
        g_engine.d_out_scores, g_engine.d_out_common, g_engine.num_users, metric_int
    );

    // 1. Preguntarle a la GPU si el kernel explotó
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cout << "\n [ERROR CRÍTICO CUDA]: " << cudaGetErrorString(err) << std::endl;
    }
    // 4. Traer resultados a la CPU
    std::vector<float> h_scores(g_engine.num_users);
    std::vector<int> h_common(g_engine.num_users);
    cudaMemcpy(h_scores.data(), g_engine.d_out_scores, g_engine.num_users * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_common.data(), g_engine.d_out_common, g_engine.num_users * sizeof(int), cudaMemcpyDeviceToHost);

    // Liberar memoria temporal del target
    cudaFree(d_target_cols);
    cudaFree(d_target_vals);

    // 5. Construir los vecinos con la lógica original de confianza
    std::vector<Neighbor> neighbors;
    bool reverse = higher_is_better(metric);

    for (int i = 0; i < g_engine.num_users; ++i) {
        int otherUserId = g_engine.index_to_userId[i];
        if (otherUserId == targetUserId) continue;

        int moviesCommon = h_common[i];
        if (moviesCommon < kMinReliableCommon) continue;

        float score = h_scores[i];
        
        // Mantienes tu misma lógica de penalizaciones intacta
        const auto& otherRatings = userRatings.at(otherUserId);
        auto metrics = calculate_confidence_metrics(otherRatings);
        float confidence_factor = calculate_confidence_factor(moviesCommon);
        float adjusted_score = calculate_adjusted_score(score, confidence_factor, reverse, moviesCommon);

        neighbors.push_back({
            otherUserId, score, adjusted_score,
            metrics.variance, metrics.standardError,
            moviesCommon, adjusted_score
        });
    }

    // El resto de la función (el std::sort gigante) se mantiene EXACTAMENTE IGUAL.
    std::sort(neighbors.begin(), neighbors.end(),
        [reverse](const Neighbor& a, const Neighbor& b) {
            // ... (Copia tu lógica de desempate aquí, no cambia nada)
            float adjustedDiff = reverse ? (a.adjustedScore - b.adjustedScore) : (b.adjustedScore - a.adjustedScore);
            if (std::abs(adjustedDiff) > 0.01f) { 
                return (reverse && a.adjustedScore > b.adjustedScore) || (!reverse && a.adjustedScore < b.adjustedScore);
            }
            if (a.moviesInCommon != b.moviesInCommon) return a.moviesInCommon > b.moviesInCommon;
            float rawDiff = reverse ? (a.score - b.score) : (b.score - a.score);
            if (std::abs(rawDiff) > 0.01f) {
                return (reverse && a.score > b.score) || (!reverse && a.score < b.score);
            }
            if (std::abs(a.variance - b.variance) > 0.01f) return a.variance < b.variance;
            if (std::abs(a.standardError - b.standardError) > 0.01f) return a.standardError < b.standardError;
            return a.userId < b.userId;
        }
    );

    if ((int)neighbors.size() > k) neighbors.resize(k);
    return neighbors;
}