#include "../include/knn.hpp"
#include "../include/similarity.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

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

    const auto& targetRatings = userRatings.at(targetUserId);

    std::vector<Neighbor> neighbors;

    // Paso 1: Calcular similitud bruta y métricas de confianza para cada usuario
    for (const auto& pair : userRatings) {
        int otherUserId = pair.first;

        if (otherUserId == targetUserId) continue;

        const auto& otherRatings = pair.second;

        int moviesCommon = count_movies_in_common(targetRatings, otherRatings);
        if (moviesCommon < kMinReliableCommon) {
            continue;
        }

        // Similitud bruta
        float score = compute_similarity(targetRatings, otherRatings, metric);

        // Métricas de confianza
        auto metrics = calculate_confidence_metrics(otherRatings);

        // PROPUESTA 3: Score ajustado por confianza ponderado por:
        // 1. Número de películas en común
        // 2. Varianza (consistencia)
        // 3. Error estándar
        bool reverse = higher_is_better(metric);
        float confidence_factor = calculate_confidence_factor(moviesCommon);
        float adjusted_score = calculate_adjusted_score(
            score,
            confidence_factor,
            reverse,
            moviesCommon
        );

        neighbors.push_back({
            otherUserId,
            score,
            adjusted_score,
            metrics.variance,
            metrics.standardError,
            moviesCommon,
            adjusted_score
        });
    }

    // Paso 2: Ordenar usando el score ajustado por confianza
    bool reverse = higher_is_better(metric);

    std::sort(neighbors.begin(), neighbors.end(),
        [reverse](const Neighbor& a, const Neighbor& b) {
            // NIVEL 1: Comparar score ajustado
            float adjustedDiff = reverse
                ? (a.adjustedScore - b.adjustedScore)
                : (b.adjustedScore - a.adjustedScore);
            
            if (std::abs(adjustedDiff) > 0.01f) {  // Umbral de empate
                return (reverse && a.adjustedScore > b.adjustedScore)
                    || (!reverse && a.adjustedScore < b.adjustedScore);
            }

            // NIVEL 2: Desempate por confianza (películas en común)
            // Mayor número de películas en común es mejor
            if (a.moviesInCommon != b.moviesInCommon) {
                return a.moviesInCommon > b.moviesInCommon;
            }

            // NIVEL 3: Desempate por score bruto
            float rawDiff = reverse ? (a.score - b.score) : (b.score - a.score);
            if (std::abs(rawDiff) > 0.01f) {
                return (reverse && a.score > b.score) || (!reverse && a.score < b.score);
            }

            // NIVEL 4: Desempate por varianza (menor varianza es mejor = más consistente)
            if (std::abs(a.variance - b.variance) > 0.01f) {
                return a.variance < b.variance;
            }

            // NIVEL 5: Desempate por error estándar (menor es mejor)
            if (std::abs(a.standardError - b.standardError) > 0.01f) {
                return a.standardError < b.standardError;
            }

            // NIVEL 6: Desempate determinístico
            return a.userId < b.userId;
        }
    );

    if ((int)neighbors.size() > k) {
        neighbors.resize(k);
    }

    return neighbors;
}
