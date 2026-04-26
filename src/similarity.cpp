#include "../include/similarity.hpp"
#include <unordered_map>
#include <cmath>
#include <stdexcept>

static std::unordered_map<int, float> to_map(const std::vector<Rating>& ratings) {
    std::unordered_map<int, float> result;

    for (const auto& r : ratings) {
        result[r.movieId] = r.rating;
    }

    return result;
}

float euclidean_distance(const std::vector<Rating>& a, const std::vector<Rating>& b) {
    auto mapB = to_map(b);
    float sum = 0.0f;
    int common = 0;

    for (const auto& r : a) {
        if (mapB.count(r.movieId)) {
            float diff = r.rating - mapB[r.movieId];
            sum += diff * diff;
            common++;
        }
    }

    if (common == 0) return 1e9f;
    return std::sqrt(sum);
}

float manhattan_distance(const std::vector<Rating>& a, const std::vector<Rating>& b) {
    auto mapB = to_map(b);
    float sum = 0.0f;
    int common = 0;

    for (const auto& r : a) {
        if (mapB.count(r.movieId)) {
            sum += std::abs(r.rating - mapB[r.movieId]);
            common++;
        }
    }

    if (common == 0) return 1e9f;
    return sum;
}

float cosine_similarity(const std::vector<Rating>& a, const std::vector<Rating>& b) {
    auto mapB = to_map(b);

    float dot = 0.0f;
    float normA = 0.0f;
    float normB = 0.0f;

    for (const auto& r : a) {
        if (mapB.count(r.movieId)) {
            float rb = mapB[r.movieId];
            dot += r.rating * rb;
            normA += r.rating * r.rating;
            normB += rb * rb;
        }
    }

    if (normA == 0 || normB == 0) return 0.0f;
    return dot / (std::sqrt(normA) * std::sqrt(normB));
}

float pearson_similarity(const std::vector<Rating>& a, const std::vector<Rating>& b) {
    auto mapB = to_map(b);

    std::vector<float> va;
    std::vector<float> vb;

    for (const auto& r : a) {
        if (mapB.count(r.movieId)) {
            va.push_back(r.rating);
            vb.push_back(mapB[r.movieId]);
        }
    }

    int n = va.size();
    if (n < 2) return 0.0f;

    float meanA = 0.0f;
    float meanB = 0.0f;

    for (int i = 0; i < n; i++) {
        meanA += va[i];
        meanB += vb[i];
    }

    meanA /= n;
    meanB /= n;

    float numerator = 0.0f;
    float denomA = 0.0f;
    float denomB = 0.0f;

    for (int i = 0; i < n; i++) {
        float da = va[i] - meanA;
        float db = vb[i] - meanB;

        numerator += da * db;
        denomA += da * da;
        denomB += db * db;
    }

    if (denomA == 0 || denomB == 0) return 0.0f;
    return numerator / (std::sqrt(denomA) * std::sqrt(denomB));
}

bool higher_is_better(const std::string& metric) {
    return metric == "cosine" || metric == "pearson";
}

float compute_similarity(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b,
    const std::string& metric
) {
    if (metric == "euclidean") return euclidean_distance(a, b);
    if (metric == "manhattan") return manhattan_distance(a, b);
    if (metric == "cosine") return cosine_similarity(a, b);
    if (metric == "pearson") return pearson_similarity(a, b);

    throw std::runtime_error("Metrica no soportada: " + metric);
}

// ═══════════════════════════════════════════════════════════════════════════
// PROPUESTA 3: Funciones de cálculo de confianza basadas en varianza
// ═══════════════════════════════════════════════════════════════════════════

ConfidenceMetrics calculate_confidence_metrics(const std::vector<Rating>& ratings) {
    if (ratings.empty()) {
        return {0.0f, 0.0f, 0.0f, 0};
    }

    // Calcular media
    float sum = 0.0f;
    for (const auto& r : ratings) {
        sum += r.rating;
    }
    float mean = sum / ratings.size();

    // Calcular varianza
    float variance_sum = 0.0f;
    for (const auto& r : ratings) {
        float diff = r.rating - mean;
        variance_sum += diff * diff;
    }
    float variance = variance_sum / ratings.size();
    float std_dev = std::sqrt(variance);

    // Calcular error estándar (SE = σ / √n)
    float standard_error = std_dev / std::sqrt(static_cast<float>(ratings.size()));

    return {
        variance,
        mean,
        standard_error,
        static_cast<int>(ratings.size())
    };
}

float calculate_variance(const std::vector<float>& values) {
    if (values.empty()) return 0.0f;

    // Calcular media
    float sum = 0.0f;
    for (float v : values) {
        sum += v;
    }
    float mean = sum / values.size();

    // Calcular varianza
    float variance_sum = 0.0f;
    for (float v : values) {
        float diff = v - mean;
        variance_sum += diff * diff;
    }

    return variance_sum / values.size();
}

int count_movies_in_common(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b
) {
    auto mapB = std::unordered_map<int, float>();
    for (const auto& r : b) {
        mapB[r.movieId] = r.rating;
    }

    int common = 0;
    for (const auto& r : a) {
        if (mapB.count(r.movieId)) {
            common++;
        }
    }

    return common;
}