#include "../include/recommender.hpp"
#include <unordered_set>
#include <algorithm>
#include <stdexcept>
#include <cmath>

std::vector<Recommendation> recommend_movies(
    const UserRatings& userRatings,
    const std::unordered_map<int, Movie>& movies,
    int targetUserId,
    int k,
    int topN,
    float threshold,
    const std::string& metric
) {
    if (!userRatings.count(targetUserId)) {
        throw std::runtime_error("Usuario objetivo no existe");
    }

    auto neighbors = find_knn(userRatings, targetUserId, k, metric);

    std::unordered_set<int> watched;

    for (const auto& r : userRatings.at(targetUserId)) {
        watched.insert(r.movieId);
    }

    std::unordered_map<int, std::vector<float>> candidates;

    for (const auto& neighbor : neighbors) {
        const auto& neighborRatings = userRatings.at(neighbor.userId);

        for (const auto& r : neighborRatings) {
            if (!watched.count(r.movieId) && r.rating > threshold) {
                candidates[r.movieId].push_back(r.rating);
            }
        }
    }

    std::vector<Recommendation> recommendations;

    for (const auto& pair : candidates) {
        int movieId = pair.first;
        const auto& ratings = pair.second;

        if (!movies.count(movieId)) continue;

        // PROPUESTA 3: Calcular estadísticas de predicción
        float sum = 0.0f;
        for (float r : ratings) {
            sum += r;
        }
        float predicted = sum / ratings.size();

        // Calcular varianza de los votos
        float variance = 0.0f;
        for (float r : ratings) {
            float diff = r - predicted;
            variance += diff * diff;
        }
        variance /= ratings.size();
        float std_dev = std::sqrt(variance);

        // Calcular error estándar (SE = σ / √n)
        float standard_error = std_dev / std::sqrt(static_cast<float>(ratings.size()));

        // Score de confianza ponderado (Bayesiano)
        float lambda = 2.0f;  // Pseudo-count para películas
        float confidence_factor = ratings.size() / (ratings.size() + lambda);
        float confidence_score = predicted * confidence_factor;

        const auto& movie = movies.at(movieId);

        recommendations.push_back({
            movieId,
            movie.title,
            movie.genres,
            predicted,
            static_cast<int>(ratings.size()),
            variance,
            standard_error,
            confidence_score
        });
    }

    // PROPUESTA 3: Ordenamiento jerárquico de 3 niveles
    std::sort(recommendations.begin(), recommendations.end(),
        [](const Recommendation& a, const Recommendation& b) {
            // NIVEL 1: Comparar score de confianza (Suavizado Bayesiano)
            if (std::abs(a.confidenceScore - b.confidenceScore) > 0.01f) {
                return a.confidenceScore > b.confidenceScore;
            }

            // NIVEL 2: Desempate por número de votos (mayor = más consenso)
            if (a.neighborVotes != b.neighborVotes) {
                return a.neighborVotes > b.neighborVotes;
            }

            // NIVEL 3: Desempate por varianza (menor = más consistente)
            // Menor varianza indica predicción más confiable
            if (std::abs(a.variance - b.variance) > 0.01f) {
                return a.variance < b.variance;
            }

            // NIVEL 4: Si todo igual, usar error estándar (menor es mejor)
            return a.standardError < b.standardError;
        }
    );

    if ((int)recommendations.size() > topN) {
        recommendations.resize(topN);
    }

    return recommendations;
}