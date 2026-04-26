#pragma once
#include "data_loader.hpp"
#include "knn.hpp"
#include <string>
#include <vector>
#include <unordered_map>

struct Recommendation {
    int movieId;
    std::string title;
    std::string genres;
    float predictedRating;    // Predicción bruta (promedio)
    int neighborVotes;        // Número de votos
    float variance;           // Varianza de los votos
    float standardError;      // Error estándar de predicción
    float confidenceScore;    // Score ajustado por confianza
};

std::vector<Recommendation> recommend_movies(
    const UserRatings& userRatings,
    const std::unordered_map<int, Movie>& movies,
    int targetUserId,
    int k,
    int topN,
    float threshold,
    const std::string& metric
);