#pragma once
#include "data_loader.hpp"
#include <vector>
#include <string>

struct Neighbor {
    int userId;
    float score;              // Similitud bruta
    float adjustedScore;      // Score ajustado por confianza
    float variance;           // Varianza de ratings
    float standardError;      // Error estándar para desempate
    int moviesInCommon;       // Películas comunes con target
    float confidenceScore;    // Alias de adjustedScore para compatibilidad
};

std::vector<Neighbor> find_knn(
    const UserRatings& userRatings,
    int targetUserId,
    int k,
    const std::string& metric
);
