#pragma once
#include "data_loader.hpp"
#include <string>

float euclidean_distance(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b
);

float manhattan_distance(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b
);

float cosine_similarity(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b
);

float pearson_similarity(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b
);

bool higher_is_better(const std::string& metric);
float compute_similarity(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b,
    const std::string& metric
);

// ═══════════════════════════════════════════════════════════
// Funciones de utilidad para cálculo de confianza (Propuesta 3)
// ═══════════════════════════════════════════════════════════

struct ConfidenceMetrics {
    float variance;        // Varianza de ratings
    float mean;            // Media de ratings
    float standardError;   // Error estándar
    int count;            // Número de muestras
};

// Calcula varianza y error estándar de un vector de ratings
ConfidenceMetrics calculate_confidence_metrics(
    const std::vector<Rating>& ratings
);

// Calcula varianza de valores flotantes (no ratings)
float calculate_variance(const std::vector<float>& values);

// Cuenta películas en común entre dos usuarios
int count_movies_in_common(
    const std::vector<Rating>& a,
    const std::vector<Rating>& b
);