#include "../include/data_loader.hpp"
#include <fstream>
#include <sstream>
#include <iostream>

std::vector<Rating> load_ratings(const std::string& path) {
    std::vector<Rating> ratings;
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("No se pudo abrir ratings.csv");
    }

    std::string line;
    std::getline(file, line); // header

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string userId, movieId, rating, timestamp;

        std::getline(ss, userId, ',');
        std::getline(ss, movieId, ',');
        std::getline(ss, rating, ',');
        std::getline(ss, timestamp, ',');

        ratings.push_back({
            std::stoi(userId),
            std::stoi(movieId),
            std::stof(rating)
        });
    }

    return ratings;
}

std::unordered_map<int, Movie> load_movies(const std::string& path) {
    std::unordered_map<int, Movie> movies;
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error("No se pudo abrir movies.csv");
    }

    std::string line;
    std::getline(file, line); // header

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string movieId, title, genres;

        std::getline(ss, movieId, ',');

        if (ss.peek() == '"') {
            ss.get();
            std::getline(ss, title, '"');
            ss.get();
        } else {
            std::getline(ss, title, ',');
        }

        std::getline(ss, genres);
        if (!genres.empty() && genres.back() == '\r') {
            genres.pop_back();
        }

        movies[std::stoi(movieId)] = {
            std::stoi(movieId),
            title,
            genres
        };
    }

    return movies;
}

UserRatings build_user_ratings(const std::vector<Rating>& ratings) {
    UserRatings userRatings;

    for (const auto& r : ratings) {
        userRatings[r.userId].push_back(r);
    }

    return userRatings;
}
