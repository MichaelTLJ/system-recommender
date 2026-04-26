#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <utility>

struct Rating {
    int userId;
    int movieId;
    float rating;

    Rating() = default;
    Rating(int userId, int movieId, float rating)
        : userId(userId), movieId(movieId), rating(rating) {}
};

struct Movie {
    int movieId;
    std::string title;
    std::string genres;

    Movie() = default;
    Movie(int movieId, std::string title, std::string genres)
        : movieId(movieId), title(std::move(title)), genres(std::move(genres)) {}
};

using UserRatings = std::unordered_map<int, std::vector<Rating>>;

std::vector<Rating> load_ratings(const std::string& path);
std::unordered_map<int, Movie> load_movies(const std::string& path);
UserRatings build_user_ratings(const std::vector<Rating>& ratings);
