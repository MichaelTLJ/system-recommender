#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "../include/data_loader.hpp"
#include "../include/recommender.hpp"
#include "../include/knn.hpp"
#include "../include/cuda_bridge.hpp"

namespace py = pybind11;

PYBIND11_MODULE(cuda_rec_engine, m) {
    py::class_<Rating>(m, "Rating")
        .def(py::init<int, int, float>())
        .def_readonly("userId", &Rating::userId)
        .def_readonly("movieId", &Rating::movieId)
        .def_readonly("rating", &Rating::rating);

    py::class_<Movie>(m, "Movie")
        .def(py::init<int, std::string, std::string>())
        .def_readonly("movieId", &Movie::movieId)
        .def_readonly("title", &Movie::title)
        .def_readonly("genres", &Movie::genres);

    py::class_<Recommendation>(m, "Recommendation")
        .def_readonly("movieId", &Recommendation::movieId)
        .def_readonly("title", &Recommendation::title)
        .def_readonly("genres", &Recommendation::genres)
        .def_readonly("predictedRating", &Recommendation::predictedRating)
        .def_readonly("neighborVotes", &Recommendation::neighborVotes)
        .def_readonly("variance", &Recommendation::variance)
        .def_readonly("standardError", &Recommendation::standardError)
        .def_readonly("confidenceScore", &Recommendation::confidenceScore);

    py::class_<Neighbor>(m, "Neighbor")
        .def_readonly("userId", &Neighbor::userId)
        .def_readonly("score", &Neighbor::score)
        .def_readonly("adjustedScore", &Neighbor::adjustedScore)
        .def_readonly("variance", &Neighbor::variance)
        .def_readonly("standardError", &Neighbor::standardError)
        .def_readonly("moviesInCommon", &Neighbor::moviesInCommon)
        .def_readonly("confidenceScore", &Neighbor::confidenceScore);

    m.def("load_ratings", &load_ratings);
    m.def("load_movies", &load_movies);
    m.def("build_user_ratings", &build_user_ratings);
    m.def("init_cuda_engine", &init_cuda_engine, "Carga los ratings a la VRAM");
    m.def("find_knn", &find_knn);
    m.def("recommend_movies", &recommend_movies);
}
