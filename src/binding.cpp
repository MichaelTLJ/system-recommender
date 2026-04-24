#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>

namespace py = pybind11;

// Declaración de la función de recommender.cpp
std::vector<float> run_cuda_recommendation(const float* h_matrix, const float* h_target, int num_users, int num_features);

py::array_t<float> compute_distances(py::array_t<float> dataset, py::array_t<float> target) {
    auto buf_ds = dataset.request();
    auto buf_tg = target.request();

    int num_users = buf_ds.shape[0];
    int num_features = buf_ds.shape[1];

    // Llamamos a nuestra lógica de C++/CUDA
    std::vector<float> result_vec = run_cuda_recommendation(
        static_cast<float*>(buf_ds.ptr), 
        static_cast<float*>(buf_tg.ptr), 
        num_users, 
        num_features
    );

    // Convertimos el std::vector de vuelta a un array de NumPy para Python
    return py::array_t<float>(num_users, result_vec.data());
}

PYBIND11_MODULE(cuda_rec_engine, m) {
    m.doc() = "Motor de recomendación acelerado por CUDA para Michael";
    m.def("compute_distances", &compute_distances, "Calcula distancias euclidianas en GPU");
}