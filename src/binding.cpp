#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "cuda_kernels.cuh"

namespace py = pybind11;

py::array_t<float> compute_gpu_distances(py::array_t<float> dataset, py::array_t<float> target) {
    auto buf_ds = dataset.request();
    auto buf_tg = target.request();

    int num_users = buf_ds.shape[0];
    int num_features = buf_ds.shape[1];

    // Reservar memoria en GPU
    float *d_matrix, *d_target, *d_results;
    float *h_results = new float[num_users];

    cudaMalloc(&d_matrix, num_users * num_features * sizeof(float));
    cudaMalloc(&d_target, num_features * sizeof(float));
    cudaMalloc(&d_results, num_users * sizeof(float));

    // Copiar datos Host -> Device
    cudaMemcpy(d_matrix, buf_ds.ptr, num_users * num_features * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target, buf_tg.ptr, num_features * sizeof(float), cudaMemcpyHostToDevice);

    // Ejecutar Kernel
    launch_distance_kernel(d_matrix, d_target, d_results, num_users, num_features);

    // Copiar resultados Device -> Host
    cudaMemcpy(h_results, d_results, num_users * sizeof(float), cudaMemcpyDeviceToHost);

    // Limpieza
    cudaFree(d_matrix); cudaFree(d_target); cudaFree(d_results);

    // Retornar a Python como NumPy array
    return py::array_t<float>(num_users, h_results);
}

PYBIND11_MODULE(cuda_rec_engine, m) {
    m.def("compute_distances", &compute_gpu_distances, "Calcula distancias usando CUDA");
}