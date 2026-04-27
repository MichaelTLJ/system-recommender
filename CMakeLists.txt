cmake_minimum_required(VERSION 3.18)
project(system-recommender LANGUAGES CXX CUDA)

# Configuración de estándares
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

# 1. Localizar dependencias
find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(pybind11 REQUIRED)


pybind11_add_module(cuda_rec_engine NO_EXTRAS
    src/binding.cpp
    src/data_loader.cpp
    src/similarity.cpp
    src/knn.cpp
    src/recommender.cpp
    src/cuda_kernel.cu
    src/similarity_kernel.cu
    src/cuda_bridge.cpp
)

# 5. Incluir la carpeta de tus headers para que IntelliSense encuentre "cuda_kernel.cuh"
target_include_directories(cuda_rec_engine PRIVATE ${PROJECT_SOURCE_DIR}/include)

target_link_libraries(cuda_rec_engine PRIVATE CUDA::cudart)

# 6. Configurar CUDA. Por defecto usa sm_89 (RTX 4050); se puede cambiar con
#    -DCMAKE_CUDA_ARCHITECTURES=<arquitectura>
set_target_properties(cuda_rec_engine PROPERTIES 
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
