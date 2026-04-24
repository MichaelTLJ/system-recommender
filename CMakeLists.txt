cmake_minimum_required(VERSION 3.18)
project(system-recommender LANGUAGES CXX CUDA)

# Configuración de estándares
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 1. Localizar Python 3.14
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# 2. Configurar la ruta de pybind11 que encontraste
set(pybind11_DIR "C:/Users/Michael/AppData/Local/Python/pythoncore-3.14-64/Lib/site-packages/pybind11/share/cmake/pybind11")

# 3. Ahora el paquete se encontrará sin problemas
find_package(pybind11 REQUIRED)


pybind11_add_module(cuda_rec_engine
    src/binding.cpp
    src/recommender.cpp
    src/cuda_kernel.cu
)

# 5. Incluir la carpeta de tus headers para que IntelliSense encuentre "cuda_kernel.cuh"
target_include_directories(cuda_rec_engine PRIVATE ${PROJECT_SOURCE_DIR}/include)

# 6. Configurar arquitectura para tu RTX 4050
set_target_properties(cuda_rec_engine PROPERTIES 
    CUDA_ARCHITECTURES "89"
    CUDA_SEPARABLE_COMPILATION ON
)