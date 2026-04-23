cmake_minimum_required(VERSION 3.18)
project(RecomendadorCUDA LANGUAGES CXX CUDA)

# 1. Configuración de Estándares
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 2. Buscar dependencias (Esto quita los errores de IntelliSense)
# Busca Python y sus headers de desarrollo
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# Busca Pybind11 (debe estar instalado: pip install pybind11)
find_package(pybind11 REQUIRED)

# 3. Definir el módulo de salida (el nombre que importarás en Python)
pybind11_add_module(cuda_rec_engine
    src/binding.cpp
    src/cuda_kernels.cu
)

# 4. Incluir carpetas de headers
target_include_directories(cuda_rec_engine PRIVATE 
    ${PROJECT_SOURCE_DIR}/include
    ${Python_INCLUDE_DIRS}
)

# 5. Configurar arquitectura de tu GPU (Para tu laptop Michael)
# sm_89 es para la serie RTX 40 (como tu 4050), sm_86 para la serie 30
set_target_properties(cuda_rec_engine PROPERTIES 
    CUDA_ARCHITECTURES "89"
    CUDA_SEPARABLE_COMPILATION ON
)

# 6. Vincular librerías de CUDA
target_link_libraries(cuda_rec_engine PRIVATE cudart)