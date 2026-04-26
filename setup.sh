#!/bin/bash
# Script de inicialización rápida
# Uso: ./setup.sh

echo "════════════════════════════════════════════════════════════════"
echo "SISTEMA DE RECOMENDACIÓN ESCALABLE - SETUP"
echo "════════════════════════════════════════════════════════════════"
echo ""

# Colores
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 1. Instalar dependencias Python
echo -e "${BLUE}[1/4] Instalando dependencias Python...${NC}"
python -m pip install -q -r requirements.txt pybind11
echo -e "${GREEN}✓ Dependencias instaladas${NC}\n"

# 2. Compilar proyecto CMake
echo -e "${BLUE}[2/4] Compilando proyecto C++/CUDA...${NC}"
cmake -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --parallel "$(nproc)"
cp build/cuda_rec_engine*.so python/
echo -e "${GREEN}✓ Proyecto compilado${NC}\n"

# 3. Mostrar estado
echo -e "${BLUE}[3/4] Estado de requisitos...${NC}"
python python/requirements_tracker.py
echo ""

# 4. Ver CLI
echo -e "${BLUE}[4/4] Opciones disponibles:${NC}"
echo -e "${YELLOW}Menú interactivo:${NC}   python python/cli.py"
echo -e "${YELLOW}Ejecutar demo:${NC}       python python/main.py"
echo -e "${YELLOW}Ver requisitos:${NC}      python python/requirements_tracker.py"
echo -e "${YELLOW}Ver arquitectura:${NC}    python python/cli.py architecture"
echo -e "${YELLOW}Análisis complejidad:${NC} python python/cli.py complexity"
echo ""
echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}✓ Setup completado${NC}"
echo -e "${GREEN}════════════════════════════════════════════════════════════════${NC}"
