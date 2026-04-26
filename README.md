# Sistema de Recomendacion Escalable

Sistema de recomendacion basado en filtrado colaborativo usuario-usuario. El proyecto usa C++ para la logica principal, pybind11 para exponerla a Python, CUDA como base de aceleracion, y Python para ejecutar el flujo, influencers, CLI y benchmarking.

El dataset usado debe tener el formato de MovieLens:

- `data/ratings.csv`: `userId,movieId,rating,timestamp`
- `data/movies.csv`: `movieId,title,genres`

Fuente recomendada: https://grouplens.org/datasets/movielens/

Aunque el dataset habla de peliculas, la misma arquitectura sirve para musica: `movieId` representa el item, `title` el nombre de la cancion/pelicula y `genres` el genero/categoria.

## Estado

El flujo principal cubre los 6 puntos de la pauta:

1. Calcula distancia/similitud entre un usuario objetivo `U` y otros usuarios `X`.
2. Determina los usuarios K-NN mas cercanos.
3. Extrae items que `U` no ha consumido.
4. Aplica umbral de gusto `n > 3`.
5. Recomienda items y predice puntaje.
6. Crea un influencer como nuevo usuario, recomienda producto nuevo/existente y aplica influencia al ranking.

## Estructura

```text
.
├── CMakeLists.txt
├── include/
│   ├── data_loader.hpp        # Rating, Movie, UserRatings
│   ├── similarity.hpp         # metricas de similitud/distancia
│   ├── knn.hpp                # struct Neighbor y find_knn
│   ├── recommender.hpp        # struct Recommendation y recommend_movies
│   └── cuda_kernel.cuh        # prototipos CUDA
├── src/
│   ├── data_loader.cpp        # carga CSV y estructura dispersa
│   ├── similarity.cpp         # euclidean, manhattan, cosine, pearson
│   ├── knn.cpp                # K-NN, desempates y adjustedScore
│   ├── recommender.cpp        # filtrado, umbral, prediccion y top-N
│   ├── binding.cpp            # API Python con pybind11
│   └── cuda_kernel.cu         # kernel CUDA base
├── python/
│   ├── main.py                # ejecuta todo el flujo
│   ├── influencers.py         # influencer, productos y boost
│   ├── benchmarking.py        # tiempo, memoria, complejidad
│   ├── requirements_tracker.py# estado de requisitos
│   └── cli.py                 # interfaz didactica en consola
├── requirements.txt
└── setup.sh                   # setup rapido para Ubuntu/Linux
```

## Instalacion En Ubuntu

Requisitos:

- Python 3.10+ recomendado 3.12.
- CMake 3.18+.
- Compilador C++ con soporte C++17.
- NVIDIA CUDA Toolkit instalado y visible en `PATH`.
- `pybind11`.

Instalacion manual:

```bash
cd /ruta/al/system-recommender

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pybind11

cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"

cmake --build build --parallel "$(nproc)"
cp build/cuda_rec_engine*.so python/

cd python
python main.py
```

Tambien puedes usar:

```bash
chmod +x setup.sh
./setup.sh
```

## Instalacion En Windows

Requisitos:

- Python 3.10+ recomendado 3.12.
- CMake.
- Visual Studio 2022 o Build Tools con componente C++.
- NVIDIA CUDA Toolkit compatible con tu GPU.
- PowerShell.

Instalacion manual en PowerShell:

```powershell
cd C:\ruta\al\system-recommender

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt pybind11

$pybind = python -m pybind11 --cmakedir
cmake -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$pybind"
cmake --build build --config Release --parallel

copy build\Release\cuda_rec_engine*.pyd python\
cd python
python main.py
```

Si usas Ninja en Windows, el `.pyd` puede quedar directamente en `build\`:

```powershell
copy build\cuda_rec_engine*.pyd python\
```

## Arquitectura De Datos

El sistema evita una matriz densa usuario-item. En vez de guardar todas las combinaciones posibles, guarda solo los ratings existentes:

```cpp
using UserRatings = std::unordered_map<int, std::vector<Rating>>;
```

Ejemplo:

```text
UserRatings
├── userId 1 -> [(movieId 1, 4.0), (movieId 50, 5.0)]
├── userId 2 -> [(movieId 3, 3.5)]
└── userId N -> [...]
```

Esto resuelve la esparsidad:

- Una matriz densa guarda tambien los vacios.
- La estructura dispersa guarda solo datos reales.
- La memoria crece con el numero de ratings, no con `usuarios * peliculas`.

Ejemplo estimado:

```text
1,000,000 usuarios * 50,000 peliculas * 4 bytes = 200 TB en matriz densa
1,000,000 usuarios * 200 ratings promedio * 32 bytes ≈ 6.4 GB en estructura dispersa
```

## Implementacion Por Punto

### 1. Distancia De U A X

Archivo principal: `src/similarity.cpp`.

El sistema compara al usuario objetivo `U` con cada usuario `X` usando solo items en comun.

Metricas implementadas:

- Euclidiana: `euclidean_distance`
- Manhattan: `manhattan_distance`
- Similitud del coseno: `cosine_similarity`
- Coeficiente de Pearson: `pearson_similarity`

Regla de orden:

```text
euclidean/manhattan: menor distancia es mejor
cosine/pearson: mayor similitud es mejor
```

### 2. Usuario K-NN Mas Cercano

Archivo principal: `src/knn.cpp`.

`find_knn`:

1. Recorre todos los usuarios.
2. Descarta al usuario objetivo.
3. Exige minimo `5` items en comun.
4. Calcula el score bruto.
5. Calcula `adjustedScore` con factor de confianza.
6. Ordena y devuelve los `k` mejores.

Problema resuelto: si un usuario coincide en solo 1 item y tiene distancia 0, ya no gana automaticamente. Se exige evidencia minima y se penaliza poca cobertura.

### 3. Extraer Items Que U No Escucha/Ve

Archivo principal: `src/recommender.cpp`.

El sistema crea un `unordered_set` con todos los items ya consumidos por `U`:

```cpp
watched.insert(r.movieId);
```

Luego revisa los items de los vecinos y acepta solo los que `U` no tiene:

```cpp
if (!watched.count(r.movieId) && r.rating > threshold)
```

### 4. Umbral De Gusto `n > 3`

Archivo principal: `src/recommender.cpp`.

El umbral se pasa como parametro:

```cpp
float threshold
```

En `main.py` se usa:

```python
threshold = 3.0
```

Por tanto, el sistema recomienda solo items con:

```text
rating > 3.0
```

### 5. Recomendar Y Predecir Puntaje

Archivo principal: `src/recommender.cpp`.

Para cada item candidato:

1. Junta los ratings dados por los vecinos.
2. Predice el puntaje como promedio.
3. Calcula varianza.
4. Calcula error estandar.
5. Calcula `confidenceScore`.
6. Ordena por:

```text
predictedRating desc
neighborVotes desc
variance asc
standardError asc
```

Esto responde al problema de empates: si varios items tienen el mismo puntaje, se prefiere el que tiene mas votos, menor varianza y menor error estandar.

### 6. Influencer Como Nuevo Usuario

Archivo principal: `python/influencers.py`.

Un influencer modela el efecto:

```text
"lo consumo porque el influencer lo recomienda o lo tiene"
```

El influencer tiene:

```python
userId
username
influenceScore
followerCount
specialties
syntheticRatings
```

Creacion:

1. Se genera un `userId` nuevo desde `1000`.
2. Se recorren los items del catalogo.
3. Si el item pertenece a sus especialidades, recibe rating alto.
4. Si no pertenece, recibe rating aleatorio.
5. Se agrega al `UserRatings` como usuario sintetico.

La funcion clave es:

```python
add_influencer_to_user_ratings(...)
```

#### 6.1 Producto Nuevo

`recommend_new_product` busca productos alineados con las especialidades del influencer y rating alto. Conceptualmente representa un producto nuevo que el influencer podria promocionar.

#### 6.2 Producto Existente

`recommend_existing_product` busca productos ya existentes que el influencer califica alto. Tambien calcula:

```text
expectedReach = followerCount * influenceScore
```

#### Influencia En El Ranking

`apply_influence_to_recommendations` modifica el ranking final:

```text
rankingScore = baseScore + influenceBoost
```

Con limites para evitar que el influencer domine todo:

- `influenceImpact` maximo: `0.85`
- `influenceBoost` maximo: `0.5`
- similitud usuario-influencer con afinidad centrada y cobertura

La salida muestra:

```text
Antes | Ahora | Base | Boost | Final | Origen
```

Asi se ve si un producto subio de posicion por influencia.

## Benchmarking Y Comparacion

Archivo principal: `python/benchmarking.py`.

`main.py` ejecuta `run_benchmarking`, que mide:

- K-NN para varios valores de `k`.
- Costo de las 4 metricas.
- Mejor/promedio/peor caso por posicion del usuario objetivo.
- Escalabilidad con distinta cantidad de usuarios simulados.
- Estimacion de memoria de estructura dispersa vs matriz densa.

Casos:

```text
Mejor caso: primer usuario
Caso promedio: usuario de la mitad
Peor caso: ultimo usuario
```

Nota importante: como K-NN compara contra todos los usuarios, la complejidad sigue siendo `O(u * m)` en los tres casos. Lo que se evalua es si el tiempo real se mantiene estable y si no aparecen picos por posicion.

Complejidades:

| Operacion | Complejidad | Implementacion |
|---|---:|---|
| Carga CSV | O(r) | `load_ratings`, `load_movies` |
| Construir estructura dispersa | O(r) | `build_user_ratings` |
| Similitud entre dos usuarios | O(m) | `similarity.cpp` |
| K-NN | O(u * m) | `find_knn` |
| Recomendacion | O(u * m + c log c) | K-NN + candidatos |
| Influencer | O(u * m) | propagacion a comunidad |

Donde:

- `r`: numero de ratings.
- `u`: numero de usuarios.
- `m`: items comunes/promedio por usuario.
- `c`: candidatos a recomendar.

## Dataset Grande

Para demostrar escalabilidad, usa datasets de MovieLens:

- `ml-latest-small`: pruebas rapidas.
- `ml-25m`: 25 millones de ratings.
- `ml-32m`: dataset mas grande, si la maquina lo soporta.

Pasos:

1. Descargar desde https://grouplens.org/datasets/movielens/
2. Copiar `ratings.csv` y `movies.csv` a `data/`.
3. Ejecutar `main.py`.
4. Comparar tiempo y memoria en la seccion de benchmarking.

`data/` esta ignorado por Git porque los datasets pueden ser grandes.

## Interfaz Didactica

CLI interactiva:

```bash
cd python
python cli.py
```

Comandos directos:

```bash
python cli.py status
python cli.py architecture
python cli.py influencers
python cli.py scalability
python cli.py complexity
python cli.py summary
```

## Problemas Que Se Resuelven

### Empates En Vecinos O Recomendaciones

Problema:

```text
10 vecinos pueden tener el mismo score.
```

Solucion:

- minimo de items en comun
- `adjustedScore`
- `moviesInCommon`
- varianza
- error estandar
- desempate deterministico por `userId`

### Poca Evidencia Estadistica

Problema:

```text
Un usuario con 1 item en comun puede tener distancia 0.
```

Solucion:

```text
items en comun >= 5
penalizacion por poca confianza
```

### Datos Esparsos

Problema:

```text
La mayoria de usuarios no califica la mayoria de items.
```

Solucion:

```text
unordered_map<int, vector<Rating>>
```

### Influencer Excesivamente Fuerte

Problema:

```text
Si el influencer tiene muchos seguidores, puede dominar todo el ranking.
```

Solucion:

```text
impacto maximo 0.85
boost maximo 0.5
similitud centrada con cobertura
```

## Comandos Utiles

Ubuntu/Linux:

```bash
source .venv/bin/activate
cmake --build build --parallel "$(nproc)"
cp build/cuda_rec_engine*.so python/
cd python
python main.py
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
cmake --build build --config Release --parallel
copy build\Release\cuda_rec_engine*.pyd python\
cd python
python main.py
```

Limpiar build:

```bash
rm -rf build
```

En Windows PowerShell:

```powershell
Remove-Item -Recurse -Force build
```

## Notas

- El modulo compilado `cuda_rec_engine` no se versiona; se genera al compilar.
- `data/` no se versiona; coloca alli tu dataset.
- CUDA esta configurado por defecto para arquitectura `89` (RTX 4050). Si tu GPU es diferente, compila con:

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75 -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
```

En Windows cambia el valor igual:

```powershell
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75 -Dpybind11_DIR="$pybind"
```
