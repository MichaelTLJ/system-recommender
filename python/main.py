import pandas as pd
import numpy as np
import cuda_rec_engine
import sys
import os

# 1. Configuración de rutas
# Asegúrate de que apunte a donde está tu .pyd
sys.path.append(os.path.abspath("../build/Debug"))

def main():
    # 2. Carga de archivos (MovieLens)
    print("Leyendo archivos de datos...")
    path_ratings = '../data/ratings.csv'
    path_movies = '../data/movies.csv'
    
    df_ratings = pd.read_csv(path_ratings)
    df_movies = pd.read_csv(path_movies)

    # 3. Transformación: Matriz Usuario-Película
    print("Pivotando tabla de ratings (Matriz Usuario-Item)...")
    user_item_matrix = df_ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    
    # Convertimos a float32 para que tu RTX 4050 lo procese sin errores
    matrix_np = user_item_matrix.values.astype(np.float32)

    # 4. Seleccionar un usuario objetivo (por ejemplo, el usuario con ID 1)
    target_user_index = 0 

    target_vector = matrix_np[target_user_index]

    # 5. LLAMADA AL MOTOR CUDA
    print(f"Enviando {matrix_np.shape[0]} usuarios a la GPU...")
    # Aquí es donde entra tu C++ / Pybind11
    distancias = cuda_rec_engine.compute_distances(matrix_np, target_vector)

    # 6. Procesar resultados (Top 5 vecinos más cercanos)
    # Excluimos al propio usuario (distancia 0)
    vecinos_idx = np.argsort(distancias)[1:6]
    
    print("\n--- RESULTADOS DEL MOTOR CUDA ---")
    for idx in vecinos_idx:
        user_id = user_item_matrix.index[idx]
        print(f"Vecino cercano: Usuario ID {user_id} - Distancia: {distancias[idx]:.4f}")
        

    print("\n--- PELICULAS QUE LES GUSTARON A TUS VECINOS CERCANOS ---")
    
    # Tomamos el primer vecino (el más parecido)
    primer_vecino_idx = vecinos_idx[0]
    id_real_vecino = user_item_matrix.index[primer_vecino_idx]
    
    # Buscamos qué películas calificó con 5 estrellas ese vecino
    # que el usuario objetivo aún no ha visto (valor 0 en su vector)
    votos_vecino = user_item_matrix.iloc[primer_vecino_idx]
    recomendaciones_ids = votos_vecino[(votos_vecino == 5)].index.tolist()

    for m_id in recomendaciones_ids[:10]: # Limitemos a las primeras 10 para no saturar
        # AQUÍ USAMOS TU CÓDIGO DE MAPEO:
        if m_id in df_movies['movieId'].values:
            titulo = df_movies[df_movies['movieId'] == m_id]['title'].values[0]
            genero = df_movies[df_movies['movieId'] == m_id]['genres'].values[0]
            print(f"Recomendacion: {titulo} | Genero: {genero}")

if __name__ == "__main__":
    main()