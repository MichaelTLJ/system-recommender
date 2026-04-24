import pandas as pd
import numpy as np

def load_and_pivot_data(ratings_path):
    # Cargar ratings
    df = pd.read_csv(ratings_path)
    
    # Crear la matriz Usuario-Película
    # Nota: Llenamos con 0 los ratings no existentes (esparcidad)
    user_item_matrix = df.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    
    # Convertir a float32 (vital para tu RTX 4050)
    matrix_np = user_item_matrix.values.astype(np.float32)
    
    return matrix_np, user_item_matrix.index, user_item_matrix.columns

# Ejemplo de uso:
# matrix, user_ids, movie_ids = load_and_pivot_data('../data/ratings.csv')