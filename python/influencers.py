"""
Módulo de Influencers - Sistema de Recomendación
Maneja creación de nuevos usuarios (influencers) y propagación de influencia
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any, List, Dict

@dataclass
class Influencer:
    """Representa un influencer en el sistema"""
    userId: int
    username: str
    influenceScore: float  # 0-1, impacto que tienen sus recomendaciones
    followerCount: int
    specialties: List[str]  # Géneros/categorías que domina
    syntheticRatings: Dict[int, float]  # movieId -> rating


class InfluencerManager:
    """Gestiona la creación y análisis de influencers"""
    
    def __init__(self, movies_df: pd.DataFrame):
        """
        Args:
            movies_df: DataFrame con info de películas (movieId, title, genres)
        """
        self.movies_df = movies_df
        self.influencers: Dict[int, Influencer] = {}
        self.next_user_id = self._get_next_user_id()
    
    def _get_next_user_id(self) -> int:
        """Obtiene siguiente ID de usuario disponible"""
        # En implementación real, obtendría del database
        return 1000  # Influencers comienzan desde ID 1000
    
    def create_influencer(
        self,
        username: str,
        specialties: List[str],
        influence_score: float = 0.8,
        follower_count: int = 1000,
        random_seed: int = 42
    ) -> Influencer:
        """
        Crea un nuevo influencer con datos sintéticos
        
        Args:
            username: Nombre del influencer
            specialties: Lista de géneros/categorías que promueve
            influence_score: Qué tan influyente es (0-1)
            follower_count: Número de seguidores
            
        Return:
            Influencer creado
        """
        user_id = self.next_user_id
        self.next_user_id += 1
        rng = np.random.default_rng(random_seed + user_id)
        
        # Generar ratings sintéticos: altos en especialidades, aleatorios en otros
        synthetic_ratings = {}
        
        for _, movie in self.movies_df.iterrows():
            movie_id = movie['movieId']
            genres = str(movie['genres']).split('|')
            
            # Si es especialidad del influencer, rating alto
            if any(spec in genres for spec in specialties):
                rating = rng.normal(4.2, 0.5)  # Media alta, baja varianza
            else:
                rating = rng.uniform(1.0, 5.0)  # Aleatorio
            
            # Clampear a rango válido [0.5, 5.0]
            synthetic_ratings[movie_id] = max(0.5, min(5.0, rating))
        
        influencer = Influencer(
            userId=user_id,
            username=username,
            influenceScore=influence_score,
            followerCount=follower_count,
            specialties=specialties,
            syntheticRatings=synthetic_ratings
        )
        
        self.influencers[user_id] = influencer
        return influencer

    def add_influencer_to_user_ratings(
        self,
        influencer_id: int,
        user_ratings: Dict[int, List],
        cuda_module: Any,
        min_rating: float = 4.0
    ) -> int:
        """
        Agrega el influencer al mapa de ratings como un usuario real del sistema.

        Esto permite que el influencer exista dentro de la misma estructura que
        consume el K-NN de C++: userId -> list[Rating].
        """
        influencer = self.influencers[influencer_id]
        synthetic_profile = []

        for movie_id, rating in influencer.syntheticRatings.items():
            if rating >= min_rating:
                synthetic_profile.append(
                    cuda_module.Rating(
                        int(influencer.userId),
                        int(movie_id),
                        float(rating)
                    )
                )

        user_ratings[influencer.userId] = synthetic_profile
        return len(synthetic_profile)
    
    def recommend_new_product(
        self,
        influencer_id: int,
        movies_df: pd.DataFrame,
        threshold_rating: float = 4.0
    ) -> Dict:
        """
        Punto 6.1: Recomendar un NUEVO producto (película no existente en su perfil)
        
        En sistema real: sería una película nueva en el catálogo
        Aquí: películas que el influencer aún no ha calificado (pero podrían gustarle)
        """
        influencer = self.influencers[influencer_id]
        
        # Obtener películas de sus especialidades que alcanzan threshold
        candidate_movies = []
        
        for _, movie in movies_df.iterrows():
            movie_id = movie['movieId']
            genres = str(movie['genres']).split('|')
            
            # Si es especialidad y superaría threshold
            if any(spec in influencer.specialties for spec in genres):
                predicted_rating = influencer.syntheticRatings.get(movie_id, np.random.normal(4.2, 0.5))
                if predicted_rating >= threshold_rating:
                    candidate_movies.append({
                        'movieId': movie_id,
                        'title': movie['title'],
                        'genres': movie['genres'],
                        'predictedRating': predicted_rating,
                        'influenceMultiplier': influencer.influenceScore,
                        'recommendationType': 'NEW_PRODUCT'
                    })
        
        # Ordenar por rating predicho
        candidate_movies.sort(key=lambda x: x['predictedRating'], reverse=True)
        
        return {
            'influencer': influencer.username,
            'recommendations': candidate_movies[:5],  # Top 5
            'recommendationType': 'NEW_PRODUCT'
        }
    
    def recommend_existing_product(
        self,
        influencer_id: int,
        movies_df: pd.DataFrame,
        threshold_rating: float = 4.0
    ) -> Dict:
        """
        Punto 6.2: Recomendar un producto YA EXISTENTE
        
        El influencer promociona películas que ya tienen audiencia
        Esto amplifica su alcance en la comunidad
        """
        influencer = self.influencers[influencer_id]
        
        # Películas populares que el influencer califica bien
        high_rated = []
        
        for _, movie in movies_df.iterrows():
            movie_id = movie['movieId']
            predicted_rating = influencer.syntheticRatings.get(movie_id, 0)
            
            if predicted_rating >= threshold_rating:
                high_rated.append({
                    'movieId': movie_id,
                    'title': movie['title'],
                    'genres': movie['genres'],
                    'influencerRating': predicted_rating,
                    'influenceMultiplier': influencer.influenceScore * 0.8,  # Menor multiplicador
                    'recommendationType': 'EXISTING_PRODUCT'
                })
        
        high_rated.sort(key=lambda x: x['influencerRating'], reverse=True)
        
        return {
            'influencer': influencer.username,
            'recommendations': high_rated[:5],
            'recommendationType': 'EXISTING_PRODUCT',
            'expectedReach': influencer.followerCount * influencer.influenceScore
        }
    
    def calculate_influence_impact(
        self,
        influencer_id: int,
        user_id: int,
        similarity_score: float
    ) -> float:
        """
        Calcula el impacto de la influencia en un usuario objetivo
        
        Fórmula: influenceScore * similarity * followerCountFactor
        
        Si el usuario es SIMILAR al influencer (mismo gusto),
        la influencia es más poderosa
        """
        influencer = self.influencers[influencer_id]
        
        # Factor basado en seguidores (normalizado log)
        follower_factor = np.log10(max(1, influencer.followerCount)) / 10
        
        # Impacto combinado: influencia * similitud * popularidad
        impact = (
            influencer.influenceScore * 
            similarity_score * 
            (1 + follower_factor)
        )
        
        return min(impact, 0.85)  # Limitar para que el influencer ayude sin dominar todo.
    
    def propagate_influence(
        self,
        influencer_id: int,
        user_ratings: Dict[int, List],
        cuda_module: Any,          # <--- NUEVO: Inyectamos el motor C++
        similarity_threshold: float = 0.5 # <--- Ajustado ligeramente para coseno puro
    ) -> Dict:
        """
        Propaga la influencia delegando el cálculo masivo a la GPU.
        """
        influencer = self.influencers[influencer_id]
        affected_users = []
        total_impact = 0.0
        num_total_users = len(user_ratings)
        
        # MAGIA DE CUDA: Pedimos a la GPU que compare al influencer
        # contra TODA la base de usuarios en una sola pasada.
        try:
            vecinos = cuda_module.find_knn(
                user_ratings,
                influencer_id,
                num_total_users, # k = toda la comunidad
                "cosine"         # Métrica ultrarrápida en GPU
            )
        except Exception as e:
            print(f"Error en CUDA K-NN durante propagación: {e}")
            vecinos = []

        # Ahora iteramos sobre la lista precalculada, esto toma 0.001 segundos
        for neighbor in vecinos:
            similarity = neighbor.score
            
            if similarity >= similarity_threshold:
                impact = self.calculate_influence_impact(
                    influencer_id,
                    neighbor.userId,
                    similarity
                )
                
                affected_users.append({
                    'userId': neighbor.userId,
                    'similarity': similarity,
                    'influenceImpact': impact
                })
                total_impact += impact

        # Ordenar por el mayor impacto
        affected_users.sort(key=lambda x: x['influenceImpact'], reverse=True)

        return {
            'influencerId': influencer_id,
            'influencerName': influencer.username,
            'affectedUsersCount': len(affected_users),
            'averageImpact': total_impact / max(len(affected_users), 1),
            'totalImpact': total_impact,
            'affectedUsers': affected_users[:10]  # Top 10
        }
    
    def apply_influence_to_recommendations(
        self,
        influencer_id: int,
        target_user_id: int,
        base_recommendations: List,
        promoted_products: List[Dict],
        user_ratings: Dict[int, List],
        top_n: int = 10,
        similarity_threshold: float = 0.6,
        max_boost: float = 0.5
    ) -> Dict:
        """
        Ajusta el ranking final del usuario objetivo usando promociones del influencer.

        Si el usuario objetivo es parecido al influencer, los productos promovidos
        reciben un boost. Los productos promovidos que no estaban en el ranking base
        pueden entrar como recomendaciones inducidas por influencia.
        """
        influencer = self.influencers[influencer_id]
        target_ratings = user_ratings.get(target_user_id, [])
        watched = set(self._ratings_to_map(target_ratings).keys())

        similarity = self._calculate_similarity(target_ratings, influencer.syntheticRatings)
        is_affected = similarity >= similarity_threshold
        influence_impact = (
            self.calculate_influence_impact(influencer_id, target_user_id, similarity)
            if is_affected
            else 0.0
        )

        combined = {}
        base_positions = {}

        for index, rec in enumerate(base_recommendations, 1):
            movie_id = int(rec.movieId)
            base_positions[movie_id] = index
            combined[int(rec.movieId)] = {
                'movieId': movie_id,
                'title': rec.title,
                'genres': rec.genres,
                'baseScore': float(rec.predictedRating),
                'influenceBoost': 0.0,
                'finalScore': float(rec.predictedRating),
                'rankingScore': float(rec.predictedRating),
                'neighborVotes': int(rec.neighborVotes),
                'source': 'KNN',
                'influencerRating': 0.0,
                'beforePosition': index
            }

        for product in promoted_products:
            movie_id = int(product['movieId'])
            if movie_id in watched:
                continue

            influencer_rating = float(
                product.get(
                    'predictedRating',
                    product.get('influencerRating', influencer.syntheticRatings.get(movie_id, 0.0))
                )
            )
            influence_multiplier = float(product.get('influenceMultiplier', influencer.influenceScore))
            promotion_type = product.get('recommendationType', product.get('source', 'INFLUENCER'))

            boost = influence_impact * influence_multiplier * (influencer_rating / 5.0)
            boost = min(max_boost, boost)

            if movie_id not in combined:
                combined[movie_id] = {
                    'movieId': movie_id,
                    'title': product['title'],
                    'genres': product['genres'],
                    'baseScore': influencer_rating,
                    'influenceBoost': 0.0,
                    'finalScore': 0.0,
                    'rankingScore': 0.0,
                    'neighborVotes': 0,
                    'source': promotion_type,
                    'influencerRating': influencer_rating,
                    'beforePosition': base_positions.get(movie_id)
                }

            entry = combined[movie_id]
            entry['influenceBoost'] = max(entry['influenceBoost'], boost)
            entry['influencerRating'] = max(entry['influencerRating'], influencer_rating)
            if entry['source'] == 'KNN':
                entry['source'] = f"KNN+{promotion_type}"

        adjusted = []
        for entry in combined.values():
            entry['finalScore'] = min(5.0, entry['baseScore'] + entry['influenceBoost'])
            entry['rankingScore'] = entry['baseScore'] + entry['influenceBoost']
            adjusted.append(entry)

        adjusted.sort(
            key=lambda item: (
                -item['rankingScore'],
                -item['influenceBoost'],
                -item['baseScore'],
                item['title']
            )
        )

        for index, entry in enumerate(adjusted, 1):
            entry['afterPosition'] = index

        return {
            'targetUserId': target_user_id,
            'influencerId': influencer_id,
            'influencerName': influencer.username,
            'similarity': similarity,
            'isAffected': is_affected,
            'influenceImpact': influence_impact,
            'recommendations': adjusted[:top_n]
        }
    
    def _calculate_similarity(self, user_ratings: Dict, influencer_ratings: Dict) -> float:
        """Calcula afinidad usuario-influencer con coseno centrado y cobertura."""
        user_ratings = self._ratings_to_map(user_ratings)
        influencer_likes = {
            int(movie_id): float(rating)
            for movie_id, rating in influencer_ratings.items()
            if rating >= 4.0
        }

        # Solo usamos productos que el influencer realmente recomienda.
        common_movies = set(user_ratings.keys()) & set(influencer_likes.keys())
        
        if len(common_movies) < 3:
            return 0.0
        
        # Convertir a vectores
        user_vector = np.array([user_ratings.get(m, 0) for m in common_movies])
        inf_vector = np.array([influencer_likes.get(m, 0) for m in common_movies])
        
        centered_user = user_vector - np.mean(user_vector)
        centered_inf = inf_vector - np.mean(inf_vector)

        dot_product = np.dot(centered_user, centered_inf)
        norm_user = np.linalg.norm(centered_user)
        norm_inf = np.linalg.norm(centered_inf)
        
        if norm_user == 0 or norm_inf == 0:
            correlation = 0.0
        else:
            correlation = dot_product / (norm_user * norm_inf)
        
        agreement = max(0.0, (correlation + 1.0) / 2.0)
        rating_alignment = float(np.mean(user_vector) / 5.0)
        coverage = min(1.0, len(common_movies) / 20.0)

        return coverage * ((0.7 * agreement) + (0.3 * rating_alignment))

    def _ratings_to_map(self, ratings: Dict) -> Dict[int, float]:
        """Convierte dicts o listas de Rating a movieId -> rating."""
        if hasattr(ratings, "keys"):
            return {
                int(movie_id): float(rating)
                for movie_id, rating in ratings.items()
            }

        return {
            int(rating.movieId): float(rating.rating)
            for rating in ratings
        }
    
    def get_influencer_stats(self, influencer_id: int) -> Dict:
        """Obtiene estadísticas de un influencer"""
        influencer = self.influencers.get(influencer_id)
        if not influencer:
            return {}
        
        ratings = list(influencer.syntheticRatings.values())
        
        return {
            'userId': influencer.userId,
            'username': influencer.username,
            'influenceScore': influencer.influenceScore,
            'followerCount': influencer.followerCount,
            'specialties': influencer.specialties,
            'avgRating': np.mean(ratings),
            'totalRatings': len(ratings),
            'highRatingCount': sum(1 for r in ratings if r >= 4.0)
        }
    
    def print_influencer_report(self, influencer_id: int):
        """Imprime reporte del influencer en terminal"""
        stats = self.get_influencer_stats(influencer_id)
        
        if not stats:
            print(f"Influencer {influencer_id} no encontrado")
            return
        
        print(f"\n{'='*60}")
        print(f"PERFIL DE INFLUENCER".center(60))
        print(f"{'='*60}")
        print(f"ID: {stats['userId']} | {stats['username']}")
        print(f"Influencia: {'*' * int(stats['influenceScore'] * 5)}")
        print(f"Seguidores: {stats['followerCount']:,}")
        print(f"Especialidades: {', '.join(stats['specialties'])}")
        print(f"\nEstadísticas de Ratings:")
        print(f"  - Promedio: {stats['avgRating']:.2f}/5.0")
        print(f"  - Total calificados: {stats['totalRatings']}")
        print(f"  - Rating alto (≥4.0): {stats['highRatingCount']}")
        print(f"{'='*60}\n")
