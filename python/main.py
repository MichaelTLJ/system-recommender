#!/usr/bin/env python3
"""
Sistema de Recomendación Escalable - Programa Principal
Carga de datos, K-NN, recomendación, análisis de influencers
"""

import sys
import os
import time
import pandas as pd
import numpy as np

# Importar módulos personalizados
from requirements_tracker import RequirementsTracker
from influencers import InfluencerManager
from benchmarking import BenchmarkSuite, print_complexity_analysis

try:
    import cuda_rec_engine
except ImportError:
    print("CUDA module not compiled. Run 'cmake --build build' first")
    sys.exit(1)


class RecommendationSystem:
    """Sistema de recomendación principal"""
    
    def __init__(self, ratings_path: str, movies_path: str):
        self.ratings_path = ratings_path
        self.movies_path = movies_path
        self.ratings = None
        self.movies = None
        self.user_ratings = None
        self.movies_df = None
        self.influencer_manager = None
        self.benchmark_suite = None
    
    def load_data(self):
        """Carga ratings y películas"""
        print("\n" + "="*80)
        print("CARGANDO DATOS".center(80))
        print("="*80)
        
        try:
            print(f"Cargando ratings desde: {self.ratings_path}")
            self.ratings = cuda_rec_engine.load_ratings(self.ratings_path)
            print(f"  └─ {len(self.ratings)} ratings cargados")

            print(f"Cargando películas desde: {self.movies_path}")
            self.movies = cuda_rec_engine.load_movies(self.movies_path)
            print(f"  └─ {len(self.movies)} películas cargadas")

            print("Construyendo estructura dispersa usuario-película...")
            self.user_ratings = cuda_rec_engine.build_user_ratings(self.ratings)
            num_users = len(self.user_ratings)
            print(f"  └─ {num_users} usuarios únicos")

            print("Transfiriendo datos a la memoria de la GPU (VRAM)...")
            cuda_rec_engine.init_cuda_engine(self.user_ratings)
            
            # Cargar DataFrame para influencers
            self.movies_df = pd.read_csv(self.movies_path)
            
            # Inicializar gerente de influencers
            self.influencer_manager = InfluencerManager(self.movies_df)
            
            # Inicializar suite de benchmarking
            self.benchmark_suite = BenchmarkSuite()
            
            print("Datos cargados exitosamente")
            
        except Exception as e:
            print(f"Error al cargar datos: {e}")
            sys.exit(1)
    
    def run_recommendation_workflow(
        self,
        target_user_id: int = 1,
        k: int = 5,
        top_n: int = 10,
        threshold: float = 3.0,
        metric: str = "euclidean",
        ranking_pool_size: int = None
    ):
        """Ejecuta flujo completo de recomendación (Puntos 1-5)"""
        print("\n" + "="*100)
        print("FLUJO DE RECOMENDACIÓN".center(100))
        print("="*100)
        
        # Punto 1: Calcular distancia
        print(f"\nPUNTO 1: Calcular distancia del usuario {target_user_id} vs otros")
        print(f"  Métrica: {metric}")
        
        # Punto 2: Determinar K-NN más cercano
        print(f"\nPUNTO 2: Encontrar {k} vecinos más cercanos...")
        try:
            neighbors = cuda_rec_engine.find_knn(
                self.user_ratings,
                target_user_id,
                k,
                metric
            )
            
            print(f"\n  {'Usuario':<12} {'Score':<12} {'Ajustado':<12} {'Películas':<12} {'Varianza':<12} {'Std Err':<12}")
            print(f"  {'-'*84}")
            for n in neighbors:
                similitud_pct = (1 - n.score) * 100 if metric in ["euclidean", "manhattan"] else n.score * 100
                print(f"  {n.userId:<12} {n.score:<12.4f} {n.adjustedScore:<12.4f} {n.moviesInCommon:<12} {n.variance:<12.4f} {n.standardError:<12.4f}")
        
        except Exception as e:
            print(f"  Error en K-NN: {e}")
            return []
        
        # Punto 3: Extraer películas no vistas
        print(f"\nPUNTO 3: Extrayendo películas no vistas por usuario {target_user_id}...")
        
        # Punto 4: Establecer umbral de gusto
        print(f"\nPUNTO 4: Umbral de gusto establecido en: {threshold}")
        
        # Punto 5: Recomendar y predecir (CON NUEVA LÓGICA DE DESEMPATE)
        print(f"\nPUNTO 5: Generando recomendaciones (Top {top_n}) - PROPUESTA 3 IMPLEMENTADA")
        print(f"  Desempate de 3 niveles: Similitud → Varianza → Error Estándar")
        try:
            candidate_top_n = ranking_pool_size or top_n
            recommendations = cuda_rec_engine.recommend_movies(
                self.user_ratings,
                self.movies,
                target_user_id,
                k,
                candidate_top_n,
                threshold,
                metric
            )
            
            print(f"\n  {'#':<3} {'Película':<35} {'Pred.':<8} {'Votos':<8} {'Var':<8} {'SE':<10}")
            print(f"  {'-'*72}")
            
            for i, r in enumerate(recommendations[:top_n], 1):
                print(f"  {i:<3} {r.title[:35]:<35} {r.predictedRating:<8.2f} {r.neighborVotes:<8} {r.variance:<8.3f} {r.standardError:<10.4f}")

            return recommendations
        
        except Exception as e:
            print(f"  Error en recomendación: {e}")
            return []
    
    def run_influencer_workflow(
        self,
        target_user_id: int = 1,
        k: int = 5,
        top_n: int = 10,
        threshold: float = 3.0,
        metric: str = "euclidean",
        base_recommendations=None
    ):
        """Ejecuta flujo de influencers (Punto 6)"""
        print("\n" + "="*80)
        print("FLUJO DE INFLUENCERS".center(80))
        print("="*80)
        
        # Crear influencer
        print("\nPUNTO 6: Adicionar Influencer → Nuevo Usuario")
        influencer = self.influencer_manager.create_influencer(
            username="Taylor Swift",
            specialties=["Music", "Drama", "Romance"],
            influence_score=0.9,
            follower_count=5000
        )

        synthetic_count = self.influencer_manager.add_influencer_to_user_ratings(
            influencer.userId,
            self.user_ratings,
            cuda_rec_engine
        )
        print(f"  └─ Usuario sintético agregado al K-NN con {synthetic_count} ratings")
        
        cuda_rec_engine.init_cuda_engine(self.user_ratings)

        self.influencer_manager.print_influencer_report(influencer.userId)
        
        # Punto 6.1: Recomendar nuevo producto
        print("\nPUNTO 6.1: Recomendar NUEVO producto (música/película)")
        new_product_rec = self.influencer_manager.recommend_new_product(
            influencer.userId,
            self.movies_df,
            threshold_rating=4.0
        )
        
        print(f"  Influencer: {new_product_rec['influencer']}")
        print(f"  Tipo: {new_product_rec['recommendationType']}")
        print(f"  Top recomendaciones:")
        for rec in new_product_rec['recommendations'][:3]:
            print(f"    - {rec['title']} ({rec['predictedRating']:.2f})")
        
        # Punto 6.2: Recomendar producto existente
        print("\nPUNTO 6.2: Recomendar producto EXISTENTE")
        existing_product_rec = self.influencer_manager.recommend_existing_product(
            influencer.userId,
            self.movies_df,
            threshold_rating=4.0
        )
        
        print(f"  Influencer: {existing_product_rec['influencer']}")
        print(f"  Tipo: {existing_product_rec['recommendationType']}")
        print(f"  Alcance esperado: {existing_product_rec['expectedReach']:,.0f} personas")
        print(f"  Top recomendaciones:")
        for rec in existing_product_rec['recommendations'][:3]:
            print(f"    - {rec['title']} (Influencer rating: {rec['influencerRating']:.2f})")
        
        # Propagación de influencia
        print("\nPropagación de influencia en la comunidad...")
        impact = self.influencer_manager.propagate_influence(
            influencer.userId,
            self.user_ratings,
            cuda_rec_engine
        )
        
        print(f"  Usuarios afectados: {impact['affectedUsersCount']}")
        print(f"  Impacto promedio: {impact['averageImpact']:.4f}")
        print(f"  Impacto total: {impact['totalImpact']:.4f}")

        # Aplicar influencia directamente sobre el ranking del usuario objetivo
        print(f"\nRanking final ajustado por influencia para usuario {target_user_id}")
        if base_recommendations is None:
            base_recommendations = cuda_rec_engine.recommend_movies(
                self.user_ratings,
                self.movies,
                target_user_id,
                k,
                top_n,
                threshold,
                metric
            )

        promoted_products = (
            new_product_rec['recommendations'] +
            existing_product_rec['recommendations']
        )
        adjusted = self.influencer_manager.apply_influence_to_recommendations(
            influencer.userId,
            target_user_id,
            base_recommendations,
            promoted_products,
            self.user_ratings,
            top_n=top_n
        )

        print(f"  Similitud usuario-influencer: {adjusted['similarity']:.4f}")
        print(f"  ¿Usuario influenciado?: {'sí' if adjusted['isAffected'] else 'no'}")
        print(f"  Impacto individual: {adjusted['influenceImpact']:.4f}")
        print(f"\n  {'#':<3} {'Película':<32} {'Antes':<8} {'Ahora':<8} {'Base':<7} {'Boost':<7} {'Final':<7} {'Origen':<18}")
        print(f"  {'-'*104}")
        for i, rec in enumerate(adjusted['recommendations'], 1):
            before = rec['beforePosition'] if rec['beforePosition'] is not None else "nuevo"
            print(
                f"  {i:<3} {rec['title'][:32]:<32} "
                f"{str(before):<8} "
                f"{rec['afterPosition']:<8} "
                f"{rec['baseScore']:<7.2f} "
                f"{rec['influenceBoost']:<7.3f} "
                f"{rec['finalScore']:<7.2f} "
                f"{rec['source']:<18}"
            )
    
    def run_benchmarking(self):
        """Ejecuta suite de benchmarking"""
        print("\n" + "="*80)
        print("BENCHMARKING Y ANÁLISIS DE RENDIMIENTO".center(80))
        print("="*80)
        
        print_complexity_analysis()
        
        # Benchmark 1: K-NN con diferentes K
        print("Ejecutando benchmark: K-NN Search...")
        self.benchmark_suite.benchmark_knn_search(
            self.user_ratings,
            target_user_id=1,
            k_values=[1, 5, 10, 20],
            iterations=2
        )
        
        # Benchmark 2: Métricas de similitud
        print("Ejecutando benchmark: Métricas de Similitud...")
        self.benchmark_suite.benchmark_similarity_metrics(
            self.user_ratings,
            metrics=["euclidean", "manhattan", "cosine", "pearson"],
            sample_users=5,
            iterations=2
        )

        # Benchmark 3: Mejor/promedio/peor caso real para K-NN y recomendación
        print("Ejecutando benchmark: Casos mejor/promedio/peor...")
        self.benchmark_suite.benchmark_recommendation_cases(
            self.user_ratings,
            self.movies,
            k=5,
            top_n=10,
            threshold=3.0,
            metric="euclidean",
            iterations=2
        )
        
        # Benchmark 4: Escalabilidad
        print("Ejecutando benchmark: Escalabilidad...")
        self.benchmark_suite.benchmark_scalability(
            self.user_ratings,
            dataset_sizes=[1000, 5000, 10000]
        )
        
        # Benchmark 5: Memoria
        print("Ejecutando benchmark: Uso de Memoria...")
        self.benchmark_suite.benchmark_memory_usage(
            dataset_sizes=[
                (1000, 5000),
                (10000, 50000),
                (100000, 500000)
            ]
        )
        
        self.benchmark_suite.print_results()
        
        # Límites de escalabilidad
        limits = self.benchmark_suite.get_scalability_limits()
        print("\n" + "="*80)
        print("LÍMITES DE ESCALABILIDAD (RTX 4050)".center(80))
        print("="*80)
        print(f"Memoria disponible: {limits['gpu_memory_gb']}GB")
        print(f"Máximo usuarios teóricos: {limits['max_users_theoretical']:,}")
        print(f"Dataset máximo estimado: ~{limits['max_dataset_gb_estimated']}GB")
        print("="*80 + "\n")


def main():
    """Función principal"""
    
    # 1. Mostrar estado de requisitos
    tracker = RequirementsTracker()
    tracker.print_status()
    
    # 2. Crear sistema de recomendación
    ratings_path = "../data/ratings.csv"
    movies_path = "../data/movies.csv"
    
    # Verificar que archivos existan
    if not os.path.exists(ratings_path) or not os.path.exists(movies_path):
        print("Error: No se encuentran los archivos de datos")
        print(f"   Buscados en: {os.path.abspath('.')}")
        sys.exit(1)
    
    system = RecommendationSystem(ratings_path, movies_path)
    
    # 3. Cargar datos
    system.load_data()
    
    # 4. Ejecutar flujo de recomendación (Puntos 1-5)
    base_recommendations = system.run_recommendation_workflow(
        target_user_id=10,
        k=5,
        top_n=10,
        threshold=3.0,
        metric="euclidean",
        ranking_pool_size=50
    )
    
    # 5. Ejecutar flujo de influencers (Punto 6)
    system.run_influencer_workflow(
        target_user_id=1,
        k=5,
        top_n=10,
        threshold=3.0,
        metric="euclidean",
        base_recommendations=base_recommendations
    )
    
    # 6. Ejecutar benchmarking
    system.run_benchmarking()
    
    print("\n" + "="*80)
    print("EJECUCIÓN COMPLETADA".center(80))
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
