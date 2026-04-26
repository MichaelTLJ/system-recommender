"""
Módulo de Benchmarking - Sistema de Recomendación
Evalúa performance: tiempo, memoria, complejidad en diferentes escenarios
"""

import time
import psutil
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable
import numpy as np

@dataclass
class BenchmarkResult:
    """Resultado de un benchmark"""
    name: str
    dataset_size: int
    metric_name: str
    execution_time: float
    memory_used_mb: float
    memory_peak_mb: float
    avg_complexity: str  # O(n), O(n²), etc
    notes: str


class BenchmarkSuite:
    """Suite de benchmarks para el sistema de recomendación"""
    
    def __init__(self):
        self.results: List[BenchmarkResult] = []
        self.process = psutil.Process(os.getpid())
    
    def benchmark_knn_search(
        self,
        user_ratings,
        target_user_id: int,
        k_values: List[int],
        iterations: int = 3
    ) -> List[BenchmarkResult]:
        """
        Benchmark: búsqueda de K-NN
        
        Complejidad esperada: O(n * m) donde:
        - n = número de usuarios
        - m = películas por usuario promedio
        """
        results = []
        
        for k in k_values:
            times = []
            memories = []
            
            for _ in range(iterations):
                # Medir memoria inicial
                self.process.memory_info()
                initial_memory = self.process.memory_info().rss / 1024 / 1024  # MB
                
                # Medir tiempo
                start = time.perf_counter()
                
                # Simular búsqueda K-NN
                neighbors = self._simulate_knn(user_ratings, target_user_id, k)
                
                end = time.perf_counter()
                execution_time = end - start
                
                # Medir memoria final
                final_memory = self.process.memory_info().rss / 1024 / 1024  # MB
                memory_used = final_memory - initial_memory
                
                times.append(execution_time)
                memories.append(memory_used)
            
            avg_time = np.mean(times)
            avg_memory = np.mean(memories)
            num_users = len(user_ratings)
            
            result = BenchmarkResult(
                name=f"K-NN Search (k={k})",
                dataset_size=num_users,
                metric_name="usuarios",
                execution_time=avg_time,
                memory_used_mb=avg_memory,
                memory_peak_mb=max(memories),
                avg_complexity="O(n × m)",
                notes=f"Encontrados {len(neighbors)} vecinos"
            )
            
            results.append(result)
            self.results.append(result)
        
        return results
    
    def benchmark_similarity_metrics(
        self,
        user_ratings,
        metrics: List[str],
        sample_users: int = 10,
        iterations: int = 3
    ) -> List[BenchmarkResult]:
        """
        Benchmark: cálculo de similitud
        
        Complejidad:
        - Euclidiana: O(m) - una pasada
        - Manhattan: O(m) - una pasada
        - Coseno: O(m) - una pasada
        - Pearson: O(m) - múltiples pasadas
        """
        results = []
        
        for metric in metrics:
            times = []
            
            for _ in range(iterations):
                start = time.perf_counter()
                
                # Simular cálculo de similitud entre muchos pares
                for _ in range(sample_users):
                    self._simulate_similarity_calc(metric)
                
                end = time.perf_counter()
                times.append(end - start)
            
            avg_time = np.mean(times) / sample_users
            
            result = BenchmarkResult(
                name=f"Similitud: {metric}",
                dataset_size=sample_users,
                metric_name="pares de usuarios",
                execution_time=avg_time,
                memory_used_mb=0.1,  # Negligible
                memory_peak_mb=0.1,
                avg_complexity="O(m)",
                notes=f"Por par de usuarios (m=películas comunes)"
            )
            
            results.append(result)
            self.results.append(result)
        
        return results
    
    def benchmark_scalability(
        self,
        base_ratings: Dict,
        dataset_sizes: List[int]
    ) -> List[BenchmarkResult]:
        """
        Benchmark: escalabilidad con diferentes tamaños de dataset
        
        Simula datasets de 1K, 10K, 100K, 1M usuarios
        """
        results = []
        
        for size in dataset_sizes:
            # Simular dataset del tamaño especificado
            simulated_ratings = self._simulate_dataset(base_ratings, size)
            
            initial_memory = self.process.memory_info().rss / 1024 / 1024
            
            start = time.perf_counter()
            # Operación: encontrar 5 vecinos para usuario 1
            neighbors = self._simulate_knn(simulated_ratings, 1, 5)
            end = time.perf_counter()
            
            final_memory = self.process.memory_info().rss / 1024 / 1024
            memory_used = final_memory - initial_memory
            
            result = BenchmarkResult(
                name=f"Escalabilidad: {size} usuarios",
                dataset_size=size,
                metric_name="usuarios",
                execution_time=end - start,
                memory_used_mb=memory_used,
                memory_peak_mb=final_memory,
                avg_complexity="O(n × m)",
                notes=f"Búsqueda de 5-NN"
            )
            
            results.append(result)
            self.results.append(result)
        
        return results
    
    def benchmark_memory_usage(
        self,
        dataset_sizes: List[Tuple[int, int]]  # (usuarios, películas)
    ) -> List[BenchmarkResult]:
        """
        Benchmark: consumo de memoria
        
        Estima memoria utilizada por estructura dispersa
        vs matriz densa
        """
        results = []
        
        for num_users, num_movies in dataset_sizes:
            # Esparcidad típica: 5% de ratings presentes
            sparsity = 0.05
            num_ratings = int(num_users * num_movies * sparsity)
            
            # Memoria estructura dispersa (dict de listas)
            # ~8 bytes por referencia + 24 bytes por objeto float
            sparse_memory = (num_users * 24 + num_ratings * 32) / (1024 * 1024)
            
            # Memoria matriz densa
            dense_memory = (num_users * num_movies * 4) / (1024 * 1024)
            
            savings_pct = ((dense_memory - sparse_memory) / dense_memory) * 100
            
            result = BenchmarkResult(
                name=f"Memoria: {num_users}U × {num_movies}P",
                dataset_size=num_users * num_movies,
                metric_name="celdas",
                execution_time=0,
                memory_used_mb=sparse_memory,
                memory_peak_mb=dense_memory,
                avg_complexity="O(n × m × sparsity)",
                notes=f"Ahorro: {savings_pct:.1f}% vs matriz densa"
            )
            
            results.append(result)
            self.results.append(result)
        
        return results

    def benchmark_recommendation_cases(
        self,
        user_ratings,
        movies,
        k: int = 5,
        top_n: int = 10,
        threshold: float = 3.0,
        metric: str = "euclidean",
        iterations: int = 3
    ) -> List[BenchmarkResult]:
        """
        Benchmark real: mejor/promedio/peor caso según posición del usuario objetivo.

        El algoritmo K-NN recorre todos los usuarios, así que la complejidad
        asintótica se mantiene O(u × m). Aun así, esta medición ayuda a mostrar
        si el tiempo se mantiene estable para usuarios al inicio, mitad y final.
        """
        import cuda_rec_engine

        user_ids = sorted(user_ratings.keys())
        if not user_ids:
            return []

        cases = [
            ("Mejor caso", user_ids[0]),
            ("Caso promedio", user_ids[len(user_ids) // 2]),
            ("Peor caso", user_ids[-1]),
        ]

        results = []
        for case_name, target_user_id in cases:
            knn_times = []
            rec_times = []
            memory_deltas = []

            for _ in range(iterations):
                initial_memory = self.process.memory_info().rss / 1024 / 1024

                start = time.perf_counter()
                cuda_rec_engine.find_knn(user_ratings, target_user_id, k, metric)
                knn_end = time.perf_counter()

                cuda_rec_engine.recommend_movies(
                    user_ratings,
                    movies,
                    target_user_id,
                    k,
                    top_n,
                    threshold,
                    metric
                )
                rec_end = time.perf_counter()

                final_memory = self.process.memory_info().rss / 1024 / 1024

                knn_times.append(knn_end - start)
                rec_times.append(rec_end - knn_end)
                memory_deltas.append(final_memory - initial_memory)

            knn_result = BenchmarkResult(
                name=f"{case_name}: K-NN",
                dataset_size=len(user_ratings),
                metric_name="usuarios",
                execution_time=float(np.mean(knn_times)),
                memory_used_mb=float(np.mean(memory_deltas)),
                memory_peak_mb=float(max(memory_deltas)),
                avg_complexity="O(u × m)",
                notes=f"targetUserId={target_user_id}"
            )

            rec_result = BenchmarkResult(
                name=f"{case_name}: Recomendación",
                dataset_size=len(user_ratings),
                metric_name="usuarios",
                execution_time=float(np.mean(rec_times)),
                memory_used_mb=float(np.mean(memory_deltas)),
                memory_peak_mb=float(max(memory_deltas)),
                avg_complexity="O(u × m + c log c)",
                notes=f"targetUserId={target_user_id}, topN={top_n}"
            )

            results.extend([knn_result, rec_result])
            self.results.extend([knn_result, rec_result])

        return results
    
    def _simulate_knn(self, user_ratings, target_user_id, k):
        """Simula búsqueda de K-NN"""
        neighbors = []
        for user_id, ratings in list(user_ratings.items())[:k]:
            if user_id != target_user_id:
                neighbors.append({'userId': user_id, 'score': np.random.random()})
        return neighbors
    
    def _simulate_similarity_calc(self, metric: str):
        """Simula cálculo de similitud"""
        vec_a = np.random.uniform(0, 5, 100)
        vec_b = np.random.uniform(0, 5, 100)
        
        if metric == "euclidean":
            return np.sqrt(np.sum((vec_a - vec_b) ** 2))
        elif metric == "manhattan":
            return np.sum(np.abs(vec_a - vec_b))
        elif metric == "cosine":
            return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
        elif metric == "pearson":
            return np.corrcoef(vec_a, vec_b)[0, 1]
    
    def _simulate_dataset(self, base_ratings, target_size):
        """Simula un dataset del tamaño especificado"""
        simulated = {}
        base_size = len(base_ratings)
        
        for i in range(target_size):
            user_id = i + 1
            source_user = (i % base_size) + 1
            if source_user in base_ratings:
                simulated[user_id] = base_ratings[source_user]
        
        return simulated
    
    def print_results(self):
        """Imprime resultados de benchmarks"""
        if not self.results:
            print("❌ No hay resultados de benchmark para mostrar")
            return
        
        print("\n" + "="*100)
        print("BENCHMARKING - ANÁLISIS DE RENDIMIENTO".center(100))
        print("="*100)
        
        # Agrupar por tipo de benchmark
        by_type = {}
        for result in self.results:
            key = result.name.split(":")[0]
            if key not in by_type:
                by_type[key] = []
            by_type[key].append(result)
        
        for bench_type, results in by_type.items():
            print(f"\n📊 {bench_type}")
            print("-" * 100)
            print(f"{'Prueba':<30} {'Tamaño':<15} {'Tiempo (ms)':<15} {'Memoria (MB)':<15} {'Complejidad':<20}")
            print("-" * 100)
            
            for result in results:
                time_ms = result.execution_time * 1000
                print(f"{result.name:<30} {result.dataset_size:<15} {time_ms:<15.2f} {result.memory_used_mb:<15.2f} {result.avg_complexity:<20}")
                if result.notes:
                    print(f"  └─ {result.notes}")
        
        print("\n" + "="*100 + "\n")
    
    def get_scalability_limits(self) -> Dict:
        """Determina límites de escalabilidad del sistema"""
        # Basado en la RTX 4050 con 12GB de memoria
        gpu_memory_gb = 12
        
        # Estimaciones conservadoras
        bytes_per_rating = 32  # Rating + metadata
        avg_ratings_per_user = 200
        
        # Límite teórico
        max_users_theoretical = (gpu_memory_gb * 1024 * 1024 * 1024) / (bytes_per_rating * avg_ratings_per_user)
        
        return {
            'gpu_memory_gb': gpu_memory_gb,
            'bytes_per_rating': bytes_per_rating,
            'avg_ratings_per_user': avg_ratings_per_user,
            'max_users_theoretical': int(max_users_theoretical),
            'max_dataset_gb_estimated': int(max_users_theoretical * avg_ratings_per_user * bytes_per_rating / (1024**3))
        }


def print_complexity_analysis():
    """Imprime análisis de complejidad de operaciones principales"""
    print("\n" + "="*80)
    print("ANÁLISIS DE COMPLEJIDAD - PUNTO DE REFERENCIA".center(80))
    print("="*80)
    
    operations = [
        ("Carga de datos", "O(n×m)", "Lectura CSV, n usuarios, m películas"),
        ("Construcción estructura dispersa", "O(n×m)", "Hash maps por usuario"),
        ("Cálculo similitud (1 par)", "O(m)", "m = películas comunes"),
        ("K-NN (1 usuario)", "O(n×m)", "Comparar contra n usuarios"),
        ("Recomendación (top-N)", "O(n×m + k×log(k))", "K-NN + ordenamiento"),
        ("Propagación influencer", "O(n×m)", "Iterar sobre todos los usuarios"),
    ]
    
    print(f"\n{'Operación':<35} {'Complejidad':<20} {'Descripción':<40}")
    print("-" * 95)
    
    for op, complexity, desc in operations:
        print(f"{op:<35} {complexity:<20} {desc:<40}")
    
    print("\n" + "="*80 + "\n")
