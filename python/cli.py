"""
Interfaz CLI Interactiva para Sistema de Recomendación
Permite explorar diferentes parámetros y visualizar resultados
"""

import sys
import os
import argparse
from requirements_tracker import RequirementsTracker, Status
from benchmarking import print_complexity_analysis

def print_menu():
    """Imprime menú principal"""
    print("\n" + "="*80)
    print("SISTEMA DE RECOMENDACIÓN ESCALABLE - MENÚ PRINCIPAL".center(80))
    print("="*80)
    print("""
    1. 📊 Ver estado de requisitos
    2. ⚡ Ver análisis de complejidad
    3. 👑 Información sobre influencers
    4. 📈 Información sobre escalabilidad
    5. 🔧 Compilar proyecto (CMake)
    6. ▶️  Ejecutar programa principal
    7. 📋 Ver arquitectura
    8. ❌ Salir
    """)
    print("="*80)


def show_requirements_status():
    """Muestra estado de requisitos"""
    tracker = RequirementsTracker()
    tracker.print_status()


def show_architecture():
    """Muestra información de arquitectura"""
    print("\n" + "="*80)
    print("🏗️  ARQUITECTURA DEL SISTEMA".center(80))
    print("="*80)
    
    print("""
ESTRUCTURA DE DATOS - MATRIZ DISPERSA
────────────────────────────────────────

    UserRatings (unordered_map)
    │
    ├─ Usuario 1: vector<Rating>
    │  ├─ Rating { movieId: 5,  rating: 4.5 }
    │  ├─ Rating { movieId: 15, rating: 3.0 }
    │  └─ Rating { movieId: 42, rating: 5.0 }
    │
    ├─ Usuario 2: vector<Rating>
    │  ├─ Rating { movieId: 3,  rating: 5.0 }
    │  └─ Rating { movieId: 100, rating: 2.0 }
    │
    └─ Usuario N: vector<Rating>
       └─ ...

VENTAJAS VS MATRIZ DENSA
────────────────────────

    Ejemplo: 1M usuarios × 50K películas

    MATRIZ DENSA (float32):
    ┌────────────────────────────────────┐
    │ 1M × 50K × 4 bytes = 200 TB        │  ❌ IMPOSIBLE
    └────────────────────────────────────┘

    MATRIZ DISPERSA (Hash):
    ┌────────────────────────────────────┐
    │ 1M usuarios × 200 ratings × 32 B   │
    │ = 6.4 GB                           │  ✓ VIABLE
    │ AHORRO: 97% memoria                │
    └────────────────────────────────────┘

COMPONENTES
───────────

    ┌─────────────────────────┐
    │  data_loader.cpp        │ Carga CSV → UserRatings
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │  similarity.cpp         │ 4 métricas de distancia
    │  • Euclidiana           │
    │  • Manhattan            │
    │  • Coseno               │
    │  • Pearson              │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │  knn.cpp                │ Busca K vecinos
    │  • Ordenamiento         │
    │  • Filtrado             │
    └────────────┬────────────┘
                 │
    ┌────────────▼────────────┐
    │  recommender.cpp        │ Genera recomendaciones
    │  • Filtrado por         │
    │    threshold            │
    │  • Predicción de score  │
    │  • Top-N ordenamiento   │
    └─────────────────────────┘

FLUJO DE DATOS
──────────────

    CSV Files (ratings.csv, movies.csv)
        │
        ▼
    load_ratings() / load_movies()
        │
        ▼
    build_user_ratings()
        │
        ▼ UserRatings (estructura dispersa)
        │
        ├──→ find_knn(targetUserId, k, metric)
        │    └──→ vector<Neighbor>
        │
        └──→ recommend_movies(...)
             ├─ Extrae películas no vistas
             ├─ Aplica threshold
             ├─ Calcula predicción
             └─→ vector<Recommendation>

COMPLEJIDAD DE OPERACIONES
───────────────────────────

    Operation               Complexity      Notes
    ─────────────────────────────────────────────────
    Carga de datos          O(n)            n = ratings
    Similitud (1 par)       O(m)            m = común
    K-NN (1 usuario)        O(u×m)          u = usuarios
    Recomendación           O(k×m)          k = vecinos
    Influencer impact       O(u×m)          Propagar a u

ESCALABILIDAD (RTX 4050 - 12GB VRAM)
─────────────────────────────────────

    Usuarios    Películas   Memoria     K-NN Time   Status
    ──────────────────────────────────────────────────────
    1K          5K          64 MB       1-5 ms      ✓ Rápido
    10K         50K         640 MB      10-50 ms    ✓ Normal
    100K        500K        6.4 GB      100-500 ms  ✓ Lento
    500K        2.5M        32 GB       ?           ✗ OOM

    Límite teórico: ~600K usuarios
    Dataset máximo: ~15GB

INTEGRACIÓN CUDA (Futuro)
─────────────────────────

    Actualmente: CPU + Hash maps
    
    Futuro:
    ┌──────────────────────────┐
    │ GPU Memory (VRAM)        │
    │ ┌────────────────────┐   │
    │ │ UserRatings matrix │   │
    │ │ (GPU texture)      │   │
    │ └────────────────────┘   │
    │ ┌────────────────────┐   │
    │ │ Similarity kernel  │   │
    │ │ (parallelizado)    │   │
    │ └────────────────────┘   │
    └──────────────────────────┘

    Speedup esperado: 5-10x para K-NN
""")
    print("="*80 + "\n")


def show_influencers_info():
    """Muestra información sobre influencers"""
    print("\n" + "="*80)
    print("👑 SISTEMA DE INFLUENCERS - PUNTO 6".center(80))
    print("="*80)
    
    print("""
¿QUÉ ES UN INFLUENCER EN ESTE SISTEMA?
───────────────────────────────────────

Un influencer es un usuario especial que:
  • Tiene un score de influencia (0-1)
  • Tiene seguridores en la comunidad
  • Sus recomendaciones afectan a otros usuarios
  • Puede ser creado con datos sintéticos
  • Especializado en ciertos géneros

PUNTO 6.1: RECOMENDAR NUEVO PRODUCTO
──────────────────────────────────────

Objetivo: El influencer promociona un producto NUEVO

Ejemplo: Taylor Swift (influencer de música)
  
  → Nuevas películas en el catálogo
  → Ella las califica como "muy buenas"
  → Sus seguidores las ven
  → Los usuarios similares a ella las quieren probar

Impacto:
  • Aumenta visibilidad de nuevos productos
  • Acelera descubrimiento
  • Puede generar "buzz" en comunidad

PUNTO 6.2: RECOMENDAR PRODUCTO EXISTENTE
──────────────────────────────────────────

Objetivo: El influencer promociona un producto YA EXISTENTE

Ejemplo: The Weeknd (influencer de música)
  
  → Película de horror que ya existe
  → Él la califica muy bien
  → Sus seguidores se enteran
  → Puede generar segundo pico de interés

Impacto:
  • Revive productos antiguos
  • Crea tendencias
  • Multiplicador de audiencia = followers × influenceScore

FÓRMULA DE IMPACTO
──────────────────

    Impacto = influenceScore × similitud × (1 + log₁₀(followers)/10)

Ejemplo:
    • influenceScore = 0.9
    • similitud usuario = 0.8 (usuario similar al influencer)
    • followers = 5,000

    Impacto = 0.9 × 0.8 × (1 + log₁₀(5000)/10)
            ≈ 0.986
            → se limita a máximo 0.85 para que no domine el ranking

CREACIÓN DE INFLUENCERS
───────────────────────

    1. Crear perfil sintético:
       - Username: "Taylor Swift"
       - Specialties: ["Music", "Drama", "Romance"]
       - influenceScore: 0.9
       - followerCount: 5,000

    2. Generar ratings sintéticos:
       - Especialidades: normal(4.2, 0.5) → ratings altos
       - Otros géneros: uniform(1.0, 5.0) → aleatorio

3. Integrar en comunidad:
       - Calcular similitud con otros usuarios
       - Propagar influencia selectivamente
       - Aplicar influenceBoost limitado al ranking final
       - Mostrar posición antes/después

CASOS DE ANÁLISIS
─────────────────

Caso 1: Influencer muy similar (similitud > 0.9)
  → Alta propagación de influencia
  → Muchos usuarios adoptan sus recomendaciones

Caso 2: Influencer poco similar (similitud < 0.3)
  → Baja propagación de influencia
  → Solo sus seguidores directos ven impacto

Caso 3: Influencer con muchos seguidores (100K+)
  → Alcance masivo
  → Puede hacer "viral" un producto

Caso 4: Influencer con specialties muy nichos
  → Influencia concentrada en comunidad específica
  → "Micro-influencer"
""")
    print("="*80 + "\n")


def show_scalability_info():
    """Muestra información sobre escalabilidad"""
    print("\n" + "="*80)
    print("📈 ANÁLISIS DE ESCALABILIDAD".center(80))
    print("="*80)
    
    print("""
PROBLEMA: ¿Cómo soportar datasets de >100GB?
──────────────────────────────────────────────

Respuesta: No cargar TODO en memoria


ESTRATEGIAS DE ESCALABILIDAD
────────────────────────────

1. MATRIZ DISPERSA (IMPLEMENTADO ✓)
   ─────────────────────────────────
   
   • Almacenar solo ratings existentes
   • 0.5% datos presentes = 99.5% ahorro
   • Permite datasets de 15GB en RTX 4050

   Formato: unordered_map<userId, vector<Rating>>
   
   Tamaño por rating: ~32 bytes
   1M usuarios × 200 ratings = 6.4GB


2. STREAMING / BATCH PROCESSING (FUTURO)
   ────────────────────────────────────────
   
   Procesar en chunks en lugar de cargar todo:
   
   for batch in data.chunks(10_000_000):
       process_batch(batch)
       save_results()
   
   Permite: Datasets ilimitados


3. ÍNDICES Y CACHING (FUTURO)
   ─────────────────────────────
   
   • Índice de películas populares
   • Caché de K-NN frecuentes
   • Compresión de ratings (int8 vs float32)


4. GPU ACCELERATION (FUTURO)
   ──────────────────────────
   
   • Transferir cálculos a GPU
   • 5-10x speedup esperado
   • Libera CPU para I/O


BENCHMARKS ESPERADOS
────────────────────

Dataset: MovieLens 25M (1.2GB en disco)
GPU: RTX 4050 (12GB VRAM)

Operación               Tiempo Est.     Memoria
─────────────────────────────────────────────────
Carga datos             10-20 seg       1.2 GB
Build UserRatings       5-10 seg        2.5 GB
K-NN (1 usuario, k=5)   50-200 ms       3-5 GB
Recomendación (top-10)  20-100 ms       3-5 GB
Influencer impact       200-500 ms      4-6 GB


ROADMAP DE ESCALABILIDAD
────────────────────────

Fase 1: Sparse Matrix (✓ HECHO)
  └─ Soporta hasta 15GB

Fase 2: GPU Acceleration (PRÓXIMO)
  └─ Soporta hasta 50GB

Fase 3: Batch Processing (FUTURO)
  └─ Soporta hasta 1TB

Fase 4: Distributed (MUY FUTURO)
  └─ Soporta datasets ilimitados

ESTRUCTURA PROPUESTA PARA 100GB
───────────────────────────────

    Raw Data (CSV)
         │
         ├──→ Spark / Dask (distributed)
         │
         ├──→ Parquet files (comprimidos)
         │
         ├──→ Split en shards
         │    [shard_001.parquet]
         │    [shard_002.parquet]
         │    ...
         │    [shard_100.parquet]
         │
         ├──→ Process en streaming
         │
         └──→ Results database

DEMOSTRACIÓN DE ESCALABILIDAD
────────────────────────────────

¿Cómo probamos que es escalable?

1. Usar diferentes dataset sizes:
   • 1K usuarios (test)
   • 10K usuarios (demo)
   • 100K usuarios (benchmark)
   • 1M usuarios (límite teórico)

2. Medir:
   • Tiempo de cálculo
   • Memoria usada
   • Complejidad real

3. Mostrar que:
   • Tiempo ≈ O(n) (lineal)
   • Memoria ≈ O(n×sparsity) (lineal)
   • No overflow con datos reales
""")
    print("="*80 + "\n")


def show_summary():
    """Muestra resumen ejecutivo"""
    print("\n" + "="*80)
    print("📋 RESUMEN EJECUTIVO".center(80))
    print("="*80)
    
    tracker = RequirementsTracker()
    summary = tracker.get_summary()
    
    print(f"""
ESTADO DEL PROYECTO
──────────────────
✓ Completado:       {summary['completed']}/6 puntos
⟳ Mejora:          {summary['needs_improvement']}/6 puntos  
❌ Pendiente:       {summary['todo']}/6 puntos
📊 Progreso:        {summary['progress_pct']:.1f}%

PRÓXIMOS PASOS (Orden de Prioridad)
───────────────────────────────────

1. CRÍTICO:
   □ Probar con MovieLens 25M o 32M
   □ Ajustar experimentalmente minReliableCommon, lambda y maxBoost
   □ Medir calidad de recomendación con métricas offline

2. IMPORTANTE:
   □ Comparar rankings con y sin influencer
   □ Benchmarking con distintos tamaños de dataset
   □ Exportar resultados a CSV para análisis

3. DESEABLE:
   □ Aceleración CUDA
   □ Visualizaciones gráficas
   □ Análisis de comunidades

RECURSOS DISPONIBLES
────────────────────
✓ GPU: RTX 4050 (12GB VRAM)
✓ Lenguajes: C++17, CUDA, Python 3.10+
✓ Dataset: MovieLens 25M disponible
✓ Framework: pybind11 (Python bindings)

CONTACTO / RECURSOS
──────────────────
📖 Documentación: README.md
📊 Requisitos: python requirements_tracker.py
⚙️  Compilar: cmake --build build
▶️  Ejecutar: python main.py
""")
    print("="*80 + "\n")


def main():
    """Main CLI"""
    if len(sys.argv) > 1:
        # Command line argument
        cmd = sys.argv[1]
        if cmd == "status":
            show_requirements_status()
        elif cmd == "complexity":
            print_complexity_analysis()
        elif cmd == "influencers":
            show_influencers_info()
        elif cmd == "scalability":
            show_scalability_info()
        elif cmd == "architecture":
            show_architecture()
        elif cmd == "summary":
            show_summary()
        else:
            print(f"Comando desconocido: {cmd}")
            print("\nUsos:")
            print("  python cli.py status")
            print("  python cli.py complexity")
            print("  python cli.py influencers")
            print("  python cli.py scalability")
            print("  python cli.py architecture")
            print("  python cli.py summary")
    else:
        # Interactive menu
        while True:
            print_menu()
            choice = input("Selecciona una opción (1-8): ").strip()
            
            if choice == "1":
                show_requirements_status()
            elif choice == "2":
                print_complexity_analysis()
            elif choice == "3":
                show_influencers_info()
            elif choice == "4":
                show_scalability_info()
            elif choice == "5":
                print("🔧 Compilar proyecto...")
                os.system("cd .. && cmake --build build")
            elif choice == "6":
                print("▶️  Ejecutar programa principal...")
                os.system("python main.py")
            elif choice == "7":
                show_architecture()
            elif choice == "8":
                print("¡Hasta luego! 👋")
                break
            else:
                print("❌ Opción inválida")


if __name__ == "__main__":
    main()
