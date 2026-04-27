import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import random
import time

# Importar tu sistema real
from main import RecommendationSystem
import cuda_rec_engine

st.set_page_config(page_title="K-NN Network & Analytics", layout="wide")

# --- 1. INICIALIZAR EL MOTOR CUDA (CACHE) ---
@st.cache_resource
def get_system():
    sys = RecommendationSystem("../data/ratings.csv", "../data/movies.csv")
    sys.load_data()
    return sys

try:
    system = get_system()
except Exception as e:
    st.error(f"Error cargando el motor: {e}")
    st.stop()

# --- 2. UI Y CONTROLES SUPERIORES ---
st.title("Analítica de Red K-NN e Influencia Social")

col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1, 1, 1, 1.5])
target_user = col_ctrl1.number_input("Usuario (ID)", min_value=1, max_value=600, value=10)
k_val = col_ctrl2.slider("Vecinos (K)", 3, 15, 5)
metric = col_ctrl3.selectbox("Métrica", ["euclidean", "manhattan", "cosine", "pearson"])
paso = col_ctrl4.slider("Paso del Algoritmo", 1, 6, 1, format="Paso %d")

# Opciones exclusivas para el Paso 6
tipo_producto = "Producto Existente"
if paso == 6:
    st.sidebar.header("Campaña de Influencer")
    st.sidebar.info("Configura cómo el influencer afectará a la red.")
    tipo_producto = st.sidebar.radio(
        "Estrategia de Mercado:", 
        ["Producto Existente", "Nuevo Producto (Lanzamiento)"]
    )

# --- 3. EXTRACCIÓN DINÁMICA DE DATOS (CUDA) Y BENCHMARKING ---

# Usamos @st.cache_resource porque los objetos que devuelve Pybind11 (C++) 
# a veces no se pueden "serializar" con el cache_data normal.
@st.cache_resource(show_spinner=False)
def obtener_recomendaciones(t_user, k, metrica):
    vecinos = cuda_rec_engine.find_knn(system.user_ratings, t_user, k, metrica)
    recomendaciones = system.run_recommendation_workflow(
        t_user, k, top_n=5, threshold=3.0, metric=metrica
    )
    return vecinos, recomendaciones

start_time = time.time()

# Llamamos a la función con caché. Si mueves el slider de "Pasos", 
# esto tomará 0.0 milisegundos porque ya está en memoria.
neighbors, recs = obtener_recomendaciones(target_user, k_val, metric)

end_time = time.time()
latency_ms = (end_time - start_time) * 1000

knn_ids = [n.userId for n in neighbors]
ruido_ids = random.sample([i for i in range(1, 1000) if i not in knn_ids and i != target_user], 10)
pelicula_mala_id = -999

# --- Lógica del Influencer (Propagación y Recomendación) ---

# Verificamos si ya creamos a la influencer en esta sesión
if 'influencer_generado' not in st.session_state:
    # 1. Crear a la influencer
    st.session_state.influencer_generado = system.influencer_manager.create_influencer(
        "Taylor Swift", ["Music", "Drama"], 0.9, 5000
    )
    # 2. Agregar sus ratings a la estructura principal
    system.influencer_manager.add_influencer_to_user_ratings(
        st.session_state.influencer_generado.userId, 
        system.user_ratings, 
        cuda_rec_engine
    )
    # 3. ¡PASO VITAL! Sincronizar la GPU (VRAM) UNA SOLA VEZ
    cuda_rec_engine.init_cuda_engine(system.user_ratings)

# Extraemos la influencer de la memoria de la sesión
influencer = st.session_state.influencer_generado

# Esto ahora se ejecuta ultra-rápido gracias a la GPU, así que podemos dejarlo libre
impacto_prop = system.influencer_manager.propagate_influence(
    influencer.userId, system.user_ratings, cuda_rec_engine
)

if tipo_producto == "Nuevo Producto (Lanzamiento)":
    promo_data = system.influencer_manager.recommend_new_product(influencer.userId, system.movies_df, 4.0)
else:
    promo_data = system.influencer_manager.recommend_existing_product(influencer.userId, system.movies_df, 4.0)

promoted_products = promo_data['recommendations'][:1] if promo_data.get('recommendations') else []
pelicula_promo_id = int(promoted_products[0].get('movieId', 999999)) if promoted_products else None
pelicula_promo_title = promoted_products[0].get('title', "Desconocido") if promoted_products else ""

if recs and promoted_products:
    adjusted_recs = system.influencer_manager.apply_influence_to_recommendations(
        influencer.userId, target_user, recs, promoted_products, system.user_ratings, top_n=5
    )
else:
    adjusted_recs = {"recommendations": [], "similarity": 0.0, "isAffected": False}

# --- 4. FUNCIÓN GENERADORA DEL GRAFO PYVIS ---
def generar_grafo_dinamico(step, target, knn, ruido, recomendaciones):
    net = Network(height='600px', width='100%', bgcolor='#0e1117', font_color='white', directed=False)
    net.force_atlas_2based()

    net.add_node(target, label=f"User {target}\n(Objetivo)", shape="star", size=30, color="#FFD700")

    if step >= 1:
        for n in ruido:
            if step == 1:
                net.add_node(n, label=f"U-{n}", shape="dot", size=10, color="#555555")
                net.add_edge(target, n, color="#333333", dashes=True)
        
        for n_obj in neighbors:
            u_id = n_obj.userId
            color = "#00ff88" if step >= 2 else "#aaaaaa"
            net.add_node(u_id, label=f"U-{u_id}\n(Sim: {n_obj.score:.2f})", shape="dot", size=15, color=color)
            net.add_edge(target, u_id, color=color, value=2 if step >=2 else 1)

    if step >= 3:
        for r in recomendaciones:
            net.add_node(r.movieId, label=r.title[:15]+"...", shape="box", color="#1f77b4", font={"color": "white"})
        if step == 3:
            net.add_node(pelicula_mala_id, label="The Room (2.1)", shape="box", color="#d62728", font={"color": "white"})

        for r in recomendaciones:
            vistos_por = random.sample(knn_ids, min(2, len(knn_ids)))
            for v in vistos_por:
                net.add_edge(v, r.movieId, color="#444444")
        if step == 3:
            net.add_edge(knn_ids[0], pelicula_mala_id, color="#444444")

    if step >= 5:
        for r in recomendaciones:
            net.add_edge(target, r.movieId, label=f"Pred: {r.predictedRating:.1f}", color="#FFD700", value=3)

    if step >= 6 and promoted_products:
        net.add_node("inf", label=f"{influencer.username}", shape="diamond", size=25, color="#b000ff")
        net.add_edge("inf", target, label="Influye", color="#b000ff", dashes=True)
        vecinos_afectados = random.sample(knn_ids, min(2, len(knn_ids)))
        for va in vecinos_afectados:
            net.add_edge("inf", va, color="#b000ff", dashes=True)

        if tipo_producto == "Nuevo Producto (Lanzamiento)":
            net.add_node(pelicula_promo_id, label=f"NUEVO:\n{pelicula_promo_title[:15]}", shape="box", color="#ff0088", font={"color": "white"})
            net.add_edge("inf", pelicula_promo_id, label="Lanza", color="#ff0088", value=5)
            net.add_edge(target, pelicula_promo_id, label="Adoptado", color="#ff0088", dashes=True)
        else:
            if pelicula_promo_id in [r.movieId for r in recomendaciones]:
                net.get_node(pelicula_promo_id)["color"] = "#00ff88"
                net.add_edge("inf", pelicula_promo_id, label="Promociona", color="#b000ff", value=5)
            else:
                net.add_node(pelicula_promo_id, label=f"TOP:\n{pelicula_promo_title[:15]}", shape="box", color="#00ff88", font={"color": "white"})
                net.add_edge("inf", pelicula_promo_id, label="Impulsa", color="#b000ff", value=5)
                net.add_edge(target, pelicula_promo_id, label="Descubre", color="#00ff88")

    net.set_options("""
    var options = { "physics": { "forceAtlas2Based": { "gravitationalConstant": -50, "springLength": 100, "springConstant": 0.08 }, "minVelocity": 0.75, "solver": "forceAtlas2Based" } }
    """)
    return net.generate_html()

# --- 5. RENDERIZADO DUAL ---
col_izq, col_der = st.columns([1.5, 1])

with col_izq:
    html_grafo = generar_grafo_dinamico(paso, target_user, knn_ids, ruido_ids, recs)
    components.html(html_grafo, height=620)

with col_der:
    st.subheader("Analítica del Motor")
    
    # Nuevo: Métrica de Velocidad siempre visible
    st.metric("Tiempo de Procesamiento CUDA", f"{latency_ms:.2f} ms", f"K={k_val} | O(N log K)")
    st.divider()
    
    if paso in [1, 2]:
        st.write(f"**Distribución de Similitud ({metric.upper()})**")
        df_knn = pd.DataFrame([{"Vecino": f"U-{n.userId}", "Distancia/Similitud": n.score} for n in neighbors])
        fig = px.bar(df_knn, x="Distancia/Similitud", y="Vecino", orientation='h', template="plotly_dark", color="Distancia/Similitud", color_continuous_scale="greens")
        st.plotly_chart(fig, width='stretch')

    elif paso in [3, 4, 5]:
        st.write("**Top Recomendaciones: Rating vs Incertidumbre**")
        st.caption("Las barras de error muestran el Error Estándar (SE). Colores cálidos = Mayor Varianza (Menos confiable).")
        if len(recs) > 0:
            # Reestructurado a un gráfico de barras con error_x para nivel profesional
            df_recs = pd.DataFrame([{
                "Título": r.title[:25], 
                "Rating Predicho": r.predictedRating, 
                "Error Estándar": r.standardError,
                "Varianza": r.variance,
                "Votos": r.neighborVotes
            } for r in recs])
            
            fig = px.bar(df_recs.sort_values("Rating Predicho"), 
                         x="Rating Predicho", y="Título", orientation='h',
                         error_x="Error Estándar", color="Varianza",
                         hover_data=["Votos"], template="plotly_dark",
                         color_continuous_scale="Inferno_r")
            
            fig.update_layout(xaxis_title="Score Predicho (0-5)", yaxis_title="")
            st.plotly_chart(fig, width='stretch')
        else:
            st.warning("No hay suficientes recomendaciones para graficar.")

    elif paso == 6:
        st.write("**Métricas de Propagación en la Red**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Usuarios Alcanzados", f"{impacto_prop['affectedUsersCount']:,}")
        c2.metric("Impacto Global", f"{impacto_prop['totalImpact']:.2f}")
        c3.metric("Alineación Usr.", f"{adjusted_recs['similarity']:.2f}")
        
        st.write("Comparativa de Rankings:")
        df_adj = pd.DataFrame(adjusted_recs['recommendations'])
        if not df_adj.empty:
            fig = go.Figure()
            fig.add_trace(go.Bar(name='Base (Orgánico)', x=df_adj['title'], y=df_adj['baseScore'], marker_color='#30363d'))
            fig.add_trace(go.Bar(name='Boost Social', x=df_adj['title'], y=df_adj['influenceBoost'], marker_color='#b000ff' if tipo_producto == "Producto Existente" else '#ff0088'))
            fig.update_layout(barmode='stack', template="plotly_dark", yaxis_title="Score Acumulado")
            st.plotly_chart(fig, width='stretch')

            
        else:
            st.warning("El influencer no generó un impacto suficiente para alterar el Top 5.")


# <--- FIN DEL BLOQUE 'with col_der:'. Asegúrate de que el código de abajo no tenga sangría.

# --- 6. ENTREGA FINAL AL USUARIO (DELIVERY) ---
st.divider()
st.header(f"Catálogo Final Recomendado para el Usuario {target_user}")

# Lógica para determinar qué lista mostrar (Orgánica vs Influenciada)
final_list = []
if paso == 6 and not pd.DataFrame(adjusted_recs['recommendations']).empty:
    st.info("Mostrando recomendaciones **Ajustadas por Influencia Social**.")
    for rec in adjusted_recs['recommendations']:
        final_list.append({
            "Película": rec['title'],
            "Rating Final": round(rec['finalScore'], 2),
            "Origen": rec['source'],
            "Posición": rec['afterPosition']
        })
else:
    if paso >= 5:
        st.info("Mostrando recomendaciones **Orgánicas (K-NN Puro)**.")
        for i, r in enumerate(recs[:5], 1):
            final_list.append({
                "Película": r.title,
                "Rating Final": round(r.predictedRating, 2),
                "Origen": "K-NN Algoritmo",
                "Posición": i
            })
    else:
        st.warning("Avanza hasta el Paso 5 o 6 para generar las recomendaciones finales.")

# Mostrar tarjetas y tabla si hay datos
if final_list:
    df_final = pd.DataFrame(final_list)
    
    # Mostrar el Top 3 como "Tarjetas" destacadas
    st.subheader("Top 3 Destacados")
    c1, c2, c3 = st.columns(3)
    top_cols = [c1, c2, c3]
    
    for idx, row in df_final.head(3).iterrows():
        with top_cols[idx]:
            # Diferenciar visualmente si viene de un influencer
            if row['Origen'] != "K-NN Algoritmo":
                st.success(f"{row['Película']}\n\nRating: {row['Rating Final']} ({row['Origen']})")
            else:
                st.info(f"#{idx+1} {row['Película']}\n\nRating: {row['Rating Final']}")

    # Mostrar la tabla completa
    st.write("Lista completa para el sistema de interfaz:")
    st.dataframe(df_final, use_container_width=True)

    # Botón de exportación para el equipo de Datos
    csv = df_final.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Descargar Recomendaciones (CSV)",
        data=csv,
        file_name=f'recomendaciones_usuario_{target_user}.csv',
        mime='text/csv',
    )