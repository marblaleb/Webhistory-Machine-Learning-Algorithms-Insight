import hashlib
import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.express as px
import streamlit as st

from src import association, cluster_engine, markov_engine, nlp_engine, preprocessing

st.set_page_config(page_title="WebHistory Insight Engine", layout="wide")

_MODELS_DIR = Path(__file__).parent / 'models'

# ── Utilidades de caché ────────────────────────────────────────────────────────

def _compute_hash(file_bytes: bytes, n_clusters: int = 0, min_support: float = 0.0, min_confidence: float = 0.0) -> str:
    tag = f"{n_clusters}_{min_support:.4f}_{min_confidence:.4f}"
    return hashlib.md5(file_bytes + tag.encode()).hexdigest()[:16]


def _model_paths(csv_hash: str) -> dict:
    return {
        'nlp':     str(_MODELS_DIR / f'{csv_hash}_nlp.pkl'),
        'cluster': str(_MODELS_DIR / f'{csv_hash}_cluster.pkl'),
        'markov':  str(_MODELS_DIR / f'{csv_hash}_markov.pkl'),
        'assoc':   str(_MODELS_DIR / f'{csv_hash}_assoc.pkl'),
    }


def _all_cached(paths: dict) -> bool:
    return all(os.path.exists(p) for p in paths.values())


def _train_all(df, n_clusters, min_support, min_confidence, paths):
    _MODELS_DIR.mkdir(exist_ok=True)
    bar = st.progress(0, text="Entrenando NLP…")

    nlp_result = nlp_engine.train(df, n_clusters=n_clusters)
    nlp_engine.save(nlp_result, paths['nlp'])
    bar.progress(25, text="Entrenando clustering…")

    cluster_result = cluster_engine.train(df)
    cluster_engine.save(cluster_result, paths['cluster'])
    bar.progress(50, text="Entrenando Markov…")

    markov_result = markov_engine.train(df)
    markov_engine.save(markov_result, paths['markov'])
    bar.progress(75, text="Calculando reglas…")

    assoc_result = association.train(df, min_support=min_support, min_confidence=min_confidence)
    association.save(assoc_result, paths['assoc'])
    bar.progress(100, text="¡Listo!")

    return nlp_result, cluster_result, markov_result, assoc_result


def _load_all(paths):
    return (
        nlp_engine.load(paths['nlp']),
        cluster_engine.load(paths['cluster']),
        markov_engine.load(paths['markov']),
        association.load(paths['assoc']),
    )


def _apply_results(df, nlp_result, cluster_result):
    df = df.copy()
    assert len(nlp_result['labels']) == len(df), \
        f"NLP label count ({len(nlp_result['labels'])}) != DataFrame rows ({len(df)})"
    df['topic'] = nlp_result['labels']
    df['topic_name'] = df['topic'].map(nlp_result['topic_labels'])
    df['routine_cluster'] = cluster_result['routine_labels']
    df['is_anomaly'] = cluster_result['anomaly_labels'] == -1
    return df


# ── Pestañas ───────────────────────────────────────────────────────────────────

def render_overview(df: pd.DataFrame) -> None:
    st.header("📊 Resumen General")

    domain_counts = df.groupby('domain')['visitCount'].sum()
    top_domain = domain_counts.idxmax() if not domain_counts.empty else "N/A"
    total_visits = int(df['visitCount'].sum())
    active_days = df['datetime'].dt.date.nunique()
    typed_ratio = round(df['typedCount'].sum() / max(df['visitCount'].sum(), 1) * 100, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sitio más visitado", top_domain)
    c2.metric("Total de visitas", f"{total_visits:,}")
    c3.metric("Días activos", active_days)
    c4.metric("% URLs tipeadas", f"{typed_ratio}%")

    st.subheader("Top 10 dominios")
    top10 = (
        df.groupby('domain')['visitCount'].sum()
        .sort_values(ascending=False).head(10).reset_index()
    )
    st.dataframe(top10, use_container_width=True)

    st.subheader("Distribución de transiciones")
    trans = df['transition'].value_counts().reset_index()
    trans.columns = ['transition', 'count']
    fig = px.pie(trans, values='count', names='transition', hole=0.4)
    st.plotly_chart(fig, use_container_width=True)


def render_evolution(df: pd.DataFrame, nlp_result: dict) -> None:
    st.header("📈 Evolución de Intereses")

    # Cast nullable Int64 week to float64 for clean groupby behaviour
    df = df.copy()
    df['week'] = df['week'].astype('float64')

    period = st.radio("Agrupar por", ["Mes", "Semana"], horizontal=True)
    period_col = 'month' if period == "Mes" else 'week'
    period_label = 'Mes' if period == "Mes" else 'Semana'

    agg = (
        df.groupby([period_col, 'topic_name'])
        .size()
        .reset_index(name='visitas')
    )
    total_per_period = agg.groupby(period_col)['visitas'].transform('sum')
    agg['porcentaje'] = (agg['visitas'] / total_per_period * 100).round(1)

    fig = px.area(
        agg,
        x=period_col,
        y='porcentaje',
        color='topic_name',
        labels={period_col: period_label, 'porcentaje': '% de visitas', 'topic_name': 'Tema'},
        title=f"Distribución de temas por {period_label.lower()}",
    )
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Etiquetas de temas generadas automáticamente")
    labels_df = pd.DataFrame(
        nlp_result['topic_labels'].items(), columns=['ID Tema', 'Palabras clave']
    )
    st.dataframe(labels_df, use_container_width=True)


def render_routines(df: pd.DataFrame) -> None:
    st.header("🕐 Rutinas y Anomalías")

    pivot = (
        df.groupby(['hour', 'day_of_week'])
        .size()
        .reset_index(name='visitas')
    )
    day_names = {0:'Lun',1:'Mar',2:'Mié',3:'Jue',4:'Vie',5:'Sáb',6:'Dom'}
    pivot['día'] = pivot['day_of_week'].map(day_names)

    fig = px.density_heatmap(
        pivot,
        x='día',
        y='hour',
        z='visitas',
        category_orders={'día': list(day_names.values())},
        labels={'hour': 'Hora', 'visitas': 'Visitas'},
        title='Mapa de calor: actividad por hora y día',
        color_continuous_scale='Blues',
    )
    fig.update_yaxes(autorange='reversed')

    anomalies = df[df['is_anomaly']]
    if not anomalies.empty:
        anom_pivot = (
            anomalies.groupby(['hour', 'day_of_week'])
            .size()
            .reset_index(name='count')
        )
        anom_pivot['día'] = anom_pivot['day_of_week'].map(day_names)
        fig.add_scatter(
            x=anom_pivot['día'],
            y=anom_pivot['hour'],
            mode='markers',
            marker=dict(color='red', size=10, symbol='x'),
            name='Anomalía',
        )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🔴 Top 10 momentos anómalos")
    if anomalies.empty:
        st.write("No se detectaron anomalías con los parámetros actuales.")
    else:
        top_anomalies = (
            anomalies[['datetime', 'domain', 'title', 'visitCount']]
            .sort_values('visitCount', ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
        st.dataframe(top_anomalies, use_container_width=True)


def render_oracle(df: pd.DataFrame, markov_result: dict) -> None:
    st.header("🔮 El Oráculo")
    st.write("Selecciona un dominio y una hora para predecir tu próxima visita.")

    all_domains = sorted(df['domain'].unique().tolist())
    col1, col2 = st.columns(2)
    with col1:
        base_domain = st.selectbox("Dominio base", all_domains)
    with col2:
        hour = st.slider("Hora del día", 0, 23, 14, key="oracle_hour")

    predictions = markov_engine.predict_next(markov_result, base_domain, hour, top_n=3)

    if not predictions:
        st.warning(f"No hay datos suficientes de transiciones desde **{base_domain}**.")
        return

    band = "mañana" if 6 <= hour < 12 else ("tarde" if 12 <= hour < 20 else "noche")
    st.info(f"A las **{hour:02d}:00h** ({band}), tras visitar **{base_domain}**, probablemente irás a:")

    pred_df = pd.DataFrame(predictions, columns=['Dominio', 'Probabilidad'])
    pred_df['Probabilidad (%)'] = (pred_df['Probabilidad'] * 100).round(1)

    fig = px.bar(
        pred_df,
        x='Probabilidad (%)',
        y='Dominio',
        orientation='h',
        text='Probabilidad (%)',
        color='Probabilidad (%)',
        color_continuous_scale='Teal',
    )
    fig.update_traces(texttemplate='%{text}%', textposition='outside')
    fig.update_layout(showlegend=False, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)


def render_combos(assoc_result: dict) -> None:
    st.header("🔗 Combos de Pestañas")

    rules = assoc_result['rules']
    if rules.empty:
        st.warning(
            "No se encontraron reglas con los parámetros actuales. "
            "Prueba a reducir el soporte mínimo en la barra lateral."
        )
        return

    rules_display = rules.copy()
    rules_display['antecedents'] = rules_display['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    rules_display['consequents'] = rules_display['consequents'].apply(lambda x: ', '.join(sorted(x)))
    rules_display = rules_display[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    rules_display.columns = ['Si visitas', 'Luego sueles ir a', 'Soporte', 'Confianza', 'Lift']

    st.subheader(f"📋 {len(rules_display)} reglas encontradas")
    st.dataframe(rules_display.round(3), use_container_width=True)

    st.subheader("🕸️ Red de dominios relacionados")
    G = nx.DiGraph()
    for _, row in rules.iterrows():
        for ant in row['antecedents']:
            for cons in row['consequents']:
                if G.has_edge(ant, cons):
                    G[ant][cons]['weight'] += row['lift']
                else:
                    G.add_edge(ant, cons, weight=row['lift'])

    if G.number_of_edges() == 0:
        st.write("No hay suficientes conexiones para el grafo.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    pos = nx.spring_layout(G, seed=42)
    weights = [G[u][v]['weight'] for u, v in G.edges()]
    max_w = max(weights) if weights else 1
    norm_weights = [2 + 4 * (w / max_w) for w in weights]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=800, node_color='#4A90D9', alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_color='white', font_weight='bold')
    nx.draw_networkx_edges(
        G, pos, ax=ax, width=norm_weights, edge_color='#888', arrows=True,
        arrowsize=15, connectionstyle='arc3,rad=0.1'
    )
    ax.axis('off')
    ax.set_title("Grosor de arista = Lift de la regla", fontsize=10)
    st.pyplot(fig)
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    st.title("🔍 WebHistory Insight Engine")

    with st.sidebar:
        st.header("⚙️ Configuración")
        uploaded_file = st.file_uploader("Cargar historial CSV", type=['csv'])
        n_clusters = st.slider("Temas NLP (K-Means)", 3, 12, 6)
        min_support = st.slider("Soporte mínimo (FP-Growth)", 0.01, 0.20, 0.02, 0.01)
        min_confidence = st.slider("Confianza mínima (FP-Growth)", 0.1, 1.0, 0.5, 0.05)
        retrain = st.button("🔄 Reentrenar modelos")

    if uploaded_file is None:
        st.info("Carga tu historial de navegación en formato CSV para comenzar.")
        return

    file_bytes = uploaded_file.read()
    csv_hash = _compute_hash(file_bytes, n_clusters, min_support, min_confidence)
    st.sidebar.caption(f"Hash CSV: `{csv_hash}`")

    try:
        df_raw = pd.read_csv(io.BytesIO(file_bytes))
        df = preprocessing.enrich(preprocessing.validate(df_raw))
    except Exception as exc:
        st.error(f"Error al procesar el CSV: {exc}")
        return

    paths = _model_paths(csv_hash)

    if retrain or not _all_cached(paths):
        nlp_r, cl_r, mk_r, as_r = _train_all(df, n_clusters, min_support, min_confidence, paths)
        st.sidebar.success("Modelos entrenados y guardados.")
    else:
        nlp_r, cl_r, mk_r, as_r = _load_all(paths)
        st.sidebar.success("Modelos cargados desde caché.")

    df = _apply_results(df, nlp_r, cl_r)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Resumen General",
        "📈 Evolución de Intereses",
        "🕐 Rutinas y Anomalías",
        "🔮 El Oráculo",
        "🔗 Combos de Pestañas",
    ])

    with tab1:
        render_overview(df)
    with tab2:
        render_evolution(df, nlp_r)
    with tab3:
        render_routines(df)
    with tab4:
        render_oracle(df, mk_r)
    with tab5:
        render_combos(as_r)


if __name__ == "__main__":
    main()
