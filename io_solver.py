import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


def calcular_cpm(actividades_df: pd.DataFrame):
    """
    Calcula ES, EF, LS, LF, holgura y ruta crítica a partir de un DataFrame
    con columnas: Actividad, Duracion, Predecesoras.
    """
    nodos = {}
    for _, row in actividades_df.iterrows():
        act = str(row["Actividad"]).strip()
        if not act:
            continue
        dur = float(row["Duracion"])
        preds_raw = str(row["Predecesoras"]).strip()
        if preds_raw in ("", "-", "ninguna", "none", "nan", "NaN"):
            preds = []
        else:
            preds = [p.strip() for p in preds_raw.replace(";", ",").split(",") if p.strip()]
        nodos[act] = {
            "duracion": dur,
            "predecesoras": preds,
            "sucesoras": [],
            "es": 0.0,
            "ef": 0.0,
            "ls": 0.0,
            "lf": 0.0,
            "holgura": 0.0,
            "critica": False,
        }

    # Validar predecesoras y construir sucesoras
    for act, data in nodos.items():
        for p in data["predecesoras"]:
            if p not in nodos:
                raise ValueError(f"La predecesora '{p}' de la actividad '{act}' no existe.")
            nodos[p]["sucesoras"].append(act)

    # Orden topológico para detectar ciclos y recorrer en orden correcto
    grafo = nx.DiGraph()
    for act, data in nodos.items():
        grafo.add_node(act)
        for p in data["predecesoras"]:
            grafo.add_edge(p, act)

    if not nx.is_directed_acyclic_graph(grafo):
        raise ValueError("Existe un ciclo entre las actividades. Revisa las predecesoras.")

    orden_topologico = list(nx.topological_sort(grafo))

    # Pase hacia adelante (ES y EF)
    for act in orden_topologico:
        preds = nodos[act]["predecesoras"]
        es = max((nodos[p]["ef"] for p in preds), default=0.0)
        ef = es + nodos[act]["duracion"]
        nodos[act]["es"] = es
        nodos[act]["ef"] = ef

    duracion_proyecto = max((nodos[a]["ef"] for a in nodos), default=0.0)

    # Pase hacia atrás (LF y LS)
    for act in reversed(orden_topologico):
        sucs = nodos[act]["sucesoras"]
        lf = min((nodos[s]["ls"] for s in sucs), default=duracion_proyecto)
        ls = lf - nodos[act]["duracion"]
        holgura = ls - nodos[act]["es"]
        nodos[act]["lf"] = lf
        nodos[act]["ls"] = ls
        nodos[act]["holgura"] = holgura
        nodos[act]["critica"] = abs(holgura) < 1e-9

    # Construir tabla de resultados
    filas = []
    for act in orden_topologico:
        d = nodos[act]
        filas.append({
            "Actividad": act,
            "Duración": d["duracion"],
            "Predecesoras": ", ".join(d["predecesoras"]) if d["predecesoras"] else "-",
            "ES": d["es"],
            "EF": d["ef"],
            "LS": d["ls"],
            "LF": d["lf"],
            "Holgura": d["holgura"],
            "Ruta Crítica": "Sí" if d["critica"] else "No",
        })

    resultados_df = pd.DataFrame(filas)
    return resultados_df, duracion_proyecto, nodos


def graficar_red_cpm(nodos: dict):
    """Genera un gráfico de red CPM resaltando las actividades críticas."""
    g = nx.DiGraph()
    for act, d in nodos.items():
        g.add_node(act)
        for p in d["predecesoras"]:
            g.add_edge(p, act)

    niveles = {}
    for act, d in nodos.items():
        nivel = int(round(d["es"]))
        niveles.setdefault(nivel, []).append(act)

    pos = {}
    niveles_ordenados = sorted(niveles.keys())
    for col_idx, nivel in enumerate(niveles_ordenados):
        acts_en_nivel = sorted(niveles[nivel])
        total = len(acts_en_nivel)
        for row_idx, act in enumerate(acts_en_nivel):
            y = (total - 1) / 2.0 - row_idx
            pos[act] = (col_idx * 2.5, y * 1.8)

    if len(set(x for x, _ in pos.values())) <= 1 and len(pos) > 1:
        pos = nx.spring_layout(g, seed=42)

    colores_nodos = [
        "#e74c3c" if nodos[n]["critica"] else "#4a90e2"
        for n in g.nodes()
    ]

    aristas_criticas = [
        (u, v) for u, v in g.edges()
        if nodos[u]["critica"] and nodos[v]["critica"]
    ]
    aristas_normales = [
        (u, v) for u, v in g.edges()
        if (u, v) not in aristas_criticas
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    nx.draw_networkx_nodes(
        g, pos, ax=ax, node_color=colores_nodos, node_size=1400, edgecolors="#222222", linewidths=1.5
    )
    nx.draw_networkx_edges(
        g, pos, ax=ax, edgelist=aristas_normales, edge_color="#888888",
        arrows=True, arrowsize=18, width=1.5, connectionstyle="arc3,rad=0.05"
    )
    nx.draw_networkx_edges(
        g, pos, ax=ax, edgelist=aristas_criticas, edge_color="#e74c3c",
        arrows=True, arrowsize=20, width=2.8, connectionstyle="arc3,rad=0.05"
    )

    etiquetas = {
        act: f"{act}\n({int(d['duracion']) if d['duracion'].is_integer() else d['duracion']})"
        for act, d in nodos.items()
    }
    nx.draw_networkx_labels(g, pos, labels=etiquetas, ax=ax, font_color="white", font_weight="bold", font_size=9)

    ax.set_title("Diagrama de Red CPM (Rojo = Ruta Crítica)", fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="IO SOLVER - Ruta Crítica (CPM)", layout="wide")
    st.title("IO SOLVER — Método de la Ruta Crítica (CPM)")
    st.write("Ingresa las actividades, su duración y sus predecesoras para calcular ES, EF, LS, LF, holgura y la ruta crítica.")

    datos_iniciales = pd.DataFrame([
        {"Actividad": "A", "Duracion": 4.0, "Predecesoras": "-"},
        {"Actividad": "B", "Duracion": 3.0, "Predecesoras": "A"},
        {"Actividad": "C", "Duracion": 2.0, "Predecesoras": "A"},
        {"Actividad": "D", "Duracion": 5.0, "Predecesoras": "B"},
        {"Actividad": "E", "Duracion": 4.0, "Predecesoras": "C"},
        {"Actividad": "F", "Duracion": 3.0, "Predecesoras": "D, E"},
    ])

    st.subheader("1. Tabla de actividades")
    actividades_df = st.data_editor(
        datos_iniciales,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Actividad": st.column_config.TextColumn("Actividad", required=True),
            "Duracion": st.column_config.NumberColumn("Duración", min_value=0.0, step=0.5, required=True),
            "Predecesoras": st.column_config.TextColumn("Predecesoras (separadas por coma o '-')"),
        },
    )

    if st.button("Calcular Ruta Crítica", type="primary"):
        try:
            resultados_df, duracion_total, nodos = calcular_cpm(actividades_df)

            st.subheader("2. Resultados del proyecto")
            ruta_acts = resultados_df.loc[resultados_df["Ruta Crítica"] == "Sí", "Actividad"].tolist()

            col1, col2 = st.columns(2)
            col1.metric("Duración total del proyecto", f"{duracion_total:g}")
            col2.metric("Ruta crítica", " → ".join(ruta_acts) if ruta_acts else "No definida")

            st.dataframe(resultados_df, use_container_width=True, hide_index=True)

            st.subheader("3. Gráfico de red")
            fig = graficar_red_cpm(nodos)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Error al calcular CPM: {e}")


if __name__ == "__main__":
    main()
