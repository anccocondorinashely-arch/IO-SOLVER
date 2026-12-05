import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.optimize import linprog


MODULOS = [
    ("Inicio", "00", "ESPACIO DE TRABAJO", "Acceso directo a los módulos de optimización, redes y proyectos."),
    ("Método gráfico", "01", "PROGRAMACIÓN LINEAL", "Maximiza o minimiza con 2 variables y muestra los vértices factibles."),
    ("Simplex / Gran M", "02", "PROGRAMACIÓN LINEAL", "Resuelve modelos lineales y muestra valores óptimos de variables."),
    ("Transporte", "03", "DISTRIBUCIÓN", "Asigna envíos de orígenes a destinos minimizando el costo total."),
    ("Asignación", "04", "ASIGNACIÓN", "Empareja recursos y tareas al menor costo o tiempo posible."),
    ("Flujo máximo", "05", "MODELOS DE REDES", "Calcula el flujo máximo desde un nodo fuente hasta un sumidero."),
    ("Ruta más corta", "06", "MODELOS DE REDES", "Encuentra el camino de menor costo o distancia entre dos nodos."),
    ("Árbol de expansión mínima", "07", "MODELOS DE REDES", "Conecta todos los nodos con el menor peso total sin formar ciclos."),
    ("Ruta crítica (CPM)", "08", "PROYECTOS", "Calcula ES, EF, LS, LF, holguras, ruta crítica y gráfico de red."),
]


def aplicar_estilos():
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #f4f6f9;
            color: #162238;
        }
        [data-testid="stSidebar"] {
            background-color: #0e223f;
        }
        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] .stRadio > label {
            color: #94a3b8 !important;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
        }
        .topbar-box {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 10px 18px;
            margin-bottom: 18px;
            font-size: 0.85rem;
        }
        .badge-acad {
            background: #eef2ff;
            color: #1e3a8a;
            font-weight: 700;
            font-size: 0.72rem;
            padding: 4px 10px;
            border-radius: 999px;
            letter-spacing: 0.05em;
        }
        .hero-card {
            background: linear-gradient(120deg, #0e223f 0%, #173663 100%);
            color: #ffffff;
            border-radius: 14px;
            padding: 30px 34px;
            margin-bottom: 22px;
        }
        .hero-tag {
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #93c5fd;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 10px 0;
            color: #ffffff;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #cbd5e1;
            margin: 0;
        }
        .method-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 18px;
            margin-bottom: 12px;
            min-height: 148px;
        }
        .method-cat {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #2563eb;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .method-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 6px;
        }
        .method-desc {
            font-size: 0.85rem;
            color: #475569;
            line-height: 1.4;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def calcular_cpm(actividades_df: pd.DataFrame):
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

    for act, data in nodos.items():
        for p in data["predecesoras"]:
            if p not in nodos:
                raise ValueError(f"La predecesora '{p}' de la actividad '{act}' no existe.")
            nodos[p]["sucesoras"].append(act)

    grafo = nx.DiGraph()
    for act, data in nodos.items():
        grafo.add_node(act)
        for p in data["predecesoras"]:
            grafo.add_edge(p, act)

    if not nx.is_directed_acyclic_graph(grafo):
        raise ValueError("Existe un ciclo entre las actividades. Revisa las predecesoras.")

    orden_topologico = list(nx.topological_sort(grafo))

    for act in orden_topologico:
        preds = nodos[act]["predecesoras"]
        es = max((nodos[p]["ef"] for p in preds), default=0.0)
        ef = es + nodos[act]["duracion"]
        nodos[act]["es"] = es
        nodos[act]["ef"] = ef

    duracion_proyecto = max((nodos[a]["ef"] for a in nodos), default=0.0)

    for act in reversed(orden_topologico):
        sucs = nodos[act]["sucesoras"]
        lf = min((nodos[s]["ls"] for s in sucs), default=duracion_proyecto)
        ls = lf - nodos[act]["duracion"]
        holgura = ls - nodos[act]["es"]
        nodos[act]["lf"] = lf
        nodos[act]["ls"] = ls
        nodos[act]["holgura"] = holgura
        nodos[act]["critica"] = abs(holgura) < 1e-9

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

    return pd.DataFrame(filas), duracion_proyecto, nodos


def graficar_red_cpm(nodos: dict):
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
    for col_idx, nivel in enumerate(sorted(niveles.keys())):
        acts_en_nivel = sorted(niveles[nivel])
        total = len(acts_en_nivel)
        for row_idx, act in enumerate(acts_en_nivel):
            y = (total - 1) / 2.0 - row_idx
            pos[act] = (col_idx * 2.5, y * 1.8)

    if len(set(x for x, _ in pos.values())) <= 1 and len(pos) > 1:
        pos = nx.spring_layout(g, seed=42)

    colores_nodos = ["#e74c3c" if nodos[n]["critica"] else "#1d4ed8" for n in g.nodes()]
    aristas_criticas = [(u, v) for u, v in g.edges() if nodos[u]["critica"] and nodos[v]["critica"]]
    aristas_normales = [(u, v) for u, v in g.edges() if (u, v) not in aristas_criticas]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colores_nodos, node_size=1400, edgecolors="#0f172a", linewidths=1.5)
    nx.draw_networkx_edges(g, pos, ax=ax, edgelist=aristas_normales, edge_color="#94a3b8", arrows=True, arrowsize=18, width=1.6)
    nx.draw_networkx_edges(g, pos, ax=ax, edgelist=aristas_criticas, edge_color="#e74c3c", arrows=True, arrowsize=20, width=2.8)

    etiquetas = {
        act: f"{act}\n({int(d['duracion']) if d['duracion'].is_integer() else d['duracion']})"
        for act, d in nodos.items()
    }
    nx.draw_networkx_labels(g, pos, labels=etiquetas, ax=ax, font_color="white", font_weight="bold", font_size=9)
    ax.set_title("Diagrama de Red CPM (Rojo = Ruta Crítica)", fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    return fig


def render_inicio():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-tag">Plataforma de aprendizaje y cálculo</div>
            <div class="hero-title">Investigación de Operaciones, resuelta paso a paso.</div>
            <p class="hero-sub">Modela tus ejercicios de programación lineal, transporte, redes y ruta crítica con tablas y gráficos.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Abrir Ruta Crítica (CPM) →", type="primary"):
        st.session_state["modulo_activo"] = "Ruta crítica (CPM)"
        st.rerun()

    st.markdown("### Selecciona un método")
    tarjetas = [m for m in MODULOS if m[0] != "Inicio"]
    for i in range(0, len(tarjetas), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(tarjetas):
                nombre, codigo, cat, desc = tarjetas[i + j]
                with col:
                    st.markdown(
                        f"""
                        <div class="method-card">
                            <div class="method-cat">{cat} · {codigo}</div>
                            <div class="method-name">{nombre}</div>
                            <div class="method-desc">{desc}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(f"Abrir {nombre}", key=f"btn_{codigo}", use_container_width=True):
                        st.session_state["modulo_activo"] = nombre
                        st.rerun()


def render_metodo_grafico():
    st.title("Método Gráfico (2 Variables)")
    st.write("Optimiza $Z = c_1 x_1 + c_2 x_2$ con restricciones lineales del tipo $\\le$, $\\ge$ o $=$ y $x_1, x_2 \\ge 0$.")

    c1, c2, c3 = st.columns(3)
    objetivo = c1.selectbox("Objetivo", ["Maximizar", "Minimizar"])
    coef_x1 = c2.number_input("Coeficiente de x₁", value=3.0)
    coef_x2 = c3.number_input("Coeficiente de x₂", value=5.0)

    restr_df = st.data_editor(
        pd.DataFrame([
            {"a1": 1.0, "a2": 0.0, "Signo": "<=", "b": 4.0},
            {"a1": 0.0, "a2": 2.0, "Signo": "<=", "b": 12.0},
            {"a1": 3.0, "a2": 2.0, "Signo": "<=", "b": 18.0},
        ]),
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Signo": st.column_config.SelectboxColumn("Signo", options=["<=", ">=", "="], required=True),
        },
    )

    if st.button("Evaluar región factible", type="primary"):
        lineas = [
            (float(r["a1"]), float(r["a2"]), str(r["Signo"]).strip(), float(r["b"]))
            for _, r in restr_df.iterrows()
        ]
        candidatos = [(0.0, 0.0)]

        for a1, a2, _, b in lineas:
            if abs(a1) > 1e-9:
                candidatos.append((b / a1, 0.0))
            if abs(a2) > 1e-9:
                candidatos.append((0.0, b / a2))

        for i in range(len(lineas)):
            for j in range(i + 1, len(lineas)):
                A = np.array([[lineas[i][0], lineas[i][1]], [lineas[j][0], lineas[j][1]]], dtype=float)
                rhs = np.array([lineas[i][3], lineas[j][3]], dtype=float)
                if abs(np.linalg.det(A)) > 1e-9:
                    x_val, y_val = np.linalg.solve(A, rhs)
                    candidatos.append((float(x_val), float(y_val)))

        def es_factible(x_val, y_val):
            if x_val < -1e-6 or y_val < -1e-6:
                return False
            for a1, a2, signo, b in lineas:
                lhs = a1 * x_val + a2 * y_val
                if signo == "<=" and lhs > b + 1e-5:
                    return False
                if signo == ">=" and lhs < b - 1e-5:
                    return False
                if signo == "=" and abs(lhs - b) > 1e-5:
                    return False
            return True

        factibles = []
        for x_val, y_val in candidatos:
            x_c = 0.0 if abs(x_val) < 1e-7 else x_val
            y_c = 0.0 if abs(y_val) < 1e-7 else y_val
            if es_factible(x_c, y_c):
                z_val = coef_x1 * x_c + coef_x2 * y_c
                factibles.append({"x₁": round(x_c, 3), "x₂": round(y_c, 3), "Z": round(z_val, 3)})

        if factibles:
            df_f = pd.DataFrame(factibles).drop_duplicates().sort_values(
                by="Z", ascending=(objetivo == "Minimizar")
            )
            mejor = df_f.iloc[0]
            st.success(f"Óptimo en x₁ = {mejor['x₁']}, x₂ = {mejor['x₂']} → Z = {mejor['Z']}")
            st.dataframe(df_f, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(7, 4.5))
            x_max = max([p["x₁"] for p in factibles] + [5.0]) * 1.25
            x_vals = np.linspace(0, x_max, 300)
            for a1, a2, signo, b in lineas:
                if abs(a2) > 1e-9:
                    y_vals = (b - a1 * x_vals) / a2
                    ax.plot(x_vals, y_vals, label=f"{a1:g}x₁ + {a2:g}x₂ {signo} {b:g}")
                elif abs(a1) > 1e-9:
                    ax.axvline(b / a1, linestyle="--", label=f"{a1:g}x₁ {signo} {b:g}")

            ax.scatter(df_f["x₁"], df_f["x₂"], color="#e74c3c", zorder=5, label="Vértices factibles")
            ax.scatter([mejor["x₁"]], [mejor["x₂"]], color="#16a34a", s=120, zorder=6, label="Óptimo")
            ax.set_xlim(0, x_max)
            ax.set_ylim(
