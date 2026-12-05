import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import streamlit as st


MODULOS = [
    (
        "Inicio",
        "00",
        "ESPACIO DE TRABAJO",
        "Acceso directo a los módulos de optimización, redes y proyectos.",
    ),
    (
        "Método gráfico",
        "01",
        "PROGRAMACIÓN LINEAL",
        "Optimiza con 2 variables y muestra los vértices y la región factible.",
    ),
    (
        "Simplex / Gran M",
        "02",
        "PROGRAMACIÓN LINEAL",
        "Resuelve modelos lineales y muestra los valores óptimos de decisión.",
    ),
    (
        "Transporte",
        "03",
        "DISTRIBUCIÓN",
        "Asigna envíos de orígenes a destinos minimizando el costo total.",
    ),
    (
        "Asignación",
        "04",
        "ASIGNACIÓN",
        "Empareja recursos y tareas al menor costo o tiempo posible.",
    ),
    (
        "Flujo máximo",
        "05",
        "MODELOS DE REDES",
        "Calcula el flujo máximo desde un nodo fuente hasta un sumidero.",
    ),
    (
        "Ruta más corta",
        "06",
        "MODELOS DE REDES",
        "Encuentra el camino de menor costo o distancia entre dos nodos.",
    ),
    (
        "Árbol de expansión mínima",
        "07",
        "MODELOS DE REDES",
        "Conecta todos los nodos con el menor peso total sin formar ciclos.",
    ),
    (
        "Ruta crítica (CPM)",
        "08",
        "PROYECTOS",
        "Calcula ES, EF, LS, LF, holguras, ruta crítica y diagrama de red.",
    ),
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
            preds = [
                p.strip()
                for p in preds_raw.replace(";", ",").split(",")
                if p.strip()
            ]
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
                raise ValueError(
                    f"La predecesora '{p}' de la actividad '{act}' no existe."
                )
            nodos[p]["sucesoras"].append(act)

    grafo = nx.DiGraph()
    for act, data in nodos.items():
        grafo.add_node(act)
        for p in data["predecesoras"]:
            grafo.add_edge(p, act)

    if not nx.is_directed_acyclic_graph(grafo):
        raise ValueError(
            "Existe un ciclo entre las actividades. Revisa las predecesoras."
        )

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
        filas.append(
            {
                "Actividad": act,
                "Duración": d["duracion"],
                "Predecesoras": (
                    ", ".join(d["predecesoras"]) if d["predecesoras"] else "-"
                ),
                "ES": d["es"],
                "EF": d["ef"],
                "LS": d["ls"],
                "LF": d["lf"],
                "Holgura": d["holgura"],
                "Ruta Crítica": "Sí" if d["critica"] else "No",
            }
        )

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

    if len({x for x, _ in pos.values()}) <= 1 and len(pos) > 1:
        pos = nx.spring_layout(g, seed=42)

    colores_nodos = [
        "#e74c3c" if nodos[n]["critica"] else "#1d4ed8" for n in g.nodes()
    ]
    aristas_criticas = [
        (u, v)
        for u, v in g.edges()
        if nodos[u]["critica"] and nodos[v]["critica"]
    ]
    aristas_normales = [
        (u, v) for u, v in g.edges() if (u, v) not in aristas_criticas
    ]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_color=colores_nodos,
        node_size=1400,
        edgecolors="#0f172a",
        linewidths=1.5,
    )
    nx.draw_networkx_edges(
        g,
        pos,
        ax=ax,
        edgelist=aristas_normales,
        edge_color="#94a3b8",
        arrows=True,
        arrowsize=18,
        width=1.6,
    )
    nx.draw_networkx_edges(
        g,
        pos,
        ax=ax,
        edgelist=aristas_criticas,
        edge_color="#e74c3c",
        arrows=True,
        arrowsize=20,
        width=2.8,
    )

    etiquetas = {
        act: (
            f"{act}\n"
            f"({int(d['duracion']) if float(d['duracion']).is_integer() else d['duracion']})"
        )
        for act, d in nodos.items()
    }
    nx.draw_networkx_labels(
        g,
        pos,
        labels=etiquetas,
        ax=ax,
        font_color="white",
        font_weight="bold",
        font_size=9,
    )
    ax.set_title(
        "Diagrama de Red CPM (Rojo = Ruta Crítica)",
        fontsize=12,
        fontweight="bold",
    )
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
                    if st.button(
                        f"Abrir {nombre}",
                        key=f"btn_{codigo}",
                        use_container_width=True,
                    ):
                        st.session_state["modulo_activo"] = nombre
                        st.rerun()


def render_metodo_grafico():
    st.title("Método Gráfico (2 Variables)")
    st.write(
        "Optimiza $Z = c_1 x_1 + c_2 x_2$ con restricciones lineales del tipo $\\le$, $\\ge$ o $=$ y $x_1, x_2 \\ge 0$."
    )

    c1, c2, c3 = st.columns(3)
    objetivo = c1.selectbox("Objetivo", ["Maximizar", "Minimizar"])
    coef_x1 = c2.number_input("Coeficiente de x₁", value=3.0)
    coef_x2 = c3.number_input("Coeficiente de x₂", value=5.0)

    restr_df = st.data_editor(
        pd.DataFrame(
            [
                {"a1": 1.0, "a2": 0.0, "Signo": "<=", "b": 4.0},
                {"a1": 0.0, "a2": 2.0, "Signo": "<=", "b": 12.0},
                {"a1": 3.0, "a2": 2.0, "Signo": "<=", "b": 18.0},
            ]
        ),
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Signo": st.column_config.SelectboxColumn(
                "Signo", options=["<=", ">=", "="], required=True
            ),
        },
    )

    if st.button("Evaluar región factible", type="primary"):
        lineas = [
            (
                float(r["a1"]),
                float(r["a2"]),
                str(r["Signo"]).strip(),
                float(r["b"]),
            )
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
                A = np.array(
                    [
                        [lineas[i][0], lineas[i][1]],
                        [lineas[j][0], lineas[j][1]],
                    ],
                    dtype=float,
                )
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
                factibles.append(
                    {
                        "x₁": round(x_c, 3),
                        "x₂": round(y_c, 3),
                        "Z": round(z_val, 3),
                    }
                )

        if factibles:
            df_f = (
                pd.DataFrame(factibles)
                .drop_duplicates()
                .sort_values(by="Z", ascending=(objetivo == "Minimizar"))
            )
            mejor = df_f.iloc[0]
            st.success(
                f"Óptimo en x₁ = {mejor['x₁']}, x₂ = {mejor['x₂']} → Z = {mejor['Z']}"
            )
            st.dataframe(df_f, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(7, 4.5))
            x_max = max([p["x₁"] for p in factibles] + [5.0]) * 1.25
            x_vals = np.linspace(0, x_max, 300)
            for a1, a2, signo, b in lineas:
                if abs(a2) > 1e-9:
                    y_vals = (b - a1 * x_vals) / a2
                    ax.plot(
                        x_vals,
                        y_vals,
                        label=f"{a1:g}x₁ + {a2:g}x₂ {signo} {b:g}",
                    )
                elif abs(a1) > 1e-9:
                    ax.axvline(
                        b / a1,
                        linestyle="--",
                        label=f"{a1:g}x₁ {signo} {b:g}",
                    )

            ax.scatter(
                df_f["x₁"],
                df_f["x₂"],
                color="#e74c3c",
                zorder=5,
                label="Vértices factibles",
            )
            ax.scatter(
                [mejor["x₁"]],
                [mejor["x₂"]],
                color="#16a34a",
                s=120,
                zorder=6,
                label="Óptimo",
            )
            ax.set_xlim(0, x_max)
            ax.set_ylim(0, max([p["x₂"] for p in factibles] + [5.0]) * 1.25)
            ax.set_xlabel("x₁")
            ax.set_ylabel("x₂")
            ax.set_title("Región factible y vértices")
            ax.grid(True, alpha=0.3)
            ax.legend()
            st.pyplot(fig)
        else:
            st.warning("No se encontraron vértices factibles con esas restricciones.")


def render_simplex():
    st.title("Programación Lineal — Simplex / Gran M")
    st.write(
        "Ingresa los coeficientes de la función objetivo y las restricciones lineales."
    )

    objetivo = st.selectbox("Tipo de optimización", ["Maximizar", "Minimizar"])
    c_txt = st.text_input("Coeficientes de Z (separados por coma)", value="40, 30")

    restr_df = st.data_editor(
        pd.DataFrame(
            [
                {"x1": 1.0, "x2": 2.0, "Signo": "<=", "LD": 16.0},
                {"x1": 1.0, "x2": 1.0, "Signo": "<=", "LD": 9.0},
                {"x1": 3.0, "x2": 2.0, "Signo": "<=", "LD": 24.0},
            ]
        ),
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Signo": st.column_config.SelectboxColumn(
                "Signo", options=["<=", ">=", "="], required=True
            ),
        },
    )

    if st.button("Resolver modelo lineal", type="primary"):
        try:
            c = np.array(
                [float(x.strip()) for x in c_txt.split(",") if x.strip()],
                dtype=float,
            )
            n_vars = len(c)
            cols_vars = [f"x{i+1}" for i in range(n_vars)]

            A_ub, b_ub, A_eq, b_eq = [], [], [], []
            for _, r in restr_df.iterrows():
                fila = [float(r.get(col, 0.0) or 0.0) for col in cols_vars]
                rhs = float(r["LD"])
                signo = str(r["Signo"]).strip()
                if signo == "<=":
                    A_ub.append(fila)
                    b_ub.append(rhs)
                elif signo == ">=":
                    A_ub.append([-v for v in fila])
                    b_ub.append(-rhs)
                elif signo == "=":
                    A_eq.append(fila)
                    b_eq.append(rhs)

            c_opt = -c if objetivo == "Maximizar" else c
            res = linprog(
                c_opt,
                A_ub=A_ub if A_ub else None,
                b_ub=b_ub if b_ub else None,
                A_eq=A_eq if A_eq else None,
                b_eq=b_eq if b_eq else None,
                bounds=(0, None),
                method="highs",
            )

            if res.success:
                z_real = float(np.dot(c, res.x))
                st.success(f"Solución óptima encontrada → Z = {z_real:g}")
                df_sol = pd.DataFrame(
                    {
                        "Variable": [f"x{i+1}" for i in range(n_vars)],
                        "Valor óptimo": [round(float(v), 4) for v in res.x],
                    }
                )
                st.dataframe(df_sol, use_container_width=True, hide_index=True)
            else:
                st.error(f"No se pudo resolver el modelo: {res.message}")
        except Exception as e:
            st.error(f"Error en los datos: {e}")


def render_transporte():
    st.title("Modelo de Transporte")
    st.write(
        "Define la matriz de costos unitarios, la oferta de cada origen y la demanda de cada destino."
    )

    c1, c2 = st.columns(2)
    n_orig = c1.number_input("Número de orígenes", min_value=2, max_value=6, value=2)
    n_dest = c2.number_input("Número de destinos", min_value=2, max_value=6, value=3)

    origenes = [f"Origen {i+1}" for i in range(int(n_orig))]
    destinos = [f"Destino {j+1}" for j in range(int(n_dest))]

    df_costos = st.data_editor(
        pd.DataFrame(
            np.full((int(n_orig), int(n_dest)), 10.0),
            index=origenes,
            columns=destinos,
        ),
        use_container_width=True,
    )

    col_o, col_d = st.columns(2)
    df_oferta = col_o.data_editor(
        pd.DataFrame({"Oferta": [100.0] * int(n_orig)}, index=origenes),
        use_container_width=True,
    )
    df_demanda = col_d.data_editor(
        pd.DataFrame({"Demanda": [80.0] * int(n_dest)}, index=destinos),
        use_container_width=True,
    )

    if st.button("Calcular asignación óptima de transporte", type="primary"):
        try:
            costos = df_costos.to_numpy(dtype=float)
            oferta = df_oferta["Oferta"].to_numpy(dtype=float)
            demanda = df_demanda["Demanda"].to_numpy(dtype=float)

            m, n = costos.shape
            c_vec = costos.flatten()

            A_ub, b_ub = [], []
            for i in range(m):
                fila = np.zeros(m * n)
                fila[i * n : (i + 1) * n] = 1.0
                A_ub.append(fila)
                b_ub.append(oferta[i])

            A_eq, b_eq = [], []
            for j in range(n):
                fila = np.zeros(m * n)
                fila[j::n] = 1.0
                A_eq.append(fila)
                b_eq.append(demanda[j])

            res = linprog(
                c_vec,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, None),
                method="highs",
            )
            if res.success:
                plan = res.x.reshape((m, n))
                costo_total = float(np.sum(plan * costos))
                st.success(f"Costo mínimo de transporte: {costo_total:g}")
                st.dataframe(
                    pd.DataFrame(
                        np.round(plan, 2), index=origenes, columns=destinos
                    ),
                    use_container_width=True,
                )
            else:
                st.error(f"No se encontró solución factible: {res.message}")
        except Exception as e:
            st.error(f"Error al calcular transporte: {e}")


def render_asignacion():
    st.title("Problema de Asignación")
    st.write(
        "Asigna un recurso o trabajador a cada tarea minimizando el costo o tiempo total."
    )

    n = st.number_input(
        "Tamaño de la matriz (N × N)", min_value=2, max_value=6, value=3
    )
    nombres = [f"Elemento {i+1}" for i in range(int(n))]
    tareas = [f"Tarea {j+1}" for j in range(int(n))]

    df_mat = st.data_editor(
        pd.DataFrame(
            np.full((int(n), int(n)), 10.0), index=nombres, columns=tareas
        ),
        use_container_width=True,
    )

    if st.button("Calcular asignación óptima", type="primary"):
        try:
            mat = df_mat.to_numpy(dtype=float)
            size = mat.shape[0]
            c_vec = mat.flatten()

            A_eq, b_eq = [], []
            for i in range(size):
                fila = np.zeros(size * size)
                fila[i * size : (i + 1) * size] = 1.0
                A_eq.append(fila)
                b_eq.append(1.0)

            for j in range(size):
                fila = np.zeros(size * size)
                fila[j::size] = 1.0
                A_eq.append(fila)
                b_eq.append(1.0)

            res = linprog(
                c_vec,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, 1),
                method="highs",
            )
            if res.success:
                asig = np.round(res.x.reshape((size, size))).astype(int)
                costo_total = float(np.sum(asig * mat))
                st.success(f"Costo total mínimo de asignación: {costo_total:g}")
                pares = []
                for i in range(size):
                    for j in range(size):
                        if asig[i, j] == 1:
                            pares.append(
                                {
                                    "Recurso": nombres[i],
                                    "Tarea": tareas[j],
                                    "Costo": mat[i, j],
                                }
                            )
                st.dataframe(
                    pd.DataFrame(pares), use_container_width=True, hide_index=True
                )
            else:
                st.error(f"No se pudo resolver la asignación: {res.message}")
        except Exception as e:
            st.error(f"Error en asignación: {e}")


def render_flujo_maximo():
    st.title("Flujo Máximo")
    st.write(
        "Ingresa los arcos dirigidos (`Origen`, `Destino`, `Capacidad`) y calcula el flujo máximo."
    )

    df_arcos = st.data_editor(
        pd.DataFrame(
            [
                {"Origen": "S", "Destino": "A", "Capacidad": 10.0},
                {"Origen": "S", "Destino": "B", "Capacidad": 8.0},
                {"Origen": "A", "Destino": "B", "Capacidad": 5.0},
                {"Origen": "A", "Destino": "T", "Capacidad": 7.0},
                {"Origen": "B", "Destino": "T", "Capacidad": 10.0},
            ]
        ),
        num_rows="dynamic",
        use_container_width=True,
    )

    c1, c2 = st.columns(2)
    fuente = c1.text_input("Nodo fuente", value="S").strip()
    sumidero = c2.text_input("Nodo sumidero", value="T").strip()

    if st.button("Calcular Flujo Máximo", type="primary"):
        try:
            G = nx.DiGraph()
            for _, r in df_arcos.iterrows():
                u, v = str(r["Origen"]).strip(), str(r["Destino"]).strip()
                cap = float(r["Capacidad"])
                if u and v:
                    G.add_edge(u, v, capacity=cap)

            valor_flujo, flujo_dict = nx.maximum_flow(G, fuente, sumidero)
            st.metric("Flujo máximo total", f"{valor_flujo:g}")

            filas = []
            for u, dests in flujo_dict.items():
                for v, f_val in dests.items():
                    if G.has_edge(u, v):
                        filas.append(
                            {
                                "Origen": u,
                                "Destino": v,
                                "Flujo enviado": f_val,
                                "Capacidad": G[u][v]["capacity"],
                            }
                        )
            st.dataframe(
                pd.DataFrame(filas), use_container_width=True, hide_index=True
            )
        except Exception as e:
            st.error(f"Error al calcular flujo máximo: {e}")


def render_ruta_mas_corta():
    st.title("Ruta Más Corta")
    st.write(
        "Define los enlaces (`Origen`, `Destino`, `Peso`) y calcula la ruta de menor costo o distancia."
    )

    dirigido = st.checkbox("Grafo dirigido", value=True)
    df_arcos = st.data_editor(
        pd.DataFrame(
            [
                {"Origen": "A", "Destino": "B", "Peso": 4.0},
                {"Origen": "A", "Destino": "C", "Peso": 2.0},
                {"Origen": "C", "Destino": "B", "Peso": 1.0},
                {"Origen": "B", "Destino": "D", "Peso": 5.0},
                {"Origen": "C", "Destino": "D", "Peso": 8.0},
            ]
        ),
        num_rows="dynamic",
        use_container_width=True,
    )

    c1, c2 = st.columns(2)
    origen = c1.text_input("Nodo inicio", value="A").strip()
    destino = c2.text_input("Nodo fin", value="D").strip()

    if st.button("Calcular Ruta Más Corta", type="primary"):
        try:
            G = nx.DiGraph() if dirigido else nx.Graph()
            for _, r in df_arcos.iterrows():
                u, v = str(r["Origen"]).strip(), str(r["Destino"]).strip()
                peso = float(r["Peso"])
                if u and v:
                    G.add_edge(u, v, weight=peso)

            camino = nx.shortest_path(
                G, source=origen, target=destino, weight="weight"
            )
            costo = nx.shortest_path_length(
                G, source=origen, target=destino, weight="weight"
            )
            st.success(
                f"Ruta más corta: {' → '.join(camino)} | Costo total: {costo:g}"
            )

            pos = nx.spring_layout(G, seed=42)
            aristas_camino = list(zip(camino[:-1], camino[1:]))
            colores_aristas = [
                "#e74c3c"
                if (
                    (u, v) in aristas_camino
                    or (not dirigido and (v, u) in aristas_camino)
                )
                else "#94a3b8"
                for u, v in G.edges()
            ]
            fig, ax = plt.subplots(figsize=(8, 4.2))
            nx.draw(
                G,
                pos,
                ax=ax,
                with_labels=True,
                node_color="#1d4ed8",
                font_color="white",
                font_weight="bold",
                node_size=1200,
                edge_color=colores_aristas,
                width=2.2,
            )
            etiquetas = nx.get_edge_attributes(G, "weight")
            nx.draw_networkx_edge_labels(G, pos, edge_labels=etiquetas, ax=ax)
            ax.axis("off")
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error al calcular ruta más corta: {e}")


def render_mst():
    st.title("Árbol de Expansión Mínima")
    st.write(
        "Ingresa las conexiones (`Origen`, `Destino`, `Costo`) para obtener el árbol de expansión de menor peso total."
    )

    df_arcos = st.data_editor(
        pd.DataFrame(
            [
                {"Origen": "1", "Destino": "2", "Costo": 4.0},
                {"Origen": "1", "Destino": "3", "Costo": 2.0},
                {"Origen": "2", "Destino": "3", "Costo": 5.0},
                {"Origen": "2", "Destino": "4", "Costo": 10.0},
                {"Origen": "3", "Destino": "5", "Costo": 3.0},
                {"Origen": "5", "Destino": "4", "Costo": 4.0},
            ]
        ),
        num_rows="dynamic",
        use_container_width=True,
    )

    if st.button("Calcular Árbol de Expansión Mínima", type="primary"):
        try:
            G = nx.Graph()
            for _, r in df_arcos.iterrows():
                u, v = str(r["Origen"]).strip(), str(r["Destino"]).strip()
                costo = float(r["Costo"])
                if u and v:
                    G.add_edge(u, v, weight=costo)

            mst = nx.minimum_spanning_tree(G, weight="weight")
            peso_total = sum(
                data["weight"] for _, _, data in mst.edges(data=True)
            )
            st.success(
                f"Peso total del árbol de expansión mínima: {peso_total:g}"
            )

            filas = [
                {"Origen": u, "Destino": v, "Costo": d["weight"]}
                for u, v, d in mst.edges(data=True)
            ]
            st.dataframe(
                pd.DataFrame(filas), use_container_width=True, hide_index=True
            )

            pos = nx.spring_layout(G, seed=42)
            mst_set = {tuple(sorted((u, v))) for u, v in mst.edges()}
            colores = [
                "#16a34a" if tuple(sorted((u, v))) in mst_set else "#cbd5e1"
                for u, v in G.edges()
            ]
            fig, ax = plt.subplots(figsize=(8, 4.2))
            nx.draw(
                G,
                pos,
                ax=ax,
                with_labels=True,
                node_color="#0e223f",
                font_color="white",
                font_weight="bold",
                node_size=1200,
                edge_color=colores,
                width=2.4,
            )
            nx.draw_networkx_edge_labels(
                G, pos, edge_labels=nx.get_edge_attributes(G, "weight"), ax=ax
            )
            ax.axis("off")
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error al calcular MST: {e}")


def render_cpm():
    st.title("Ruta Crítica (CPM)")
    st.write(
        "Ingresa las actividades, su duración y sus predecesoras para calcular **ES**, **EF**, **LS**, **LF**, **Holgura** y la **Ruta Crítica**."
    )

    actividades_df = st.data_editor(
        pd.DataFrame(
            [
                {"Actividad": "A", "Duracion": 4.0, "Predecesoras": "-"},
                {"Actividad": "B", "Duracion": 3.0, "Predecesoras": "A"},
                {"Actividad": "C", "Duracion": 2.0, "Predecesoras": "A"},
                {"Actividad": "D", "Duracion": 5.0, "Predecesoras": "B"},
                {"Actividad": "E", "Duracion": 4.0, "Predecesoras": "C"},
                {"Actividad": "F", "Duracion": 3.0, "Predecesoras": "D, E"},
            ]
        ),
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "Actividad": st.column_config.TextColumn(
                "Actividad", required=True
            ),
            "Duracion": st.column_config.NumberColumn(
                "Duración", min_value=0.0, step=0.5, required=True
            ),
            "Predecesoras": st.column_config.TextColumn(
                "Predecesoras (separadas por coma o '-')"
            ),
        },
    )

    if st.button("Calcular Ruta Crítica", type="primary"):
        try:
            resultados_df, duracion_total, nodos = calcular_cpm(actividades_df)
            ruta_acts = resultados_df.loc[
                resultados_df["Ruta Crítica"] == "Sí", "Actividad"
            ].tolist()

            col1, col2 = st.columns(2)
            col1.metric("Duración total del proyecto", f"{duracion_total:g}")
            col2.metric(
                "Ruta crítica",
                " → ".join(ruta_acts) if ruta_acts else "No definida",
            )

            st.subheader("Tabla de tiempos y holguras")
            st.dataframe(resultados_df, use_container_width=True, hide_index=True)

            st.subheader("Diagrama de red")
            st.pyplot(graficar_red_cpm(nodos))
        except Exception as e:
            st.error(f"Error al calcular CPM: {e}")


def main():
    st.set_page_config(
        page_title="IO SOLVER — Investigación de Operaciones", layout="wide"
    )
    aplicar_estilos()

    if "modulo_activo" not in st.session_state:
        st.session_state["modulo_activo"] = "Inicio"

    nombres_modulos = [m[0] for m in MODULOS]
    if st.session_state["modulo_activo"] not in nombres_modulos:
        st.session_state["modulo_activo"] = "Inicio"

    idx_actual = nombres_modulos.index(st.session_state["modulo_activo"])

    with st.sidebar:
        st.markdown("### IO SOLVER")
        st.caption("Operations Research Suite")
        seleccion = st.radio(
            "MÉTODOS",
            options=nombres_modulos,
            index=idx_actual,
            format_func=lambda n: f"  {n}",
        )
        if seleccion != st.session_state["modulo_activo"]:
            st.session_state["modulo_activo"] = seleccion
            st.rerun()

    activo = st.session_state["modulo_activo"]

    st.markdown(
        f"""
        <div class="topbar-box">
            <div><strong>IO SOLVER</strong> &nbsp;/&nbsp; {activo}</div>
            <div class="badge-acad">MODO ACADÉMICO</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rutas = {
        "Inicio": render_inicio,
        "Método gráfico": render_metodo_grafico,
        "Simplex / Gran M": render_simplex,
        "Transporte": render_transporte,
        "Asignación": render_asignacion,
        "Flujo máximo": render_flujo_maximo,
        "Ruta más corta": render_ruta_mas_corta,
        "Árbol de expansión mínima": render_mst,
        "Ruta crítica (CPM)": render_cpm,
    }
    rutas[activo]()


if __name__ == "__main__":
    main()
