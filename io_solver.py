from collections import deque
import io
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
        "Optimiza con 2 variables, sombrea la región factible y evalúa vértices.",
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
        "Balancea oferta y demanda y asigna envíos al menor costo total.",
    ),
    (
        "Asignación",
        "04",
        "ASIGNACIÓN",
        "Empareja recursos y tareas minimizando el costo o tiempo total.",
    ),
    (
        "Flujo máximo",
        "05",
        "MODELOS DE REDES",
        "Calcula el flujo máximo con iteraciones F1, F2... desde origen a destino.",
    ),
    (
        "Ruta más corta",
        "06",
        "MODELOS DE REDES",
        "Aplica Dijkstra con etiquetas y tiempos permanentes para el menor costo.",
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
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .method-card:hover {
            border-color: #2563eb;
            transform: translateY(-2px);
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


def _to_float_seguro(valor, defecto=0.0) -> float:
    if valor is None:
        return defecto
    try:
        val = float(valor)
        if np.isnan(val) or np.isinf(val):
            return defecto
        return val
    except (TypeError, ValueError):
        return defecto


def df_a_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def _parsear_arcos_texto(texto: str, col_valor: str) -> pd.DataFrame:
    filas = []
    for linea in texto.splitlines():
        limpia = linea.strip()
        if not limpia or limpia.startswith("#"):
            continue
        limpia = (
            limpia.replace("->", " ")
            .replace(",", " ")
            .replace(";", " ")
            .replace(":", " ")
        )
        partes = [p for p in limpia.split() if p]
        if len(partes) >= 3:
            u = partes[0].strip()
            v = partes[1].strip()
            val = _to_float_seguro(partes[2], 0.0)
            filas.append({"Origen": u, "Destino": v, col_valor: val})
    return (
        pd.DataFrame(filas)
        if filas
        else pd.DataFrame(columns=["Origen", "Destino", col_valor])
    )


def _parsear_restricciones_grafico_texto(texto: str) -> pd.DataFrame:
    filas = []
    for linea in texto.splitlines():
        limpia = linea.strip()
        if not limpia or limpia.startswith("#"):
            continue
        limpia = limpia.replace(",", " ").replace(";", " ")
        partes = [p for p in limpia.split() if p]
        if len(partes) >= 4:
            a1 = _to_float_seguro(partes[0], 0.0)
            a2 = _to_float_seguro(partes[1], 0.0)
            signo = partes[2].strip()
            if signo not in ("<=", ">=", "="):
                signo = "<="
            b = _to_float_seguro(partes[3], 0.0)
            filas.append({"a1": a1, "a2": a2, "Signo": signo, "b": b})
    return (
        pd.DataFrame(filas)
        if filas
        else pd.DataFrame(columns=["a1", "a2", "Signo", "b"])
    )


def _parsear_cpm_texto(texto: str) -> pd.DataFrame:
    filas = []
    for linea in texto.splitlines():
        limpia = linea.strip()
        if not limpia or limpia.startswith("#"):
            continue
        # Formato esperado por línea: Actividad Duracion Predecesoras (ej. B 3 A o F 3 D,E)
        partes = limpia.split(None, 2)
        if len(partes) >= 2:
            act = partes[0].strip()
            dur = _to_float_seguro(partes[1], 0.0)
            preds = partes[2].strip() if len(partes) >= 3 else "-"
            filas.append(
                {"Actividad": act, "Duracion": dur, "Predecesoras": preds or "-"}
            )
    return (
        pd.DataFrame(filas)
        if filas
        else pd.DataFrame(columns=["Actividad", "Duracion", "Predecesoras"])
    )


def _dijkstra_paso_a_paso(G, origen: str, destino: str, dirigido: bool):
    if origen not in G or destino not in G:
        raise ValueError("El nodo inicio o el nodo fin no existe en el grafo.")

    nodos = sorted(G.nodes())
    dist = {n: float("inf") for n in nodos}
    prev = {n: None for n in nodos}
    permanente = {n: False for n in nodos}
    dist[origen] = 0.0
    pasos = []
    num_paso = 1

    while not all(permanente.values()):
        candidatos = [n for n in nodos if not permanente[n]]
        actual = min(candidatos, key=lambda n: dist[n])
        if dist[actual] == float("inf"):
            break

        permanente[actual] = True
        actualizaciones = []

        vecinos = (
            list(G.successors(actual))
            if dirigido
            else list(G.neighbors(actual))
        )
        for vec in sorted(vecinos):
            if permanente[vec]:
                continue
            peso = float(G[actual][vec].get("weight", 0.0))
            if peso < 0:
                raise ValueError(
                    "Dijkstra requiere pesos no negativos (≥ 0)."
                )
            nueva_etiqueta = dist[actual] + peso
            if nueva_etiqueta < dist[vec]:
                anterior = dist[vec]
                dist[vec] = nueva_etiqueta
                prev[vec] = actual
                ant_txt = "∞" if anterior == float("inf") else f"{anterior:g}"
                actualizaciones.append(
                    f"Etiqueta({vec}): {ant_txt} → {nueva_etiqueta:g} (vía {actual})"
                )

        etiquetas_resumen = ", ".join(
            f"{n}:{'∞' if dist[n] == float('inf') else f'{dist[n]:g}'}{'*' if permanente[n] else ''}"
            for n in nodos
        )
        pasos.append(
            {
                "Paso": num_paso,
                "Tiempo permanente fijado": f"{actual} ({dist[actual]:g})",
                "Actualización de etiquetas": (
                    " ; ".join(actualizaciones)
                    if actualizaciones
                    else "Sin mejoras en etiquetas"
                ),
                "Estado de etiquetas (* permanente)": etiquetas_resumen,
            }
        )
        num_paso += 1

        if actual == destino:
            break

    if dist[destino] == float("inf"):
        raise nx.NetworkXNoPath(
            f"No existe ruta desde '{origen}' hasta '{destino}'."
        )

    camino = []
    curr = destino
    while curr is not None:
        camino.append(curr)
        curr = prev[curr]
    camino.reverse()

    return camino, float(dist[destino]), pasos


def _flujo_maximo_iteraciones(arcos_lista, fuente: str, sumidero: str):
    nodos = set()
    cap_dir = {}
    for u, v, cap in arcos_lista:
        if cap < 0:
            raise ValueError(
                f"La capacidad en {u} → {v} no puede ser negativa."
            )
        nodos.add(u)
        nodos.add(v)
        cap_dir[(u, v)] = cap_dir.get((u, v), 0.0) + float(cap)

    if fuente not in nodos or sumidero not in nodos:
        raise ValueError(
            "El nodo fuente o el nodo sumidero no existen en la red."
        )
    if fuente == sumidero:
        raise ValueError("El nodo fuente y el sumidero deben ser distintos.")

    res_cap = {}
    for (u, v), c in cap_dir.items():
        res_cap[(u, v)] = res_cap.get((u, v), 0.0) + c
        res_cap.setdefault((v, u), 0.0)

    todos_nodos = sorted(nodos)
    iteraciones = []
    flujo_total = 0.0
    paso = 1

    while True:
        visitados = {fuente}
        padre = {fuente: None}
        cola = deque([fuente])

        while cola and sumidero not in visitados:
            actual = cola.popleft()
            for vec in todos_nodos:
                if (
                    vec not in visitados
                    and res_cap.get((actual, vec), 0.0) > 1e-9
                ):
                    visitados.add(vec)
                    padre[vec] = actual
                    cola.append(vec)

        if sumidero not in visitados:
            break

        camino = []
        curr = sumidero
        while curr is not None:
            camino.append(curr)
            curr = padre[curr]
        camino.reverse()

        aristas_ruta = list(zip(camino[:-1], camino[1:]))
        f_k = min(res_cap[(u, v)] for u, v in aristas_ruta)
        flujo_total += f_k

        cambios = []
        for u, v in aristas_ruta:
            antes_uv = res_cap.get((u, v), 0.0)
            antes_vu = res_cap.get((v, u), 0.0)
            despues_uv = antes_uv - f_k
            despues_vu = antes_vu + f_k
            res_cap[(u, v)] = despues_uv
            res_cap[(v, u)] = despues_vu
            cambios.append(
                f"{u}→{v}: {antes_uv:g}-{f_k:g}={despues_uv:g} | "
                f"{v}→{u}: {antes_vu:g}+{f_k:g}={despues_vu:g}"
            )

        iteraciones.append(
            {
                "Iteración": f"Iteración {paso} (F{paso})",
                "Ruta": " → ".join(camino),
                "Flujo (Fk)": round(f_k, 4),
                "Acumulado": round(flujo_total, 4),
                "Actualización": " ; ".join(cambios),
            }
        )
        paso += 1

    filas_finales = []
    for (u, v), cap_orig in cap_dir.items():
        flujo_enviado = max(0.0, cap_orig - res_cap.get((u, v), 0.0))
        filas_finales.append(
            {
                "Origen": u,
                "Destino": v,
                "Flujo enviado": round(flujo_enviado, 4),
                "Capacidad": round(cap_orig, 4),
                "Residual": round(res_cap.get((u, v), 0.0), 4),
                "Saturado": (
                    "Sí"
                    if abs(flujo_enviado - cap_orig) < 1e-7 and cap_orig > 0
                    else "No"
                ),
            }
        )

    return flujo_total, iteraciones, pd.DataFrame(filas_finales)


def calcular_cpm(actividades_df: pd.DataFrame):
    nodos = {}
    for _, row in actividades_df.iterrows():
        raw_act = row.get("Actividad", "")
        if raw_act is None or pd.isna(raw_act):
            continue
        act = str(raw_act).strip()
        if not act:
            continue
        dur = _to_float_seguro(row.get("Duracion", 0.0), 0.0)
        if dur < 0:
            raise ValueError(
                f"La duración de '{act}' no puede ser negativa."
            )

        raw_preds = row.get("Predecesoras", "-")
        preds_raw = (
            ""
            if raw_preds is None or pd.isna(raw_preds)
            else str(raw_preds).strip()
        )
        if preds_raw.lower() in ("", "-", "ninguna", "none", "nan"):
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

    if not nodos:
        raise ValueError("Ingresa al menos una actividad válida.")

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

    return pd.DataFrame(filas), duracion_proyecto, nodos, orden_topologico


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
            <div class="hero-tag">Versión 2 · Plataforma de aprendizaje y cálculo</div>
            <div class="hero-title">Investigación de Operaciones, resuelta paso a paso.</div>
            <p class="hero-sub">Carga rápida de datos, resultado inmediato y procedimiento desplegable en cada método.</p>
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

    if "grafico_obj" not in st.session_state:
        st.session_state["grafico_obj"] = "Maximizar"
        st.session_state["grafico_c1"] = 3.0
        st.session_state["grafico_c2"] = 5.0
        st.session_state["grafico_df"] = pd.DataFrame(
            [
                {"a1": 1.0, "a2": 0.0, "Signo": "<=", "b": 4.0},
                {"a1": 0.0, "a2": 2.0, "Signo": "<=", "b": 12.0},
                {"a1": 3.0, "a2": 2.0, "Signo": "<=", "b": 18.0},
            ]
        )

    eb1, eb2, _ = st.columns([1.2, 1.2, 2.6])
    if eb1.button("Ejemplo Maximizar"):
        st.session_state["grafico_obj"] = "Maximizar"
        st.session_state["grafico_c1"] = 3.0
        st.session_state["grafico_c2"] = 5.0
        st.session_state["grafico_df"] = pd.DataFrame(
            [
                {"a1": 1.0, "a2": 0.0, "Signo": "<=", "b": 4.0},
                {"a1": 0.0, "a2": 2.0, "Signo": "<=", "b": 12.0},
                {"a1": 3.0, "a2": 2.0, "Signo": "<=", "b": 18.0},
            ]
        )
        st.rerun()

    if eb2.button("Ejemplo Minimizar"):
        st.session_state["grafico_obj"] = "Minimizar"
        st.session_state["grafico_c1"] = 4.0
        st.session_state["grafico_c2"] = 6.0
        st.session_state["grafico_df"] = pd.DataFrame(
            [
                {"a1": 2.0, "a2": 1.0, "Signo": ">=", "b": 8.0},
                {"a1": 1.0, "a2": 2.0, "Signo": ">=", "b": 8.0},
            ]
        )
        st.rerun()

    c1, c2, c3 = st.columns(3)
    objetivo = c1.selectbox(
        "Objetivo",
        ["Maximizar", "Minimizar"],
        index=0 if st.session_state["grafico_obj"] == "Maximizar" else 1,
    )
    coef_x1 = c2.number_input(
        "Coeficiente de x₁", value=float(st.session_state["grafico_c1"])
    )
    coef_x2 = c3.number_input(
        "Coeficiente de x₂", value=float(st.session_state["grafico_c2"])
    )

    with st.expander("Carga rápida por texto (a1 a2 signo b)"):
        txt_g = st.text_area(
            "Una restricción por línea",
            value="1 0 <= 4\n0 2 <= 12\n3 2 <= 18",
            height=90,
        )
        if st.button("Aplicar texto a restricciones"):
            df_new = _parsear_restricciones_grafico_texto(txt_g)
            if not df_new.empty:
                st.session_state["grafico_df"] = df_new
                st.rerun()

    restr_df = st.data_editor(
        st.session_state["grafico_df"],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "a1": st.column_config.NumberColumn("a₁", required=True),
            "a2": st.column_config.NumberColumn("a₂", required=True),
            "Signo": st.column_config.SelectboxColumn(
                "Signo", options=["<=", ">=", "="], required=True
            ),
            "b": st.column_config.NumberColumn("b", required=True),
        },
    )

    if st.button("Evaluar región factible", type="primary"):
        lineas = []
        for _, r in restr_df.iterrows():
            signo = str(r.get("Signo", "<=") or "<=").strip()
            if signo not in ("<=", ">=", "="):
                signo = "<="
            lineas.append(
                (
                    _to_float_seguro(r.get("a1"), 0.0),
                    _to_float_seguro(r.get("a2"), 0.0),
                    signo,
                    _to_float_seguro(r.get("b"), 0.0),
                )
            )

        candidatos_info = []
        for a1, a2, _, b in lineas:
            if abs(a1) > 1e-9:
                candidatos_info.append((b / a1, 0.0, f"Corte eje x₁ ({a1:g}x₁={b:g})"))
            if abs(a2) > 1e-9:
                candidatos_info.append((0.0, b / a2, f"Corte eje x₂ ({a2:g}x₂={b:g})"))

        candidatos_info.append((0.0, 0.0, "Origen (0, 0)"))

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
                try:
                    if abs(np.linalg.det(A)) > 1e-9:
                        x_val, y_val = np.linalg.solve(A, rhs)
                        candidatos_info.append(
                            (
                                float(x_val),
                                float(y_val),
                                f"Intersección R{i+1} y R{j+1}",
                            )
                        )
                except np.linalg.LinAlgError:
                    continue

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
        traza_puntos = []
        for x_val, y_val, origen_pt in candidatos_info:
            x_c = 0.0 if abs(x_val) < 1e-7 else x_val
            y_c = 0.0 if abs(y_val) < 1e-7 else y_val
            fact = es_factible(x_c, y_c)
            z_val = float(coef_x1) * x_c + float(coef_x2) * y_c
            traza_puntos.append(
                {
                    "Origen punto": origen_pt,
                    "x₁": round(x_c, 3),
                    "x₂": round(y_c, 3),
                    "Factible": "Sí" if fact else "No",
                    "Z": round(z_val, 3) if fact else None,
                }
            )
            if fact:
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
                .reset_index(drop=True)
            )
            mejor = df_f.iloc[0]

            st.subheader("Resultado final")
            st.success(
                f"Óptimo en x₁ = {mejor['x₁']}, x₂ = {mejor['x₂']} → Z = {mejor['Z']}"
            )
            st.dataframe(df_f, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            ax.set_facecolor("#fbfcfe")
            pts = df_f[["x₁", "x₂"]].drop_duplicates().to_numpy(dtype=float)
            if len(pts) >= 3:
                cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
                angulos = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
                pts_orden = pts[np.argsort(angulos)]
                ax.fill(
                    pts_orden[:, 0],
                    pts_orden[:, 1],
                    color="#93c5fd",
                    alpha=0.35,
                    label="Región factible",
                )

            x_max = max([p["x₁"] for p in factibles] + [5.0]) * 1.25
            y_max = max([p["x₂"] for p in factibles] + [5.0]) * 1.25
            x_vals = np.linspace(0, x_max, 300)

            for a1, a2, signo, b in lineas:
                if abs(a2) > 1e-9:
                    y_vals = (b - a1 * x_vals) / a2
                    ax.plot(
                        x_vals,
                        y_vals,
                        linewidth=1.8,
                        label=f"{a1:g}x₁ + {a2:g}x₂ {signo} {b:g}",
                    )
                elif abs(a1) > 1e-9:
                    ax.axvline(
                        b / a1,
                        linestyle="--",
                        linewidth=1.8,
                        label=f"{a1:g}x₁ {signo} {b:g}",
                    )

            ax.scatter(
                df_f["x₁"],
                df_f["x₂"],
                color="#0e223f",
                s=55,
                zorder=5,
                label="Vértices factibles",
            )
            ax.scatter(
                [mejor["x₁"]],
                [mejor["x₂"]],
                color="#e74c3c",
                s=140,
                edgecolors="#ffffff",
                linewidths=1.5,
                zorder=6,
                label="Óptimo",
            )
            ax.set_xlim(0, x_max)
            ax.set_ylim(0, y_max)
            ax.set_xlabel("x₁", fontweight="bold")
            ax.set_ylabel("x₂", fontweight="bold")
            ax.set_title("Región factible y vértices", fontweight="bold")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(loc="best", fontsize=8.5)
            plt.tight_layout()
            st.pyplot(fig)

            with st.expander("Ver procedimiento"):
                st.markdown(
                    f"1. Se evaluó $Z = {coef_x1:g}x_1 + {coef_x2:g}x_2$ ({objetivo.lower()})."
                )
                st.markdown(
                    "2. Se hallaron cortes con ejes e intersecciones entre rectas con `np.linalg.solve`."
                )
                st.dataframe(
                    pd.DataFrame(traza_puntos).drop_duplicates(),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.warning(
                "No se encontraron vértices factibles con esas restricciones."
            )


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
            if len(c) == 0:
                raise ValueError("Ingresa al menos un coeficiente en Z.")
            n_vars = len(c)
            cols_vars = [f"x{i+1}" for i in range(n_vars)]

            A_ub, b_ub, A_eq, b_eq = [], [], [], []
            for _, r in restr_df.iterrows():
                fila = [
                    _to_float_seguro(r.get(col), 0.0) for col in cols_vars
                ]
                rhs = _to_float_seguro(r.get("LD"), 0.0)
                signo = str(r.get("Signo", "<=") or "<=").strip()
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
                st.subheader("Resultado final")
                st.success(f"Solución óptima encontrada → Z = {z_real:g}")
                df_sol = pd.DataFrame(
                    {
                        "Variable": [f"x{i+1}" for i in range(n_vars)],
                        "Valor óptimo": [round(float(v), 4) for v in res.x],
                    }
                )
                st.dataframe(df_sol, use_container_width=True, hide_index=True)

                with st.expander("Ver procedimiento"):
                    st.markdown(
                        "**Motor utilizado:** `scipy.optimize.linprog(..., method='highs')`."
                    )
                    st.write(
                        f"Restricciones de desigualdad procesadas: {len(A_ub)} | "
                        f"Restricciones de igualdad procesadas: {len(A_eq)}."
                    )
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

    with st.expander("Carga rápida de costos, oferta y demanda"):
        txt_costos = st.text_area(
            "Filas de costos separadas por coma (una fila por origen)",
            value="\n".join([", ".join(["10"] * int(n_dest)) for _ in range(int(n_orig))]),
            height=80,
        )
        txt_oferta = st.text_input(
            "Ofertas separadas por coma",
            value=", ".join(["100"] * int(n_orig)),
        )
        txt_demanda = st.text_input(
            "Demandas separadas por coma",
            value=", ".join(["80"] * int(n_dest)),
        )
        if st.button("Aplicar valores rápidos de transporte"):
            try:
                filas_c = [
                    [_to_float_seguro(x, 0.0) for x in linea.split(",") if x.strip()]
                    for linea in txt_costos.splitlines()
                    if linea.strip()
                ]
                if len(filas_c) == int(n_orig) and all(len(f) == int(n_dest) for f in filas_c):
                    st.session_state["trans_costos"] = pd.DataFrame(
                        filas_c, index=origenes, columns=destinos
                    )
                of_vals = [_to_float_seguro(x, 0.0) for x in txt_oferta.split(",") if x.strip()]
                if len(of_vals) == int(n_orig):
                    st.session_state["trans_oferta"] = pd.DataFrame(
                        {"Oferta": of_vals}, index=origenes
                    )
                de_vals = [_to_float_seguro(x, 0.0) for x in txt_demanda.split(",") if x.strip()]
                if len(de_vals) == int(n_dest):
                    st.session_state["trans_demanda"] = pd.DataFrame(
                        {"Demanda": de_vals}, index=destinos
                    )
                st.rerun()
            except Exception as e:
                st.warning(f"Revisa el formato de entrada rápida: {e}")

    base_costos = st.session_state.get(
        "trans_costos",
        pd.DataFrame(
            np.full((int(n_orig), int(n_dest)), 10.0),
            index=origenes,
            columns=destinos,
        ),
    ).reindex(index=origenes, columns=destinos).fillna(10.0)

    base_oferta = st.session_state.get(
        "trans_oferta",
        pd.DataFrame({"Oferta": [100.0] * int(n_orig)}, index=origenes),
    ).reindex(index=origenes).fillna(100.0)

    base_demanda = st.session_state.get(
        "trans_demanda",
        pd.DataFrame({"Demanda": [80.0] * int(n_dest)}, index=destinos),
    ).reindex(index=destinos).fillna(80.0)

    df_costos = st.data_editor(base_costos, use_container_width=True)
    col_o, col_d = st.columns(2)
    df_oferta = col_o.data_editor(base_oferta, use_container_width=True)
    df_demanda = col_d.data_editor(base_demanda, use_container_width=True)

    costos_prev = df_costos.map(lambda v: _to_float_seguro(v, 0.0)).to_numpy(dtype=float)
    oferta_prev = df_oferta["Oferta"].apply(lambda v: _to_float_seguro(v, 0.0)).to_numpy(dtype=float)
    demanda_prev = df_demanda["Demanda"].apply(lambda v: _to_float_seguro(v, 0.0)).to_numpy(dtype=float)

    tot_o = float(np.sum(oferta_prev))
    tot_d = float(np.sum(demanda_prev))
    dif = tot_o - tot_d

    m1, m2, m3 = st.columns(3)
    m1.metric("Oferta total", f"{tot_o:g}")
    m2.metric("Demanda total", f"{tot_d:g}")
    m3.metric(
        "Balance",
        "Balanceado" if abs(dif) < 1e-9 else (f"Sobra oferta (+{dif:g})" if dif > 0 else f"Falta oferta ({dif:g})"),
    )

    if st.button("Calcular asignación óptima de transporte", type="primary"):
        try:
            costos = costos_prev.copy()
            oferta = oferta_prev.copy()
            demanda = demanda_prev.copy()
            orig_labels = list(origenes)
            dest_labels = list(destinos)
            nota_balance = "El modelo ya estaba balanceado."

            if tot_o > tot_d + 1e-9:
                dest_labels.append("Destino ficticio")
                demanda = np.append(demanda, tot_o - tot_d)
                costos = np.hstack([costos, np.zeros((costos.shape[0], 1))])
                nota_balance = f"Se agregó Destino ficticio con demanda {tot_o - tot_d:g} y costo 0."
            elif tot_d > tot_o + 1e-9:
                orig_labels.append("Origen ficticio")
                oferta = np.append(oferta, tot_d - tot_o)
                costos = np.vstack([costos, np.zeros((1, costos.shape[1]))])
                nota_balance = f"Se agregó Origen ficticio con oferta {tot_d - tot_o:g} y costo 0."

            m, n = costos.shape
            c_vec = costos.flatten()

            A_eq, b_eq = [], []
            for i in range(m):
                fila = np.zeros(m * n)
                fila[i * n : (i + 1) * n] = 1.0
                A_eq.append(fila)
                b_eq.append(oferta[i])

            for j in range(n):
                fila = np.zeros(m * n)
                fila[j::n] = 1.0
                A_eq.append(fila)
                b_eq.append(demanda[j])

            res = linprog(
                c_vec,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=(0, None),
                method="highs",
            )
            if res.success:
                plan = res.x.reshape((m, n))
                costo_total = float(np.sum(plan * costos))

                st.subheader("Resultado final")
                st.success(f"Costo mínimo de transporte: {costo_total:g}")
                st.dataframe(
                    pd.DataFrame(np.round(plan, 2),
