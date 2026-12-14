# ==============================================================================
# INICIO EXPOSICIÓN — PERSONA 1
# Temas: Presentación de la app, Método gráfico, Simplex / Gran M y Transporte
# ==============================================================================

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
        "Resuelve modelos lineales con tablas de iteración y pivoteo Gauss-Jordan.",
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
        "Calcula el flujo máximo con iteraciones F1, F2... y gráficos de red.",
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


def boton_volver_inicio():
    modulo_actual = st.session_state.get("modulo_activo", "modulo")
    if st.button("← Volver al inicio", key=f"volver_{modulo_actual}"):
        st.session_state["modulo_activo"] = "Inicio"
        st.rerun()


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


def _resolver_simplex_gran_m_tablas(
    c_orig: np.ndarray, restricciones: list, objetivo: str
):
    m_val = 1e5
    n_vars = len(c_orig)

    norm_restr = []
    for fila_x, signo, rhs in restricciones:
        f_arr = np.array(fila_x, dtype=float)
        b_val = float(rhs)
        s = signo.strip()
        if b_val < -1e-9:
            f_arr = -f_arr
            b_val = -b_val
            if s == "<=":
                s = ">="
            elif s == ">=":
                s = "<="
        norm_restr.append((f_arr, s, b_val))

    n_restr = len(norm_restr)
    extra_cols = []
    for idx, (_, signo, _) in enumerate(norm_restr):
        if signo == "<=":
            s_num = len([x for x in extra_cols if x[1] == "s"]) + 1
            extra_cols.append((f"s{s_num}", "s", idx))
        elif signo == ">=":
            e_num = len([x for x in extra_cols if x[1] == "e"]) + 1
            a_num = len([x for x in extra_cols if x[1] == "a"]) + 1
            extra_cols.append((f"e{e_num}", "e", idx))
            extra_cols.append((f"a{a_num}", "a", idx))
        elif signo == "=":
            a_num = len([x for x in extra_cols if x[1] == "a"]) + 1
            extra_cols.append((f"a{a_num}", "a", idx))

    total_cols = n_vars + len(extra_cols)
    nombres_cols = [f"x{i+1}" for i in range(n_vars)] + [
        x[0] for x in extra_cols
    ]

    T = np.zeros((n_restr + 1, total_cols + 1), dtype=float)
    base_vars = [""] * n_restr

    for r_idx, (f_arr, _, b_val) in enumerate(norm_restr):
        T[r_idx, :n_vars] = f_arr
        T[r_idx, -1] = b_val

    for c_idx, (nombre, tipo, r_idx) in enumerate(extra_cols):
        col_pos = n_vars + c_idx
        if tipo == "s":
            T[r_idx, col_pos] = 1.0
            base_vars[r_idx] = nombre
        elif tipo == "e":
            T[r_idx, col_pos] = -1.0
        elif tipo == "a":
            T[r_idx, col_pos] = 1.0
            base_vars[r_idx] = nombre

    signo_obj = 1.0 if objetivo == "Maximizar" else -1.0
    c_w = np.zeros(total_cols, dtype=float)
    c_w[:n_vars] = signo_obj * c_orig
    for c_idx, (_, tipo, _) in enumerate(extra_cols):
        if tipo == "a":
            c_w[n_vars + c_idx] = -m_val

    z_j = np.zeros(total_cols, dtype=float)
    rhs_z = 0.0
    for r_idx, b_name in enumerate(base_vars):
        if b_name:
            col_i = nombres_cols.index(b_name)
            z_j += c_w[col_i] * T[r_idx, :total_cols]
            rhs_z += c_w[col_i] * T[r_idx, -1]

    T[-1, :total_cols] = z_j - c_w
    T[-1, -1] = rhs_z

    def snapshot_df():
        filas_disp = []
        for r_idx in range(n_restr):
            fila_dict = {"Base": base_vars[r_idx] or "-"}
            for j, cname in enumerate(nombres_cols):
                fila_dict[cname] = round(float(T[r_idx, j]), 3)
            fila_dict["LD"] = round(float(T[r_idx, -1]), 3)
            filas_disp.append(fila_dict)
        fila_z = {"Base": "Z"}
        for j, cname in enumerate(nombres_cols):
            fila_z[cname] = round(float(T[-1, j]), 3)
        fila_z["LD"] = round(float(T[-1, -1]), 3)
        filas_disp.append(fila_z)
        return pd.DataFrame(filas_disp)

    pasos = [
        {
            "titulo": "Iteración 0 — Tabla inicial (Simplex / Gran M)",
            "detalle": "Se arma la tabla inicial con variables de holgura/exceso/artificiales y se calculan los costos reducidos en Z.",
            "tabla": snapshot_df(),
        }
    ]

    max_iter = 40
    it_num = 1
    while it_num <= max_iter:
        fila_z_vars = T[-1, :total_cols]
        col_entra = int(np.argmin(fila_z_vars))
        menor_val = float(fila_z_vars[col_entra])

        if menor_val >= -1e-7:
            break

        razones = []
        for r_idx in range(n_restr):
            denom = float(T[r_idx, col_entra])
            if denom > 1e-7:
                razon = float(T[r_idx, -1]) / denom
                razones.append((razon, r_idx))
            else:
                razones.append((float("inf"), r_idx))

        min_razon, fila_sale = min(razones, key=lambda x: x[0])
        if min_razon == float("inf"):
            raise ValueError(
                "El modelo es no acotado (no hay razón positiva válida en la columna pivote)."
            )

        pivote = float(T[fila_sale, col_entra])
        var_entra = nombres_cols[col_entra]
        var_sale = base_vars[fila_sale] or f"Fila {fila_sale + 1}"

        T[fila_sale, :] = T[fila_sale, :] / pivote
        base_vars[fila_sale] = var_entra

        for r_idx in range(n_restr + 1):
            if r_idx == fila_sale:
                continue
            factor = float(T[r_idx, col_entra])
            if abs(factor) > 1e-12:
                T[r_idx, :] = T[r_idx, :] - factor * T[fila_sale, :]

        pasos.append(
            {
                "titulo": f"Iteración {it_num} — Entra {var_entra}, Sale {var_sale}",
                "detalle": (
                    f"Pivote en fila '{var_sale}', columna '{var_entra}' = {pivote:g} "
                    f"(razón mínima = {min_razon:g}). Gauss-Jordan: se divide la fila pivote entre {pivote:g} "
                    f"y se hacen ceros en el resto de la columna '{var_entra}'."
                ),
                "tabla": snapshot_df(),
            }
        )
        it_num += 1

    for r_idx, b_name in enumerate(base_vars):
        if b_name.startswith("a") and float(T[r_idx, -1]) > 1e-5:
            raise ValueError(
                f"Solución no factible: la variable artificial '{b_name}' permanece positiva ({T[r_idx, -1]:g})."
            )

    valores_x = np.zeros(n_vars, dtype=float)
    for i in range(n_vars):
        nombre_x = f"x{i+1}"
        if nombre_x in base_vars:
            idx_b = base_vars.index(nombre_x)
            valores_x[i] = max(0.0, float(T[idx_b, -1]))

    z_final = float(np.dot(c_orig, valores_x))
    return z_final, valores_x, pasos


# ==============================================================================
# INICIO EXPOSICIÓN — PERSONA 2 (Parte 1: Motor de Dijkstra)
# Temas: Asignación, Árbol de expansión mínima (Kruskal) y Ruta más corta (Dijkstra)
# ==============================================================================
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
                raise ValueError("Dijkstra requiere pesos no negativos (≥ 0).")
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


# ==============================================================================
# INICIO EXPOSICIÓN — PERSONA 3 (Parte 1: Motores de Flujo máximo y CPM)
# Temas: Flujo máximo, Ruta crítica (CPM) y cierre general
# ==============================================================================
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

    G_layout = nx.DiGraph()
    for u, v in cap_dir:
        G_layout.add_edge(u, v)
    pos_fija = nx.spring_layout(G_layout, seed=42)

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

        estado_arcos = {}
        for (u, v), cap_orig in cap_dir.items():
            restante = res_cap.get((u, v), 0.0)
            usado = max(0.0, cap_orig - restante)
            estado_arcos[(u, v)] = (usado, cap_orig, restante)

        iteraciones.append(
            {
                "Iteración": f"Iteración {paso} (F{paso})",
                "Ruta": " → ".join(camino),
                "aristas_ruta": set(aristas_ruta),
                "Flujo (Fk)": round(f_k, 4),
                "Acumulado": round(flujo_total, 4),
                "Actualización": " ; ".join(cambios),
                "estado_arcos": estado_arcos,
                "pos": pos_fija,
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


def _graficar_red_flujo(arcos_lista, df_resumen, fuente: str, sumidero: str):
    G = nx.DiGraph()
    flujo_map = {}
    for _, row in df_resumen.iterrows():
        flujo_map[(str(row["Origen"]), str(row["Destino"]))] = (
            float(row["Flujo enviado"]),
            float(row["Capacidad"]),
        )

    for u, v, cap in arcos_lista:
        if u and v:
            f_env, c_tot = flujo_map.get((u, v), (0.0, float(cap)))
            G.add_edge(u, v, flujo=f_env, capacidad=c_tot)

    if len(G.nodes()) == 0:
        return None

    pos = nx.spring_layout(G, seed=42)
    colores_nodos = [
        "#16a34a" if n == fuente else ("#e74c3c" if n == sumidero else "#1d4ed8")
        for n in G.nodes()
    ]

    colores_aristas = []
    anchos = []
    etiquetas = {}
    for u, v, data in G.edges(data=True):
        f_env = data["flujo"]
        c_tot = data["capacidad"]
        saturado = abs(f_env - c_tot) < 1e-7 and c_tot > 0
        colores_aristas.append(
            "#e74c3c" if saturado else ("#2563eb" if f_env > 0 else "#94a3b8")
        )
        anchos.append(2.8 if f_env > 0 else 1.5)
        etiquetas[(u, v)] = f"{f_env:g}/{c_tot:g}"

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    nx.draw(
        G,
        pos,
        ax=ax,
        with_labels=True,
        node_color=colores_nodos,
        font_color="white",
        font_weight="bold",
        node_size=1250,
        edge_color=colores_aristas,
        width=anchos,
        arrows=True,
        arrowsize=18,
    )
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=etiquetas, ax=ax, font_size=8.5
    )
    ax.set_title(
        "Red de Flujo Máximo (Flujo enviado / Capacidad)", fontweight="bold"
    )
    ax.axis("off")
    plt.tight_layout()
    return fig


def _graficar_iteracion_flujo(it_data: dict, fuente: str, sumidero: str):
    G = nx.DiGraph()
    estado = it_data["estado_arcos"]
    aristas_ruta = it_data["aristas_ruta"]
    pos = it_data["pos"]

    for (u, v), (usado, cap_orig, restante) in estado.items():
        G.add_edge(u, v, usado=usado, cap=cap_orig, restante=restante)

    if len(G.nodes()) == 0:
        return None

    colores_nodos = [
        "#16a34a" if n == fuente else ("#e74c3c" if n == sumidero else "#1d4ed8")
        for n in G.nodes()
    ]
    colores_aristas = [
        "#e74c3c" if (u, v) in aristas_ruta else "#94a3b8"
        for u, v in G.edges()
    ]
    anchos = [2.8 if (u, v) in aristas_ruta else 1.4 for u, v in G.edges()]
    etiquetas = {
        (u, v): f"{d['usado']:g}/{d['cap']:g} (r:{d['restante']:g})"
        for u, v, d in G.edges(data=True)
    }

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    nx.draw(
        G,
        pos,
        ax=ax,
        with_labels=True,
        node_color=colores_nodos,
        font_color="white",
        font_weight="bold",
        node_size=1050,
        edge_color=colores_aristas,
        width=anchos,
        arrows=True,
        arrowsize=15,
    )
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=etiquetas, ax=ax, font_size=7.5
    )
    ax.set_title(
        f"{it_data['Iteración']} — Ruta: {it_data['Ruta']}",
        fontsize=10,
        fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    return fig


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
            f"{act}
"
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


# ==============================================================================
# CONTINÚA EXPOSICIÓN — PERSONA 1 (Vistas de Inicio, Gráfico, Simplex y Transporte)
# ==============================================================================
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
    boton_volver_inicio()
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

    eb1, eb2, eb3, _ = st.columns([1.2, 1.2, 1.3, 1.3])
    if eb1.button("Ejemplo Wyndor (Max)"):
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

    if eb2.button("Ejemplo Mezcla (Max)"):
        st.session_state["grafico_obj"] = "Maximizar"
        st.session_state["grafico_c1"] = 5.0
        st.session_state["grafico_c2"] = 4.0
        st.session_state["grafico_df"] = pd.DataFrame(
            [
                {"a1": 6.0, "a2": 4.0, "Signo": "<=", "b": 24.0},
                {"a1": 1.0, "a2": 2.0, "Signo": "<=", "b": 6.0},
                {"a1": -1.0, "a2": 1.0, "Signo": "<=", "b": 1.0},
                {"a1": 0.0, "a2": 1.0, "Signo": "<=", "b": 2.0},
            ]
        )
        st.rerun()

    if eb3.button("Ejemplo Minimizar (≥)"):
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
                candidatos_info.append(
                    (b / a1, 0.0, f"Corte eje x₁ ({a1:g}x₁={b:g})")
                )
            if abs(a2) > 1e-9:
                candidatos_info.append(
                    (0.0, b / a2, f"Corte eje x₂ ({a2:g}x₂={b:g})")
                )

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
    boton_volver_inicio()
    st.write(
        "Resuelve modelos lineales con variables ≥ 0 y restricciones ≤, ≥ o = mediante **Simplex / Gran M** y pivoteo **Gauss-Jordan**."
    )

    if "simplex_ver" not in st.session_state:
        st.session_state["simplex_ver"] = 0
        st.session_state["simplex_obj"] = "Maximizar"
        st.session_state["simplex_c"] = "3, 5"
        st.session_state["simplex_df"] = pd.DataFrame(
            [
                {"x1": 1.0, "x2": 0.0, "Signo": "<=", "LD": 4.0},
                {"x1": 0.0, "x2": 2.0, "Signo": "<=", "LD": 12.0},
                {"x1": 3.0, "x2": 2.0, "Signo": "<=", "LD": 18.0},
            ]
        )

    sb1, sb2, _ = st.columns([1.4, 1.4, 2.2])
    if sb1.button("Ejemplo Maximizar", use_container_width=True):
        st.session_state["simplex_obj"] = "Maximizar"
        st.session_state["simplex_c"] = "3, 5"
        st.session_state["simplex_df"] = pd.DataFrame(
            [
                {"x1": 1.0, "x2": 0.0, "Signo": "<=", "LD": 4.0},
                {"x1": 0.0, "x2": 2.0, "Signo": "<=", "LD": 12.0},
                {"x1": 3.0, "x2": 2.0, "Signo": "<=", "LD": 18.0},
            ]
        )
        st.session_state["simplex_ver"] += 1
        st.rerun()

    if sb2.button("Ejemplo Gran M (≥ / =)", use_container_width=True):
        st.session_state["simplex_obj"] = "Minimizar"
        st.session_state["simplex_c"] = "4, 1"
        st.session_state["simplex_df"] = pd.DataFrame(
            [
                {"x1": 3.0, "x2": 1.0, "Signo": "=", "LD": 3.0},
                {"x1": 4.0, "x2": 3.0, "Signo": ">=", "LD": 6.0},
                {"x1": 1.0, "x2": 2.0, "Signo": "<=", "LD": 4.0},
            ]
        )
        st.session_state["simplex_ver"] += 1
        st.rerun()

    ver = st.session_state["simplex_ver"]

    objetivo = st.selectbox(
        "Tipo de optimización",
        ["Maximizar", "Minimizar"],
        index=0 if st.session_state["simplex_obj"] == "Maximizar" else 1,
        key=f"s_obj_{ver}",
    )
    c_txt = st.text_input(
        "Coeficientes de Z (separados por coma)",
        value=st.session_state["simplex_c"],
        key=f"s_c_{ver}",
    )

    restr_df = st.data_editor(
        st.session_state["simplex_df"],
        num_rows="dynamic",
        use_container_width=True,
        key=f"s_df_{ver}",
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
            restr_lista = []
            for _, r in restr_df.iterrows():
                fila = [_to_float_seguro(r.get(col), 0.0) for col in cols_vars]
                rhs = _to_float_seguro(r.get("LD"), 0.0)
                signo = str(r.get("Signo", "<=") or "<=").strip()
                if signo in ("<=", ">=", "="):
                    restr_lista.append((fila, signo, rhs))

            if not restr_lista:
                raise ValueError("Ingresa al menos una restricción válida.")

            z_final, valores_x, pasos = _resolver_simplex_gran_m_tablas(
                c, restr_lista, objetivo
            )

            st.subheader("Resultado final")
            st.success(f"Solución óptima encontrada → Z = {z_final:g}")
            df_sol = pd.DataFrame(
                {
                    "Variable": [f"x{i+1}" for i in range(n_vars)],
                    "Valor óptimo": [round(float(v), 4) for v in valores_x],
                }
            )
            st.dataframe(df_sol, use_container_width=True, hide_index=True)

            with st.expander("Ver procedimiento (tablas y Gauss-Jordan)"):
                for paso in pasos:
                    st.markdown(f"**{paso['titulo']}**")
                    st.write(paso["detalle"])
                    st.dataframe(
                        paso["tabla"], use_container_width=True, hide_index=True
                    )
        except Exception as e:
            st.error(f"No se pudo resolver el modelo: {e}")


def render_transporte():
    st.title("Modelo de Transporte")
    boton_volver_inicio()
    st.write(
        "Define la matriz de costos unitarios, la oferta de cada origen y la demanda de cada destino."
    )

    c1, c2 = st.columns(2)
    n_orig = c1.number_input(
        "Número de orígenes", min_value=2, max_value=6, value=2
    )
    n_dest = c2.number_input(
        "Número de destinos", min_value=2, max_value=6, value=3
    )

    origenes = [f"Origen {i+1}" for i in range(int(n_orig))]
    destinos = [f"Destino {j+1}" for j in range(int(n_dest))]

    with st.expander("Carga rápida de costos, oferta y demanda"):
        txt_costos = st.text_area(
            "Filas de costos separadas por coma (una fila por origen)",
            value="\n".join(
                [", ".join(["10"] * int(n_dest)) for _ in range(int(n_orig))]
            ),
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
                    [
                        _to_float_seguro(x, 0.0)
                        for x in linea.split(",")
                        if x.strip()
                    ]
                    for linea in txt_costos.splitlines()
                    if linea.strip()
                ]
                if len(filas_c) == int(n_orig) and all(
                    len(f) == int(n_dest) for f in filas_c
                ):
                    st.session_state["trans_costos"] = pd.DataFrame(
                        filas_c, index=origenes, columns=destinos
                    )
                of_vals = [
                    _to_float_seguro(x, 0.0)
                    for x in txt_oferta.split(",")
                    if x.strip()
                ]
                if len(of_vals) == int(n_orig):
                    st.session_state["trans_oferta"] = pd.DataFrame(
                        {"Oferta": of_vals}, index=origenes
                    )
                de_vals = [
                    _to_float_seguro(x, 0.0)
                    for x in txt_demanda.split(",")
                    if x.strip()
                ]
                if len(de_vals) == int(n_dest):
                    st.session_state["trans_demanda"] = pd.DataFrame(
                        {"Demanda": de_vals}, index=destinos
                    )
                st.rerun()
            except Exception as e:
                st.warning(f"Revisa el formato de entrada rápida: {e}")

    base_costos = (
        st.session_state.get(
            "trans_costos",
            pd.DataFrame(
                np.full((int(n_orig), int(n_dest)), 10.0),
                index=origenes,
                columns=destinos,
            ),
        )
        .reindex(index=origenes, columns=destinos)
        .fillna(10.0)
    )

    base_oferta = (
        st.session_state.get(
            "trans_oferta",
            pd.DataFrame({"Oferta": [100.0] * int(n_orig)}, index=origenes),
        )
        .reindex(index=origenes)
        .fillna(100.0)
    )

    base_demanda = (
        st.session_state.get(
            "trans_demanda",
            pd.DataFrame({"Demanda": [80.0] * int(n_dest)}, index=destinos),
        )
        .reindex(index=destinos)
        .fillna(80.0)
    )

    df_costos = st.data_editor(base_costos, use_container_width=True)
    col_o, col_d = st.columns(2)
    df_oferta = col_o.data_editor(base_oferta, use_container_width=True)
    df_demanda = col_d.data_editor(base_demanda, use_container_width=True)

    costos_prev = df_costos.map(lambda v: _to_float_seguro(v, 0.0)).to_numpy(
        dtype=float
    )
    oferta_prev = (
        df_oferta["Oferta"]
        .apply(lambda v: _to_float_seguro(v, 0.0))
        .to_numpy(dtype=float)
    )
    demanda_prev = (
        df_demanda["Demanda"]
        .apply(lambda v: _to_float_seguro(v, 0.0))
        .to_numpy(dtype=float)
    )

    tot_o = float(np.sum(oferta_prev))
    tot_d = float(np.sum(demanda_prev))
    dif = tot_o - tot_d

    m1, m2, m3 = st.columns(3)
    m1.metric("Oferta total", f"{tot_o:g}")
    m2.metric("Demanda total", f"{tot_d:g}")
    m3.metric(
        "Balance",
        "Balanceado"
        if abs(dif) < 1e-9
        else (f"Sobra oferta (+{dif:g})" if dif > 0 else f"Falta oferta ({dif:g})"),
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
                    pd.DataFrame(
                        np.round(plan, 2), index=orig_labels, columns=dest_labels
                    ),
                    use_container_width=True,
                )

                envios = []
                for i in range(m):
                    for j in range(n):
                        cant = float(plan[i, j])
                        if cant > 1e-4:
                            c_unit = float(costos[i, j])
                            envios.append(
                                {
                                    "Origen": orig_labels[i],
                                    "Destino": dest_labels[j],
                                    "Unidades": round(cant, 2),
                                    "Costo unitario": round(c_unit, 2),
                                    "Subtotal": round(cant * c_unit, 2),
                                }
                            )
                if envios:
                    df_env = pd.DataFrame(envios)
                    st.download_button(
                        "Descargar plan en CSV",
                        data=df_a_csv_bytes(df_env),
                        file_name="transporte_optimo.csv",
                        mime="text/csv",
                    )
                    with st.expander("Ver procedimiento"):
                        st.write(nota_balance)
                        st.dataframe(
                            df_env, use_container_width=True, hide_index=True
                        )
            else:
                st.error(f"No se encontró solución factible: {res.message}")
        except Exception as e:
            st.error(f"Error al calcular transporte: {e}")


# ==============================================================================
# CONTINÚA EXPOSICIÓN — PERSONA 2 (Parte 2: Vista de Asignación)
# ==============================================================================
def render_asignacion():
    st.title("Problema de Asignación")
    boton_volver_inicio()
    st.write(
        "Asigna un recurso o trabajador a cada tarea minimizando el costo o tiempo total."
    )

    n = st.number_input(
        "Tamaño de la matriz (N × N)", min_value=2, max_value=6, value=3
    )
    nombres = [f"Elemento {i+1}" for i in range(int(n))]
    tareas = [f"Tarea {j+1}" for j in range(int(n))]

    with st.expander("Carga rápida de matriz (una fila por línea)"):
        txt_m = st.text_area(
            "Valores separados por coma",
            value="\n".join(
                [", ".join(["10"] * int(n)) for _ in range(int(n))]
            ),
            height=90,
        )
        if st.button("Aplicar matriz rápida"):
            filas = [
                [
                    _to_float_seguro(x, 0.0)
                    for x in linea.split(",")
                    if x.strip()
                ]
                for linea in txt_m.splitlines()
                if linea.strip()
            ]
            if len(filas) == int(n) and all(len(f) == int(n) for f in filas):
                st.session_state["asig_mat"] = pd.DataFrame(
                    filas, index=nombres, columns=tareas
                )
                st.rerun()
            else:
                st.warning(
                    f"Ingresa exactamente {int(n)} filas con {int(n)} números cada una."
                )

    base_mat = (
        st.session_state.get(
            "asig_mat",
            pd.DataFrame(
                np.full((int(n), int(n)), 10.0), index=nombres, columns=tareas
            ),
        )
        .reindex(index=nombres, columns=tareas)
        .fillna(10.0)
    )

    df_mat = st.data_editor(base_mat, use_container_width=True)

    if st.button("Calcular asignación óptima", type="primary"):
        try:
            mat = df_mat.map(lambda v: _to_float_seguro(v, 0.0)).to_numpy(
                dtype=float
            )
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
                st.subheader("Resultado final")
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
                df_pares = pd.DataFrame(pares)
                st.dataframe(df_pares, use_container_width=True, hide_index=True)

                with st.expander("Ver procedimiento"):
                    st.write(
                        "Se modela cada asignación con restricción de 1 recurso por tarea y 1 tarea por recurso (resuelto con HiGHS)."
                    )
                    st.dataframe(
                        df_pares, use_container_width=True, hide_index=True
                    )
            else:
                st.error(f"No se pudo resolver la asignación: {res.message}")
        except Exception as e:
            st.error(f"Error en asignación: {e}")


# ==============================================================================
# CONTINÚA EXPOSICIÓN — PERSONA 3 (Parte 2: Vista de Flujo máximo)
# ==============================================================================
def render_flujo_maximo():
    st.title("Flujo Máximo")
    boton_volver_inicio()
    st.write(
        "Carga rápido los arcos (`Origen`, `Destino`, `Capacidad`) y revisa el resultado final, el gráfico y las iteraciones."
    )

    if "flujo_df" not in st.session_state:
        st.session_state["flujo_df"] = pd.DataFrame(
            [
                {"Origen": "S", "Destino": "A", "Capacidad": 10.0},
                {"Origen": "S", "Destino": "B", "Capacidad": 8.0},
                {"Origen": "A", "Destino": "B", "Capacidad": 5.0},
                {"Origen": "A", "Destino": "T", "Capacidad": 7.0},
                {"Origen": "B", "Destino": "T", "Capacidad": 10.0},
            ]
        )

    b1, b2, b3 = st.columns(3)
    if b1.button("Ejemplo S → T", use_container_width=True):
        st.session_state["flujo_df"] = pd.DataFrame(
            [
                {"Origen": "S", "Destino": "A", "Capacidad": 10.0},
                {"Origen": "S", "Destino": "B", "Capacidad": 8.0},
                {"Origen": "A", "Destino": "B", "Capacidad": 5.0},
                {"Origen": "A", "Destino": "T", "Capacidad": 7.0},
                {"Origen": "B", "Destino": "T", "Capacidad": 10.0},
            ]
        )
        st.rerun()

    if b2.button("Ejemplo Red (O → T)", use_container_width=True):
        st.session_state["flujo_df"] = pd.DataFrame(
            [
                {"Origen": "O", "Destino": "A", "Capacidad": 5.0},
                {"Origen": "O", "Destino": "B", "Capacidad": 7.0},
                {"Origen": "O", "Destino": "C", "Capacidad": 4.0},
                {"Origen": "A", "Destino": "B", "Capacidad": 1.0},
                {"Origen": "A", "Destino": "D", "Capacidad": 3.0},
                {"Origen": "B", "Destino": "D", "Capacidad": 9.0},
                {"Origen": "B", "Destino": "E", "Capacidad": 5.0},
                {"Origen": "C", "Destino": "E", "Capacidad": 4.0},
                {"Origen": "D", "Destino": "T", "Capacidad": 7.0},
                {"Origen": "E", "Destino": "D", "Capacidad": 1.0},
                {"Origen": "E", "Destino": "T", "Capacidad": 6.0},
            ]
        )
        st.rerun()

    if b3.button("Vaciar tabla", use_container_width=True):
        st.session_state["flujo_df"] = pd.DataFrame(
            columns=["Origen", "Destino", "Capacidad"]
        )
        st.rerun()

    with st.expander("Carga rápida por texto o CSV"):
        texto_rapido = st.text_area(
            "Una conexión por línea: Origen Destino Capacidad",
            value="O A 5\nO B 7\nO C 4\nA D 3\nB E 5\nC E 4\nD T 7\nE T 6",
            height=110,
        )
        if st.button("Aplicar texto a flujo"):
            df_txt = _parsear_arcos_texto(texto_rapido, "Capacidad")
            if not df_txt.empty:
                st.session_state["flujo_df"] = df_txt
                st.rerun()

        archivo_csv = st.file_uploader(
            "O sube CSV (Origen, Destino, Capacidad)",
            type=["csv"],
            key="csv_flujo",
        )
        if archivo_csv is not None:
            df_csv = pd.read_csv(archivo_csv)
            if {"Origen", "Destino", "Capacidad"}.issubset(df_csv.columns):
                st.session_state["flujo_df"] = df_csv[
                    ["Origen", "Destino", "Capacidad"]
                ]
                st.rerun()

    df_arcos = st.data_editor(
        st.session_state["flujo_df"],
        num_rows="dynamic",
        use_container_width=True,
    )

    c1, c2 = st.columns(2)
    fuente = c1.text_input("Nodo fuente / inicio", value="S").strip()
    sumidero = c2.text_input("Nodo sumidero / fin", value="T").strip()

    if st.button("Calcular Flujo Máximo", type="primary"):
        try:
            arcos_lista = []
            for _, r in df_arcos.iterrows():
                u = str(r.get("Origen", "") or "").strip()
                v = str(r.get("Destino", "") or "").strip()
                cap = _to_float_seguro(r.get("Capacidad"), 0.0)
                if u and v:
                    arcos_lista.append((u, v, cap))

            valor_flujo, iteraciones, df_resumen = _flujo_maximo_iteraciones(
                arcos_lista, fuente, sumidero
            )

            st.subheader("Resultado final")
            col_m1, col_m2 = st.columns(2)
            col_m1.metric("Flujo máximo total", f"{valor_flujo:g}")
            col_m2.metric("Iteraciones realizadas", str(len(iteraciones)))
            st.dataframe(df_resumen, use_container_width=True, hide_index=True)

            fig_flujo = _graficar_red_flujo(
                arcos_lista, df_resumen, fuente, sumidero
            )
            if fig_flujo is not None:
                st.pyplot(fig_flujo)

            st.download_button(
                "Descargar resumen en CSV",
                data=df_a_csv_bytes(df_resumen),
                file_name="flujo_maximo.csv",
                mime="text/csv",
            )

            with st.expander("Ver procedimiento (iteraciones F1, F2... y gráficos)"):
                if iteraciones:
                    for it in iteraciones:
                        st.markdown(
                            f"**{it['Iteración']}** — Ruta: `{it['Ruta']}` | "
                            f"**Flujo (Fk):** `{it['Flujo (Fk)']:g}` | "
                            f"**Acumulado:** `{it['Acumulado']:g}`"
                        )
                        st.caption(it["Actualización"])
                        fig_it = _graficar_iteracion_flujo(it, fuente, sumidero)
                        if fig_it is not None:
                            st.pyplot(fig_it)
                    tabla_res = [
                        {
                            "Iteración": x["Iteración"],
                            "Ruta": x["Ruta"],
                            "Flujo (Fk)": x["Flujo (Fk)"],
                            "Acumulado": x["Acumulado"],
                            "Actualización": x["Actualización"],
                        }
                        for x in iteraciones
                    ]
                    st.dataframe(
                        pd.DataFrame(tabla_res),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No hay ruta de avance desde el origen al destino.")
        except Exception as e:
            st.error(f"Error al calcular flujo máximo: {e}")


# ==============================================================================
# CONTINÚA EXPOSICIÓN — PERSONA 2 (Parte 3: Vistas de Ruta más corta y MST/Kruskal)
# ==============================================================================
def render_ruta_mas_corta():
    st.title("Ruta Más Corta")
    boton_volver_inicio()
    st.write(
        "Define los enlaces (`Origen`, `Destino`, `Peso`) y consulta el resultado final o el detalle de etiquetas."
    )

    if "ruta_df" not in st.session_state:
        st.session_state["ruta_df"] = pd.DataFrame(
            [
                {"Origen": "A", "Destino": "B", "Peso": 4.0},
                {"Origen": "A", "Destino": "C", "Peso": 2.0},
                {"Origen": "C", "Destino": "B", "Peso": 1.0},
                {"Origen": "B", "Destino": "D", "Peso": 5.0},
                {"Origen": "C", "Destino": "D", "Peso": 8.0},
            ]
        )

    rb1, rb2, _ = st.columns([1.3, 1.3, 2.4])
    if rb1.button("Ejemplo A → D"):
        st.session_state["ruta_df"] = pd.DataFrame(
            [
                {"Origen": "A", "Destino": "B", "Peso": 4.0},
                {"Origen": "A", "Destino": "C", "Peso": 2.0},
                {"Origen": "C", "Destino": "B", "Peso": 1.0},
                {"Origen": "B", "Destino": "D", "Peso": 5.0},
                {"Origen": "C", "Destino": "D", "Peso": 8.0},
            ]
        )
        st.rerun()

    if rb2.button("Ejemplo Red (1 → 6)"):
        st.session_state["ruta_df"] = pd.DataFrame(
            [
                {"Origen": "1", "Destino": "2", "Peso": 7.0},
                {"Origen": "1", "Destino": "3", "Peso": 9.0},
                {"Origen": "1", "Destino": "6", "Peso": 14.0},
                {"Origen": "2", "Destino": "3", "Peso": 10.0},
                {"Origen": "2", "Destino": "4", "Peso": 15.0},
                {"Origen": "3", "Destino": "4", "Peso": 11.0},
                {"Origen": "3", "Destino": "6", "Peso": 2.0},
                {"Origen": "4", "Destino": "5", "Peso": 6.0},
                {"Origen": "5", "Destino": "6", "Peso": 9.0},
            ]
        )
        st.rerun()

    dirigido = st.checkbox("Grafo dirigido", value=True)

    with st.expander("Carga rápida por texto o CSV"):
        txt_r = st.text_area(
            "Una conexión por línea: Origen Destino Peso",
            value="A B 4\nA C 2\nC B 1\nB D 5\nC D 8",
            height=95,
        )
        if st.button("Aplicar texto a ruta"):
            df_txt = _parsear_arcos_texto(txt_r, "Peso")
            if not df_txt.empty:
                st.session_state["ruta_df"] = df_txt
                st.rerun()

        archivo_csv = st.file_uploader(
            "O sube CSV (Origen, Destino, Peso)",
            type=["csv"],
            key="csv_ruta",
        )
        if archivo_csv is not None:
            df_csv = pd.read_csv(archivo_csv)
            if {"Origen", "Destino", "Peso"}.issubset(df_csv.columns):
                st.session_state["ruta_df"] = df_csv[
                    ["Origen", "Destino", "Peso"]
                ]
                st.rerun()

    df_arcos = st.data_editor(
        st.session_state["ruta_df"],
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
                u = str(r.get("Origen", "") or "").strip()
                v = str(r.get("Destino", "") or "").strip()
                peso = _to_float_seguro(r.get("Peso"), 0.0)
                if u and v:
                    G.add_edge(u, v, weight=peso)

            camino, costo, pasos_dijkstra = _dijkstra_paso_a_paso(
                G, origen, destino, dirigido
            )

            st.subheader("Resultado final")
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
            nx.draw_networkx_edge_labels(
                G, pos, edge_labels=etiquetas, ax=ax
            )
            ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)

            with st.expander(
                "Ver procedimiento (etiquetas y tiempos permanentes — Dijkstra)"
            ):
                st.write(
                    "En cada paso se fija el **tiempo permanente** del nodo con menor etiqueta provisional actual y se actualizan las etiquetas de sus vecinos."
                )
                st.dataframe(
                    pd.DataFrame(pasos_dijkstra),
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as e:
            st.error(f"Error al calcular ruta más corta: {e}")


def render_mst():
    st.title("Árbol de Expansión Mínima")
    boton_volver_inicio()
    st.write(
        "Ingresa las conexiones (`Origen`, `Destino`, `Costo`) para obtener el árbol de expansión de menor peso total."
    )

    if "mst_df" not in st.session_state:
        st.session_state["mst_df"] = pd.DataFrame(
            [
                {"Origen": "1", "Destino": "2", "Costo": 4.0},
                {"Origen": "1", "Destino": "3", "Costo": 2.0},
                {"Origen": "2", "Destino": "3", "Costo": 5.0},
                {"Origen": "2", "Destino": "4", "Costo": 10.0},
                {"Origen": "3", "Destino": "5", "Costo": 3.0},
                {"Origen": "5", "Destino": "4", "Costo": 4.0},
            ]
        )

    with st.expander("Carga rápida por texto o CSV"):
        txt_mst = st.text_area(
            "Una conexión por línea: Origen Destino Costo",
            value="1 2 4\n1 3 2\n2 3 5\n2 4 10\n3 5 3\n5 4 4",
            height=95,
        )
        if st.button("Aplicar texto a MST"):
            df_txt = _parsear_arcos_texto(txt_mst, "Costo")
            if not df_txt.empty:
                st.session_state["mst_df"] = df_txt
                st.rerun()

        archivo_csv = st.file_uploader(
            "O sube CSV (Origen, Destino, Costo)",
            type=["csv"],
            key="csv_mst",
        )
        if archivo_csv is not None:
            df_csv = pd.read_csv(archivo_csv)
            if {"Origen", "Destino", "Costo"}.issubset(df_csv.columns):
                st.session_state["mst_df"] = df_csv[
                    ["Origen", "Destino", "Costo"]
                ]
                st.rerun()

    df_arcos = st.data_editor(
        st.session_state["mst_df"],
        num_rows="dynamic",
        use_container_width=True,
    )

    if st.button("Calcular Árbol de Expansión Mínima", type="primary"):
        try:
            G = nx.Graph()
            aristas_todas = []
            for _, r in df_arcos.iterrows():
                u = str(r.get("Origen", "") or "").strip()
                v = str(r.get("Destino", "") or "").strip()
                costo = _to_float_seguro(r.get("Costo"), 0.0)
                if u and v:
                    G.add_edge(u, v, weight=costo)
                    aristas_todas.append((costo, u, v))

            mst = nx.minimum_spanning_tree(
                G, weight="weight", algorithm="kruskal"
            )
            peso_total = sum(
                data["weight"] for _, _, data in mst.edges(data=True)
            )

            st.subheader("Resultado final")
            st.success(f"Peso total del árbol de expansión mínima: {peso_total:g}")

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
            plt.tight_layout()
            st.pyplot(fig)

            with st.expander("Ver procedimiento (algoritmo de Kruskal)"):
                st.write(
                    "Se ordenan las aristas de menor a mayor costo y se incorporan las que no forman ciclo."
                )
                orden_kruskal = [
                    {
                        "Origen": u,
                        "Destino": v,
                        "Costo": c,
                        "Incluida en MST": (
                            "Sí"
                            if tuple(sorted((u, v))) in mst_set
                            else "No (forma ciclo)"
                        ),
                    }
                    for c, u, v in sorted(aristas_todas, key=lambda x: x[0])
                ]
                st.dataframe(
                    pd.DataFrame(orden_kruskal),
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as e:
            st.error(f"Error al calcular MST: {e}")


# ==============================================================================
# CONTINÚA EXPOSICIÓN — PERSONA 3 (Parte 3: Vista de CPM, main y cierre)
# ==============================================================================
def render_cpm():
    st.title("Ruta Crítica (CPM)")
    boton_volver_inicio()
    st.write(
        "Ingresa actividades, duración y predecesoras para ver el resultado final y el procedimiento de tiempos."
    )

    if "cpm_df" not in st.session_state:
        st.session_state["cpm_df"] = pd.DataFrame(
            [
                {"Actividad": "A", "Duracion": 4.0, "Predecesoras": "-"},
                {"Actividad": "B", "Duracion": 3.0, "Predecesoras": "A"},
                {"Actividad": "C", "Duracion": 2.0, "Predecesoras": "A"},
                {"Actividad": "D", "Duracion": 5.0, "Predecesoras": "B"},
                {"Actividad": "E", "Duracion": 4.0, "Predecesoras": "C"},
                {"Actividad": "F", "Duracion": 3.0, "Predecesoras": "D, E"},
            ]
        )

    with st.expander("Carga rápida por texto o CSV"):
        txt_cpm = st.text_area(
            "Una actividad por línea: Actividad Duracion Predecesoras",
            value="A 4 -\nB 3 A\nC 2 A\nD 5 B\nE 4 C\nF 3 D,E",
            height=115,
        )
        if st.button("Aplicar texto a CPM"):
            df_txt = _parsear_cpm_texto(txt_cpm)
            if not df_txt.empty:
                st.session_state["cpm_df"] = df_txt
                st.rerun()

        archivo_csv = st.file_uploader(
            "O sube CSV (Actividad, Duracion, Predecesoras)",
            type=["csv"],
            key="csv_cpm",
        )
        if archivo_csv is not None:
            df_csv = pd.read_csv(archivo_csv)
            if {"Actividad", "Duracion", "Predecesoras"}.issubset(
                df_csv.columns
            ):
                st.session_state["cpm_df"] = df_csv[
                    ["Actividad", "Duracion", "Predecesoras"]
                ]
                st.rerun()

    actividades_df = st.data_editor(
        st.session_state["cpm_df"],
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
            resultados_df, duracion_total, nodos, orden_top = calcular_cpm(
                actividades_df
            )
            ruta_acts = resultados_df.loc[
                resultados_df["Ruta Crítica"] == "Sí", "Actividad"
            ].tolist()

            st.subheader("Resultado final")
            col1, col2 = st.columns(2)
            col1.metric("Duración total del proyecto", f"{duracion_total:g}")
            col2.metric(
                "Ruta crítica",
                " → ".join(ruta_acts) if ruta_acts else "No definida",
            )

            st.dataframe(
                resultados_df, use_container_width=True, hide_index=True
            )
            st.download_button(
                "Descargar tabla CPM en CSV",
                data=df_a_csv_bytes(resultados_df),
                file_name="ruta_critica_cpm.csv",
                mime="text/csv",
            )

            st.subheader("Diagrama de red")
            st.pyplot(graficar_red_cpm(nodos))

            with st.expander(
                "Ver procedimiento (orden topológico, pase adelante y atrás)"
            ):
                st.markdown(f"**Orden topológico:** `{' → '.join(orden_top)}`")
                st.markdown(
                    "**Pase hacia adelante:** `ES = max(EF predecesoras)`, `EF = ES + Duración`."
                )
                st.markdown(
                    "**Pase hacia atrás:** `LF = min(LS sucesoras)` (o duración total al final), `LS = LF - Duración`, `Holgura = LS - ES`."
                )
                st.dataframe(
                    resultados_df, use_container_width=True, hide_index=True
                )
        except Exception as e:
            st.error(f"Error al calcular CPM: {e}")


def main():
    st.set_page_config(
        page_title="IO SOLVER · V2 — Investigación de Operaciones",
        layout="wide",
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
        st.caption("Operations Research Suite · V2")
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
            <div class="badge-acad">V2 · MODO ACADÉMICO</div>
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
