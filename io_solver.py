from collections import deque
import heapq
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Investigación de Operaciones", page_icon="", layout="wide")

st.markdown("""
<style>
.main-title{background:linear-gradient(90deg,#172554,#1d4ed8);padding:22px;border-radius:14px;color:white;text-align:center}
.main-title h1{color:white;margin:0}.main-title p{color:#dbeafe;margin:6px 0 0}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-title">
<h1>SISTEMA DE INVESTIGACIÓN DE OPERACIONES</h1>
<p>Procedimientos matemáticos paso a paso</p>
</div>
""", unsafe_allow_html=True)

METODOS = {
    "PROGRAMACIÓN LINEAL": [
        "1. Método gráfico",
        "2. Método Simplex",
        "3. Método de la Gran M",
    ],
    "MODELOS DE DISTRIBUCIÓN": [
        "4. Modelo de transporte",
        "5. Modelo de asignación",
    ],
    "MODELOS DE REDES": [
        "6. Flujo máximo",
        "7. Ruta más corta (Dijkstra)",
        "8. Árbol de expansión mínima (Kruskal)",
        "9. Ruta crítica (CPM)",
    ],
    "TEORÍA DE JUEGOS": [
        "10. Estrategias puras y mixtas",
        "11. Árbol de decisiones",
    ],
}
opciones = ["Inicio"] + [m for grupo in METODOS.values() for m in grupo]


# FUNCIÓN AUXILIAR: CALCULAR POSICIONES ESTILO CADENA CPM
def calcular_posiciones_cpm_cadena(nombres, preds, criticas):
    n = len(nombres)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]

    crit_set = set(criticas)
    idx_map = {a: i for i, a in enumerate(nombres)}

    crit_orden = [a for a in nombres if a in crit_set]
    no_crit_orden = [a for a in nombres if a not in crit_set]

    coords = [(0.0, 0.0)] * n

    x_min, x_max = -1.75, 1.75
    num_crit = len(crit_orden)

    if num_crit > 0:
        xs_crit = np.linspace(x_min, x_max, num_crit) if num_crit > 1 else [0.0]
        for pos_i, act in enumerate(crit_orden):
            idx = idx_map[act]
            if num_crit <= 4:
                y_val = -0.18 if (0 < pos_i < num_crit - 1 and pos_i % 2 == 1) else 0.0
            else:
                if pos_i == 0:
                    y_val = 0.0
                elif pos_i == 1:
                    y_val = -0.55
                elif pos_i == 2:
                    y_val = -0.55
                else:
                    y_val = 0.0
            coords[idx] = (float(xs_crit[pos_i]), float(y_val))

    if no_crit_orden:
        num_nc = len(no_crit_orden)
        for k, act in enumerate(no_crit_orden):
            idx = idx_map[act]
            x_base = None
            for p in preds.get(act, []):
                if p in idx_map:
                    px, _ = coords[idx_map[p]]
                    x_base = px + 0.38
                    break
            if x_base is None:
                x_base = -1.1 + (2.2 * k / max(num_nc - 1, 1))
            x_clamped = float(np.clip(x_base + (k - (num_nc - 1) / 2.0) * 0.25, x_min + 0.35, x_max - 0.35))
            y_clamped = float(0.62 if k % 2 == 0 else 0.72)
            coords[idx] = (x_clamped, y_clamped)

    return coords


# FUNCIÓN AUXILIAR: POSICIONES LIMPIAS PARA REDES (KRUSKAL, DIJKSTRA, FLUJO MÁXIMO)
def calcular_posiciones_red_limpias(n, dirigido=True):
    if n <= 0:
        return []
    if n == 1:
        return [(0.0, 0.0)]
    if n == 2:
        return [(-1.4, 0.0), (1.4, 0.0)]

    coords = []
    if n <= 8:
        radio_x = 1.65
        radio_y = 0.92
        inicio = np.pi if dirigido else np.pi / 2
        for i in range(n):
            ang = inicio - (2 * np.pi * i / n)
            x = float(radio_x * np.cos(ang))
            y = float(radio_y * np.sin(ang))
            coords.append((x, y))
    else:
        n_cols = int(np.ceil(np.sqrt(n)))
        for idx in range(n):
            col = idx % n_cols
            pos_en_col = sum(1 for k in range(idx) if (k % n_cols) == col)
            items_en_col = sum(1 for k in range(n) if (k % n_cols) == col)
            x = -1.65 + (3.30 * col / max(n_cols - 1, 1))
            if items_en_col == 1:
                y = 0.0
            else:
                y = 0.90 - (1.80 * pos_en_col / (items_en_col - 1))
            if items_en_col > 1:
                y += 0.12 if col % 2 == 0 else -0.12
            coords.append((float(x), float(y)))
    return coords


# FUNCIÓN AUXILIAR: DIBUJAR GRAFOS DE REDES
def dibujar_grafo_red(
    nodos,
    aristas_info,
    dirigido=True,
    titulo="Red",
    resaltadas=None,
    color_resaltado="#15803d",
    estilo_resaltado="-",
    estilo_normal="--",
    nodos_resaltados=None,
    color_nodo_resaltado="#e74c3c",
    mostrar_etiquetas_aristas=True,
    posiciones_personalizadas=None,
    flechas_en_resaltadas=True,
    flechas_en_normales=True,
):
    resaltadas = resaltadas or set()
    nodos_resaltados = nodos_resaltados or set()
    n = len(nodos)
    if n == 0:
        return

    if posiciones_personalizadas is not None and len(posiciones_personalizadas) == n:
        coords = posiciones_personalizadas
    else:
        coords = calcular_posiciones_red_limpias(n, dirigido=dirigido)

    pos = {i: coords[i] for i in range(n)}
    fig, ax = plt.subplots(figsize=(11.5, 5.8))

    tiene_resaltadas = len(resaltadas) > 0

    ordenadas_dibujo = sorted(
        aristas_info,
        key=lambda item: 1
        if ((item[0], item[1]) in resaltadas or (not dirigido and (item[1], item[0]) in resaltadas))
        else 0,
    )

    for idx_a, (u, v, lbl) in enumerate(ordenadas_dibujo):
        if u not in pos or v not in pos or u == v:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        es_res = (u, v) in resaltadas or (not dirigido and (v, u) in resaltadas)

        if es_res:
            color_a = color_resaltado
            lw_a = 2.8
            estilo_linea = estilo_resaltado
            z_a = 3
            con_flecha = dirigido and flechas_en_resaltadas
        else:
            color_a = "#94a3b8" if tiene_resaltadas else "#64748b"
            lw_a = 1.4
            estilo_linea = estilo_normal if tiene_resaltadas else "-"
            z_a = 2
            con_flecha = dirigido and flechas_en_normales

        if con_flecha:
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color_a,
                    lw=lw_a,
                    linestyle=estilo_linea,
                    shrinkA=24,
                    shrinkB=24,
                    mutation_scale=13,
                ),
                zorder=z_a,
            )
        else:
            ax.plot([x1, x2], [y1, y2], color=color_a, lw=lw_a, linestyle=estilo_linea, zorder=z_a)

        if mostrar_etiquetas_aristas and lbl:
            dx, dy = x2 - x1, y2 - y1
            largo = np.hypot(dx, dy)
            nx_vec, ny_vec = (-dy / largo, dx / largo) if largo > 1e-6 else (0.0, 1.0)
            signo = 1.0 if (idx_a % 2 == 0) else -1.0
            offset = 0.09 * signo
            mx = (x1 + x2) / 2 + nx_vec * offset
            my = (y1 + y2) / 2 + ny_vec * offset

            ax.text(
                mx,
                my,
                str(lbl),
                fontsize=8.5,
                fontweight="bold" if es_res else "normal",
                color=color_a if es_res else "#1e293b",
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    fc="white",
                    ec=color_a if es_res else "#cbd5e1",
                    lw=1.2 if es_res else 0.8,
                    alpha=0.96,
                ),
                zorder=5,
            )

    xs = [pos[i][0] for i in range(n)]
    ys = [pos[i][1] for i in range(n)]
    colores_nodos = [
        color_nodo_resaltado if i in nodos_resaltados else "#1d5fd6"
        for i in range(n)
    ]
    bordes_nodos = [
        "#7f1d1d" if i in nodos_resaltados else "#0f172a"
        for i in range(n)
    ]

    ax.scatter(xs, ys, s=900, color=colores_nodos, edgecolors=bordes_nodos, linewidths=1.8, zorder=4)

    for i, etiqueta in enumerate(nodos):
        ax.text(
            pos[i][0],
            pos[i][1],
            str(etiqueta),
            color="white",
            fontsize=9.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
        )

    ax.set_title(titulo, fontsize=12.5, fontweight="bold", pad=16)
    ax.set_xlim(-2.35, 2.35)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# FUNCIÓN AUXILIAR: OBTENER NOMBRES DE NODOS (LETRAS O NÚMEROS)
def solicitar_nombres_nodos(n_nodos, prefijo_key):
    st.subheader("Nombres de los nodos (letras o números)")
    st.caption("Puedes ingresar letras (A, B, S, T) o números (1, 2, 3, 4). No deben repetirse.")
    cols = st.columns(min(int(n_nodos), 5))
    nombres = []
    for i in range(int(n_nodos)):
        with cols[i % len(cols)]:
            val = st.text_input(
                f"Nodo {i+1}",
                value="",
                placeholder="Ej. A o 1",
                key=f"{prefijo_key}_nom_{i}",
            )
            nombres.append(val.strip())
    return nombres


# FUNCIÓN AUXILIAR: MÉTODO GRÁFICO
def resolver_metodo_grafico(c1, c2, restricciones, objetivo="Maximizar"):
    todas = list(restricciones) + [
        (1.0, 0.0, ">=", 0.0),
        (0.0, 1.0, ">=", 0.0),
    ]

    puntos_candidatos = []
    n = len(todas)
    for i in range(n):
        for j in range(i + 1, n):
            a1, b1, _, r1 = todas[i]
            a2, b2, _, r2 = todas[j]
            A = np.array([[a1, b1], [a2, b2]], dtype=float)
            det = np.linalg.det(A)
            if not np.isclose(det, 0.0):
                sol = np.linalg.solve(A, np.array([r1, r2], dtype=float))
                puntos_candidatos.append((float(sol[0]), float(sol[1])))

    tol = 1e-7
    vertices = []
    for x, y in puntos_candidatos:
        cumple = True
        for a, b, op, rhs in todas:
            val = a * x + b * y
            if op == "<=" and val > rhs + tol:
                cumple = False
                break
            elif op == ">=" and val < rhs - tol:
                cumple = False
                break
            elif op == "=" and abs(val - rhs) > tol:
                cumple = False
                break
        if cumple:
            xr = 0.0 if abs(x) < tol else round(x, 6)
            yr = 0.0 if abs(y) < tol else round(y, 6)
            if not any(np.isclose(xr, vx) and np.isclose(yr, vy) for vx, vy in vertices):
                vertices.append((xr, yr))

    if not vertices:
        return [], None, None

    evaluaciones = []
    for x, y in vertices:
        z = c1 * x + c2 * y
        evaluaciones.append({"x1": x, "x2": y, "Z": z})

    optimo = (
        max(evaluaciones, key=lambda d: d["Z"])
        if objetivo == "Maximizar"
        else min(evaluaciones, key=lambda d: d["Z"])
    )
    return evaluaciones, optimo, vertices


# MENÚ LATERAL
with st.sidebar:
    st.title("📚 Menú principal")
    seleccion = st.radio("Selecciona un método", opciones)
    st.divider()
    st.caption("Ingresa tus propios datos y revisa el desarrollo.")

# INICIO
if seleccion == "Inicio":
    st.subheader("Bienvenido")
    st.write("Este sistema permite resolver problemas de Investigación de Operaciones mostrando el procedimiento paso a paso.")
    for grupo, metodos in METODOS.items():
        with st.expander(grupo, expanded=True):
            for metodo in metodos:
                st.write("• " + metodo)

# 1. METODO GRAFICO
elif seleccion == "1. Método gráfico":
    st.header(" #1 Programación Lineal — Método Gráfico")
    st.caption("Ingresa los datos de tu problema (x₁, x₂ ≥ 0).")

    col_obj1, col_obj2, col_obj3 = st.columns([1.2, 1, 1])
    with col_obj1:
        objetivo = st.selectbox("Objetivo", [None, "Maximizar", "Minimizar"], key="mg_obj")
    with col_obj2:
        c1 = st.number_input("Coeficiente de x₁ (c₁)", value=None, step=1.0, key="mg_c1")
    with col_obj3:
        c2 = st.number_input("Coeficiente de x₂ (c₂)", value=None, step=1.0, key="mg_c2")

    num_res = st.number_input("Número de restricciones", min_value=1, max_value=8, value=None, step=1, key="mg_nres")

    restricciones = []
    if num_res is not None:
        st.subheader("Restricciones")
        for i in range(int(num_res)):
            r1, r2, r3, r4 = st.columns([1, 1, 0.8, 1])
            with r1:
                a = st.number_input(f"a{i+1} (x₁)", value=None, step=1.0, key=f"mg_a_{i}")
            with r2:
                b = st.number_input(f"b{i+1} (x₂)", value=None, step=1.0, key=f"mg_b_{i}")
            with r3:
                op = st.selectbox("Signo", [None, "<=", ">=", "="], key=f"mg_op_{i}")
            with r4:
                rhs = st.number_input(f"RHS {i+1}", value=None, step=1.0, key=f"mg_rhs_{i}")
            if None not in (a, b, op, rhs):
                restricciones.append((float(a), float(b), op, float(rhs)))

    if st.button("Resolver por método gráfico", type="primary"):
        if objetivo is None or c1 is None or c2 is None or num_res is None or len(restricciones) != int(num_res):
            st.warning("Completa todos los campos antes de resolver.")
        else:
            st.session_state["mg_resultado"] = resolver_metodo_grafico(float(c1), float(c2), restricciones, objetivo)
            st.session_state["mg_datos"] = (float(c1), float(c2), restricciones, objetivo)

    if "mg_resultado" in st.session_state:
        evaluaciones, optimo, vertices = st.session_state["mg_resultado"]
        c1_s, c2_s, rest_s, obj_s = st.session_state["mg_datos"]

        st.divider()
        st.subheader("Desarrollo paso a paso")
        st.latex(rf"\text{{{obj_s} }} Z = {c1_s:g}x_1 + {c2_s:g}x_2")
        for i, (a, b, op, rhs) in enumerate(rest_s, start=1):
            simbolo = r"\leq" if op == "<=" else (r"\geq" if op == ">=" else "=")
            st.latex(rf"R_{i}:\; {a:g}x_1 + {b:g}x_2 {simbolo} {rhs:g}")

        if not vertices:
            st.error("No se encontró una región factible.")
        else:
            st.dataframe(
                pd.DataFrame(evaluaciones).sort_values(by="Z", ascending=(obj_s == "Minimizar")).reset_index(drop=True),
                use_container_width=True,
            )
            st.success(f"Óptimo ({obj_s}): **x₁ = {optimo['x1']:g}**, **x₂ = {optimo['x2']:g}**, **Z = {optimo['Z']:g}**")

            max_x = max([v[0] for v in vertices] + [1.0]) * 1.35
            max_y = max([v[1] for v in vertices] + [1.0]) * 1.35
            fig, ax = plt.subplots(figsize=(7, 5))
            x_vals = np.linspace(0, max_x, 400)
            for i, (a, b, op, rhs) in enumerate(rest_s, start=1):
                if not np.isclose(b, 0):
                    ax.plot(x_vals, (rhs - a * x_vals) / b, label=f"R{i}: {a:g}x₁ + {b:g}x₂ {op} {rhs:g}")
                elif not np.isclose(a, 0):
                    ax.axvline(rhs / a, label=f"R{i}: {a:g}x₁ {op} {rhs:g}")
            if len(vertices) >= 3:
                cx, cy = np.mean([v[0] for v in vertices]), np.mean([v[1] for v in vertices])
                verts_ord = sorted(vertices, key=lambda v: np.arctan2(v[1] - cy, v[0] - cx))
                ax.fill([v[0] for v in verts_ord], [v[1] for v in verts_ord], color="#93c5fd", alpha=0.45, label="Región factible")
            ax.scatter([v[0] for v in vertices], [v[1] for v in vertices], color="#1e3a8a", zorder=5)
            ax.scatter([optimo["x1"]], [optimo["x2"]], color="#dc2626", s=110, zorder=6, label="Óptimo")
            ax.set_xlim(0, max_x)
            ax.set_ylim(0, max_y)
            ax.set_xlabel("x₁")
            ax.set_ylabel("x₂")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="best", fontsize=8)
            st.pyplot(fig)
            plt.close(fig)

# 2. METODO SIMPLEX
elif seleccion == "2. Método Simplex":
    st.header(" #2 Programación Lineal — Método Simplex")
    st.caption("Maximización con restricciones ≤ y variables ≥ 0. Ingresa tus datos.")

    n_vars = st.number_input("Número de variables", min_value=1, max_value=6, value=None, step=1, key="sp_nvars")
    n_cons = st.number_input("Número de restricciones (≤)", min_value=1, max_value=6, value=None, step=1, key="sp_ncons")

    c_obj, A_mat, b_vec = [], [], []
    if n_vars is not None and n_cons is not None:
        nv, nc = int(n_vars), int(n_cons)
        st.subheader("Función objetivo: Maximizar Z")
        cols_z = st.columns(nv)
        for j in range(nv):
            c_obj.append(cols_z[j].number_input(f"c{j+1} (x{j+1})", value=None, step=1.0, key=f"sp_c_{j}"))

        st.subheader("Restricciones (≤)")
        for i in range(nc):
            cols_r = st.columns(nv + 1)
            fila = [cols_r[j].number_input(f"a{i+1},{j+1}", value=None, step=1.0, key=f"sp_a_{i}_{j}") for j in range(nv)]
            b_val = cols_r[-1].number_input(f"b{i+1}", value=None, step=1.0, key=f"sp_b_{i}")
            A_mat.append(fila)
            b_vec.append(b_val)

    if st.button("Resolver con Simplex", type="primary", key="sp_btn"):
        if n_vars is None or n_cons is None or any(x is None for x in c_obj) or any(x is None for x in b_vec) or any(v is None for fila in A_mat for v in fila):
            st.warning("Completa todos los coeficientes y límites antes de resolver.")
        else:
            m, n = int(n_cons), int(n_vars)
            A = np.array(A_mat, dtype=float)
            b = np.array(b_vec, dtype=float)
            c = np.array(c_obj, dtype=float)
            if np.any(b < 0):
                st.warning("Esta versión requiere lados derechos b ≥ 0.")
            else:
                tabla = np.zeros((m + 1, n + m + 1), dtype=float)
                tabla[:m, :n] = A
                tabla[:m, n:n + m] = np.eye(m)
                tabla[:m, -1] = b
                tabla[-1, :n] = -c
                var_names = [f"x{j+1}" for j in range(n)] + [f"s{i+1}" for i in range(m)]
                basicas = [f"s{i+1}" for i in range(m)]

                for it in range(25):
                    st.subheader(f"Iteración {it}")
                    df_t = pd.DataFrame(tabla, columns=var_names + ["LD"])
                    df_t.insert(0, "Base", basicas + ["Z"])
                    st.dataframe(df_t.round(3), use_container_width=True)

                    fila_z = tabla[-1, :-1]
                    if np.min(fila_z) >= -1e-7:
                        st.success("Solución óptima alcanzada.")
                        break
                    col_piv = int(np.argmin(fila_z))
                    razones = [tabla[i, -1] / tabla[i, col_piv] if tabla[i, col_piv] > 1e-7 else np.inf for i in range(m)]
                    if all(np.isinf(r) for r in razones):
                        st.error("Problema no acotado.")
                        break
                    fila_piv = int(np.argmin(razones))
                    pivote = tabla[fila_piv, col_piv]
                    st.write(f"Entra **{var_names[col_piv]}**, sale **{basicas[fila_piv]}**, pivote = **{pivote:.3f}**.")
                    tabla[fila_piv, :] /= pivote
                    for i in range(m + 1):
                        if i != fila_piv:
                            tabla[i, :] -= tabla[i, col_piv] * tabla[fila_piv, :]
                    basicas[fila_piv] = var_names[col_piv]

                sol = {v: 0.0 for v in var_names}
                for i, vb in enumerate(basicas):
                    sol[vb] = round(float(tabla[i, -1]), 4)
                res_txt = ", ".join(f"{k} = {sol[k]:g}" for k in [f"x{j+1}" for j in range(n)])
                st.info(f"**Resultado:** {res_txt}  |  **Z = {round(float(tabla[-1, -1]), 4):g}**")

# 3. METODO DE LA GRAN M
elif seleccion == "3. Método de la Gran M":
    st.header(" #3 Programación Lineal — Método de la Gran M")
    st.caption("Ingresa el objetivo, M, función objetivo y restricciones (x₁, x₂ ≥ 0).")

    objetivo = st.selectbox("Objetivo", [None, "Maximizar", "Minimizar"], key="gm_obj")
    M_val = st.number_input("Valor de M", value=None, step=100.0, key="gm_m")
    c1, c2 = st.columns(2)
    coef_x1 = c1.number_input("Coeficiente de x₁ en Z", value=None, step=1.0, key="gm_c1")
    coef_x2 = c2.number_input("Coeficiente de x₂ en Z", value=None, step=1.0, key="gm_c2")

    n_res = st.number_input("Número de restricciones", min_value=1, max_value=6, value=None, step=1, key="gm_n")
    restricciones_raw = []
    if n_res is not None:
        for i in range(int(n_res)):
            col1, col2, col3, col4 = st.columns([1, 1, 0.8, 1])
            a = col1.number_input(f"x₁ en R{i+1}", value=None, step=1.0, key=f"gm_a_{i}")
            b = col2.number_input(f"x₂ en R{i+1}", value=None, step=1.0, key=f"gm_b_{i}")
            op = col3.selectbox("Signo", [None, "<=", ">=", "="], key=f"gm_op_{i}")
            rhs = col4.number_input(f"RHS R{i+1}", value=None, step=1.0, key=f"gm_rhs_{i}")
            restricciones_raw.append((a, b, op, rhs))

    if st.button("Resolver con Gran M", type="primary", key="gm_btn"):
        if objetivo is None or M_val is None or coef_x1 is None or coef_x2 is None or n_res is None or any(None in r for r in restricciones_raw):
            st.warning("Completa todos los campos antes de resolver.")
        else:
            restricciones = [(float(a), float(b), op, float(rhs)) for a, b, op, rhs in restricciones_raw]
            arts = []
            st.subheader("Paso 1. Variables adicionales")
            for i, (a, b, op, rhs) in enumerate(restricciones, start=1):
                if op == "<=":
                    st.write(f"• R{i}: se suma holgura **+s{i}**.")
                elif op == ">=":
                    st.write(f"• R{i}: se resta superávit **-e{i}** y se suma artificial **+a{i}**.")
                    arts.append(f"a{i}")
                else:
                    st.write(f"• R{i}: se suma artificial **+a{i}**.")
                    arts.append(f"a{i}")

            st.subheader("Paso 2. Función objetivo penalizada")
            if arts:
                signo = "-" if objetivo == "Maximizar" else "+"
                st.code(f"{objetivo} Z = {float(coef_x1):g}x₁ + {float(coef_x2):g}x₂ {signo} {float(M_val):g}({' + '.join(arts)})")
            else:
                st.code(f"{objetivo} Z = {float(coef_x1):g}x₁ + {float(coef_x2):g}x₂")

            rectas = [(a, b, rhs) for a, b, _, rhs in restricciones] + [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
            puntos = []
            for i in range(len(rectas)):
                for j in range(i + 1, len(rectas)):
                    a1, b1, r1 = rectas[i]
                    a2, b2, r2 = rectas[j]
                    det = a1 * b2 - a2 * b1
                    if not np.isclose(det, 0):
                        puntos.append(((r1 * b2 - r2 * b1) / det, (a1 * r2 - a2 * r1) / det))

            tol = 1e-6
            factibles = []
            for x, y in puntos:
                if x >= -tol and y >= -tol:
                    ok = True
                    for a, b, op, rhs in restricciones:
                        val = a * x + b * y
                        if (op == "<=" and val > rhs + tol) or (op == ">=" and val < rhs - tol) or (op == "=" and abs(val - rhs) > tol):
                            ok = False
                    if ok:
                        xr, yr = max(0.0, round(x, 4)), max(0.0, round(y, 4))
                        if not any(np.isclose(xr, fx) and np.isclose(yr, fy) for fx, fy, _ in factibles):
                            factibles.append((xr, yr, float(coef_x1) * xr + float(coef_x2) * yr))

            st.subheader("Paso 3. Evaluación de puntos factibles")
            if not factibles:
                st.warning("No hay puntos factibles.")
            else:
                st.dataframe(pd.DataFrame(factibles, columns=["x₁", "x₂", "Z"]), use_container_width=True)
                mejor = max(factibles, key=lambda t: t[2]) if objetivo == "Maximizar" else min(factibles, key=lambda t: t[2])
                st.success(f"Óptimo ({objetivo}): x₁ = {mejor[0]:g}, x₂ = {mejor[1]:g} → Z = {mejor[2]:g}")

# 4. MODELO DE TRANSPORTE
elif seleccion == "4. Modelo de transporte":
    st.header(" #4 Modelos de Distribución — Modelo de transporte")
    st.caption("Esquina Noroeste. Ingresa orígenes, destinos, costos, oferta y demanda.")

    c1, c2 = st.columns(2)
    n_orig = c1.number_input("Número de orígenes", min_value=1, max_value=6, value=None, step=1, key="tr_norig")
    n_dest = c2.number_input("Número de destinos", min_value=1, max_value=6, value=None, step=1, key="tr_ndest")

    costos, oferta, demanda = [], [], []
    if n_orig is not None and n_dest is not None:
        m_o, n_d = int(n_orig), int(n_dest)
        st.subheader("Costos unitarios")
        for i in range(m_o):
            cols = st.columns(n_d)
            costos.append([cols[j].number_input(f"O{i+1}→D{j+1}", value=None, step=1.0, key=f"tr_c_{i}_{j}") for j in range(n_d)])

        st.subheader("Oferta y demanda")
        cols_o = st.columns(m_o)
        oferta = [cols_o[i].number_input(f"Oferta O{i+1}", value=None, step=1.0, key=f"tr_o_{i}") for i in range(m_o)]
        cols_d = st.columns(n_d)
        demanda = [cols_d[j].number_input(f"Demanda D{j+1}", value=None, step=1.0, key=f"tr_d_{j}") for j in range(n_d)]

    if st.button("Calcular transporte", type="primary", key="tr_btn"):
        if n_orig is None or n_dest is None or any(x is None for x in oferta) or any(x is None for x in demanda) or any(v is None for fila in costos for v in fila):
            st.warning("Completa todos los datos de costos, oferta y demanda.")
        else:
            m_o, n_d = int(n_orig), int(n_dest)
            C = np.array(costos, dtype=float)
            O = np.array(oferta, dtype=float)
            D = np.array(demanda, dtype=float)
            filas_lbl = [f"O{i+1}" for i in range(m_o)]
            cols_lbl = [f"D{j+1}" for j in range(n_d)]

            if not np.isclose(np.sum(O), np.sum(D)):
                if np.sum(O) < np.sum(D):
                    diff = float(np.sum(D) - np.sum(O))
                    O = np.append(O, diff)
                    C = np.vstack([C, np.zeros((1, C.shape[1]))])
                    filas_lbl.append("O_fict")
                else:
                    diff = float(np.sum(O) - np.sum(D))
                    D = np.append(D, diff)
                    C = np.hstack([C, np.zeros((C.shape[0], 1))])
                    cols_lbl.append("D_fict")

            rem_o, rem_d = O.copy(), D.copy()
            asig = np.zeros_like(C)
            pasos_tr = []
            i = j = 0
            while i < len(rem_o) and j < len(rem_d):
                cant = min(rem_o[i], rem_d[j])
                asig[i, j] = cant
                pasos_tr.append(f"({filas_lbl[i]}, {cols_lbl[j]}): {cant:g} × {C[i, j]:g} = {cant * C[i, j]:g}")
                rem_o[i] -= cant
                rem_d[j] -= cant
                if np.isclose(rem_o[i], 0) and np.isclose(rem_d[j], 0):
                    i += 1
                    j += 1
                elif np.isclose(rem_o[i], 0):
                    i += 1
                else:
                    j += 1

            for idx, p in enumerate(pasos_tr, start=1):
                st.write(f"{idx}. {p}")
            st.dataframe(pd.DataFrame(asig, index=filas_lbl, columns=cols_lbl), use_container_width=True)
            st.success(f"Costo total: **{float(np.sum(asig * C)):g}**")

# 5. MODELO DE ASIGNACION
elif seleccion == "5. Modelo de asignación":
    st.header(" #5 Modelos de Distribución — Modelo de asignación")
    st.caption("Ingresa el tamaño y la matriz de costos/tiempos.")

    n_ag = st.number_input("Tamaño (N agentes × N tareas)", min_value=1, max_value=6, value=None, step=1, key="as_n")
    matriz_as = []
    if n_ag is not None:
        n = int(n_ag)
        st.subheader("Matriz de costos / tiempos")
        for i in range(n):
            cols = st.columns(n)
            matriz_as.append([cols[j].number_input(f"A{i+1}→T{j+1}", value=None, step=1.0, key=f"as_c_{i}_{j}") for j in range(n)])

    if st.button("Calcular asignación", type="primary", key="as_btn"):
        if n_ag is None or any(v is None for fila in matriz_as for v in fila):
            st.warning("Completa todos los valores de la matriz.")
        else:
            n = int(n_ag)
            M = np.array(matriz_as, dtype=float)
            mejor_perm = min(permutations(range(n)), key=lambda p: sum(M[i, p[i]] for i in range(n)))
            costo_min = sum(M[i, mejor_perm[i]] for i in range(n))
            st.dataframe(
                pd.DataFrame([{"Agente": f"A{i+1}", "Tarea": f"T{j+1}", "Costo": M[i, j]} for i, j in enumerate(mejor_perm)]),
                use_container_width=True,
            )
            st.success(f"Costo total mínimo: **{costo_min:g}**")

# 6. FLUJO MAXIMO
elif seleccion == "6. Flujo máximo":
    st.header(" #6 Modelos de Redes — Flujo máximo (Ford-Fulkerson)")
    st.caption("Ingresa nodos (letras o números, ej. S, A, B, T o 1, 2, 3), fuente, sumidero y aristas con capacidades.")

    c1, c2, c3 = st.columns(3)
    n_nodos = c1.number_input("Número de nodos", min_value=2, max_value=15, value=None, step=1, key="fm_n")

    nombres_nodos = []
    if n_nodos is not None:
        nombres_nodos = solicitar_nombres_nodos(int(n_nodos), "fm")

    nodos_listos = bool(n_nodos is not None and all(nombres_nodos) and len(set(nombres_nodos)) == len(nombres_nodos))
    nodos_opts = nombres_nodos if nodos_listos else []

    fuente_nom = c2.selectbox("Nodo fuente (origen)", [None] + nodos_opts, key="fm_s")
    sumidero_nom = c3.selectbox("Nodo sumidero (destino)", [None] + nodos_opts, key="fm_t")

    n_aristas = st.number_input("Número de aristas dirigidas", min_value=1, max_value=35, value=None, step=1, key="fm_m")
    aristas_raw = []
    if n_aristas is not None and nodos_listos:
        st.subheader("Aristas y capacidades")
        for i in range(int(n_aristas)):
            col1, col2, col3 = st.columns(3)
            u = col1.selectbox(f"Desde #{i+1}", [None] + nodos_opts, key=f"fm_u_{i}")
            v = col2.selectbox(f"Hacia #{i+1}", [None] + nodos_opts, key=f"fm_v_{i}")
            cap = col3.number_input(f"Capacidad #{i+1}", min_value=0.0, value=None, step=1.0, key=f"fm_cap_{i}")
            aristas_raw.append((u, v, cap))

    if st.button("Calcular flujo máximo", type="primary", key="fm_btn"):
        if n_nodos is None or not all(nombres_nodos):
            st.warning("Completa el nombre o letra/número de todos los nodos.")
        elif len(set(nombres_nodos)) != len(nombres_nodos):
            st.warning("Los nombres de los nodos no deben repetirse.")
        elif fuente_nom is None or sumidero_nom is None or n_aristas is None or any(None in a for a in aristas_raw):
            st.warning("Completa fuente, sumidero y todas las aristas.")
        elif fuente_nom == sumidero_nom:
            st.warning("El nodo fuente y el nodo sumidero deben ser distintos.")
        else:
            N = int(n_nodos)
            idx_map = {nom: i for i, nom in enumerate(nombres_nodos)}
            s_idx = idx_map[fuente_nom]
            t_idx = idx_map[sumidero_nom]

            aristas = [(idx_map[u], idx_map[v], float(cap)) for u, v, cap in aristas_raw]
            cap_orig = np.zeros((N, N), dtype=float)
            for u, v, cap in aristas:
                if u != v and cap > 0:
                    cap_orig[u, v] += cap

            st.divider()
            st.subheader("1. Grafo inicial de la red")
            dibujar_grafo_red(
                nombres_nodos,
                [(u, v, f"cap={cap:g}") for u, v, cap in aristas if u != v],
                dirigido=True,
                titulo=f"Red de flujo (Fuente: {fuente_nom} → Sumidero: {sumidero_nom})",
                estilo_normal="-",
            )

            cap_res = cap_orig.copy()
            flujo_total = 0.0
            iteraciones = []

            def bfs():
                padre = [-1] * N
                padre[s_idx] = -2
                q = deque([s_idx])
                while q:
                    cur = q.popleft()
                    for nxt in range(N):
                        if padre[nxt] == -1 and cap_res[cur, nxt] > 1e-9:
                            padre[nxt] = cur
                            if nxt == t_idx:
                                camino, cuello = [], np.inf
                                x = t_idx
                                while x != s_idx:
                                    p = padre[x]
                                    cuello = min(cuello, cap_res[p, x])
                                    camino.append((p, x))
                                    x = p
                                camino.reverse()
                                return camino, cuello
                            q.append(nxt)
                return None, 0.0

            num_it = 1
            while True:
                camino, cuello = bfs()
                if camino is None:
                    break
                for u, v in camino:
                    cap_res[u, v] -= cuello
                    cap_res[v, u] += cuello
                flujo_total += cuello

                flujo_aristas = []
                for u_o, v_o in np.argwhere(cap_orig > 0):
                    enviado = max(0.0, cap_orig[u_o, v_o] - cap_res[u_o, v_o])
                    flujo_aristas.append(f"{nombres_nodos[u_o]}→{nombres_nodos[v_o]}: {enviado:g}/{cap_orig[u_o, v_o]:g}")

                camino_str = " → ".join([nombres_nodos[camino[0][0]]] + [nombres_nodos[v] for _, v in camino])
                iteraciones.append({
                    "Iteración": num_it,
                    "Camino aumentante": camino_str,
                    "Cuello de botella (flujo)": round(float(cuello), 4),
                    "Flujo acumulado": round(float(flujo_total), 4),
                    "Estado aristas (flujo/cap)": " | ".join(flujo_aristas),
                })
                num_it += 1

            st.subheader("2. Todas las iteraciones")
            if iteraciones:
                for it in iteraciones:
                    st.markdown(
                        f"**Iteración {it['Iteración']}:** Camino `{it['Camino aumentante']}` | "
                        f"Incremento: **{it['Cuello de botella (flujo)']:g}** | "
                        f"Flujo acumulado: **{it['Flujo acumulado']:g}**"
                    )
                    st.caption(f"Aristas: {it['Estado aristas (flujo/cap)']}")
                st.dataframe(pd.DataFrame(iteraciones), use_container_width=True)
            else:
                st.info(f"No existe ningún camino aumentante desde {fuente_nom} hasta {sumidero_nom}.")

            st.subheader("3. Grafo final con flujo enviado")
            aristas_finales = []
            aristas_activas = set()
            for u_o, v_o in np.argwhere(cap_orig > 0):
                enviado = max(0.0, cap_orig[u_o, v_o] - cap_res[u_o, v_o])
                aristas_finales.append((int(u_o), int(v_o), f"{enviado:g}/{cap_orig[u_o, v_o]:g}"))
                if enviado > 1e-9:
                    aristas_activas.add((int(u_o), int(v_o)))

            dibujar_grafo_red(
                nombres_nodos,
                aristas_finales,
                dirigido=True,
                titulo=f"Flujo final / Capacidad ({fuente_nom} → {sumidero_nom})",
                resaltadas=aristas_activas,
                color_resaltado="#15803d",
                estilo_resaltado="-",
                estilo_normal="--",
            )

            st.success(f"Flujo máximo total de {fuente_nom} a {sumidero_nom}: **{flujo_total:g}**")

# 7. RUTA MAS CORTA (DIJKSTRA)
elif seleccion == "7. Ruta más corta (Dijkstra)":
    st.header(" #7 Modelos de Redes — Ruta más corta (Dijkstra)")
    st.caption("Puedes usar letras o números en los nodos (ej. A, B, C, D o 1, 2, 3, 4).")

    c1, c2, c3 = st.columns(3)
    n_nodos = c1.number_input("Número de nodos", min_value=2, max_value=12, value=None, step=1, key="dj_n")

    nombres_nodos = []
    if n_nodos is not None:
        nombres_nodos = solicitar_nombres_nodos(int(n_nodos), "dj")

    nodos_listos = bool(n_nodos is not None and all(nombres_nodos) and len(set(nombres_nodos)) == len(nombres_nodos))
    nodos_opts = nombres_nodos if nodos_listos else []

    inicio_nom = c2.selectbox("Nodo inicio", [None] + nodos_opts, key="dj_s")
    fin_nom = c3.selectbox("Nodo destino", [None] + nodos_opts, key="dj_t")

    dirigido = st.checkbox("Grafo dirigido", value=False, key="dj_dir")
    n_aristas = st.number_input("Número de conexiones", min_value=1, max_value=35, value=None, step=1, key="dj_m")

    aristas_raw = []
    if n_aristas is not None and nodos_listos:
        st.subheader("Conexiones y pesos/distancias (≥ 0)")
        for i in range(int(n_aristas)):
            col1, col2, col3 = st.columns(3)
            u = col1.selectbox(f"Desde #{i+1}", [None] + nodos_opts, key=f"dj_u_{i}")
            v = col2.selectbox(f"Hacia #{i+1}", [None] + nodos_opts, key=f"dj_v_{i}")
            peso = col3.number_input(f"Peso #{i+1}", min_value=0.0, value=None, step=1.0, key=f"dj_w_{i}")
            aristas_raw.append((u, v, peso))

    if st.button("Calcular ruta más corta", type="primary", key="dj_btn"):
        if n_nodos is None or not all(nombres_nodos):
            st.warning("Completa los nombres de todos los nodos.")
        elif len(set(nombres_nodos)) != len(nombres_nodos):
            st.warning("Los nombres de los nodos no deben repetirse.")
        elif inicio_nom is None or fin_nom is None or n_aristas is None or any(None in a for a in aristas_raw):
            st.warning("Completa inicio, destino y todas las conexiones.")
        else:
            N = int(n_nodos)
            idx_map = {nom: i for i, nom in enumerate(nombres_nodos)}
            s_idx = idx_map[inicio_nom]
            t_idx = idx_map[fin_nom]

            ady = [[] for _ in range(N)]
            aristas_plot = []
            for u, v, w in aristas_raw:
                ui, vi, wf = idx_map[u], idx_map[v], float(w)
                ady[ui].append((vi, wf))
                if not dirigido:
                    ady[vi].append((ui, wf))
                aristas_plot.append((ui, vi, f"{wf:g}"))

            dist = [np.inf] * N
            prev = [-1] * N
            dist[s_idx] = 0.0
            pq = [(0.0, s_idx)]
            visitados = set()
            pasos_dj = []

            while pq:
                d_cur, u_cur = heapq.heappop(pq)
                if u_cur in visitados:
                    continue
                visitados.add(u_cur)
                actualizaciones = []
                for v_nxt, w_edge in ady[u_cur]:
                    if v_nxt not in visitados and d_cur + w_edge < dist[v_nxt]:
                        dist[v_nxt] = d_cur + w_edge
                        prev[v_nxt] = u_cur
                        heapq.heappush(pq, (dist[v_nxt], v_nxt))
                        actualizaciones.append(f"{nombres_nodos[v_nxt]}={dist[v_nxt]:g}")
                pasos_dj.append({
                    "Paso": len(pasos_dj) + 1,
                    "Nodo visitado": nombres_nodos[u_cur],
                    "Distancia actual": f"{d_cur:g}" if not np.isinf(d_cur) else "∞",
                    "Mejoras": ", ".join(actualizaciones) if actualizaciones else "Ninguna",
                })

            camino_nodos = []
            aristas_res = set()
            if not np.isinf(dist[t_idx]):
                cur = t_idx
                while cur != -1:
                    camino_nodos.append(cur)
                    cur = prev[cur]
                camino_nodos.reverse()
                for k in range(len(camino_nodos) - 1):
                    aristas_res.add((camino_nodos[k], camino_nodos[k + 1]))

            st.divider()
            st.subheader("1. Grafo con ruta óptima resaltada")
            dibujar_grafo_red(
                nombres_nodos,
                aristas_plot,
                dirigido=dirigido,
                titulo=f"Ruta más corta ({inicio_nom} → {fin_nom})",
                resaltadas=aristas_res,
                color_resaltado="#1d4ed8",
                estilo_resaltado="-",
                estilo_normal="--",
                nodos_resaltados=set(camino_nodos),
                color_nodo_resaltado="#1d4ed8",
            )

            st.subheader("2. Procedimiento paso a paso")
            st.dataframe(pd.DataFrame(pasos_dj), use_container_width=True)

            if np.isinf(dist[t_idx]):
                st.error(f"No existe ruta desde {inicio_nom} hasta {fin_nom}.")
            else:
                ruta_str = " → ".join(nombres_nodos[i] for i in camino_nodos)
                st.success(f"Ruta más corta: **{ruta_str}** | Distancia total: **{dist[t_idx]:g}**")

# 8. ARBOL DE EXPANSION MINIMA (KRUSKAL)
elif seleccion == "8. Árbol de expansión mínima (Kruskal)":
    st.header(" #8 Modelos de Redes — Árbol de expansión mínima (Kruskal)")
    st.caption("Grafo no dirigido. Puedes usar letras o números en los nodos.")

    n_nodos = st.number_input("Número de nodos", min_value=2, max_value=12, value=None, step=1, key="kr_n")
    nombres_nodos = []
    if n_nodos is not None:
        nombres_nodos = solicitar_nombres_nodos(int(n_nodos), "kr")

    nodos_listos = bool(n_nodos is not None and all(nombres_nodos) and len(set(nombres_nodos)) == len(nombres_nodos))
    nodos_opts = nombres_nodos if nodos_listos else []

    n_aristas = st.number_input("Número de aristas", min_value=1, max_value=35, value=None, step=1, key="kr_m")
    aristas_raw = []
    if n_aristas is not None and nodos_listos:
        st.subheader("Aristas y costos/pesos")
        for i in range(int(n_aristas)):
            col1, col2, col3 = st.columns(3)
            u = col1.selectbox(f"Nodo 1 #{i+1}", [None] + nodos_opts, key=f"kr_u_{i}")
            v = col2.selectbox(f"Nodo 2 #{i+1}", [None] + nodos_opts, key=f"kr_v_{i}")
            peso = col3.number_input(f"Costo #{i+1}", value=None, step=1.0, key=f"kr_w_{i}")
            aristas_raw.append((u, v, peso))

    if st.button("Calcular Kruskal", type="primary", key="kr_btn"):
        if n_nodos is None or not all(nombres_nodos):
            st.warning("Completa los nombres de todos los nodos.")
        elif len(set(nombres_nodos)) != len(nombres_nodos):
            st.warning("Los nombres de los nodos no deben repetirse.")
        elif n_aristas is None or any(None in a for a in aristas_raw):
            st.warning("Completa todas las aristas.")
        else:
            N = int(n_nodos)
            idx_map = {nom: i for i, nom in enumerate(nombres_nodos)}
            aristas_ord = sorted(
                [(float(w), idx_map[u], idx_map[v]) for u, v, w in aristas_raw],
                key=lambda x: x[0],
            )
            padre = list(range(N))

            def find(x):
                while padre[x] != x:
                    padre[x] = padre[padre[x]]
                    x = padre[x]
                return x

            mst_edges = []
            res_set = set()
            costo_mst = 0.0
            pasos_kr = []

            for w, u, v in aristas_ord:
                ru, rv = find(u), find(v)
                if ru != rv:
                    padre[ru] = rv
                    mst_edges.append((u, v, w))
                    res_set.add((u, v))
                    costo_mst += w
                    estado = "Aceptada (une componentes)"
                else:
                    estado = "Rechazada (forma ciclo)"
                pasos_kr.append({
                    "Arista": f"{nombres_nodos[u]} — {nombres_nodos[v]}",
                    "Costo": f"{w:g}",
                    "Decisión": estado,
                })

            st.divider()
            st.subheader("1. Árbol de expansión mínima")
            dibujar_grafo_red(
                nombres_nodos,
                [(u, v, f"{w:g}") for w, u, v in aristas_ord],
                dirigido=False,
                titulo="Kruskal — Aristas seleccionadas en verde",
                resaltadas=res_set,
                color_resaltado="#15803d",
                estilo_resaltado="-",
                estilo_normal="--",
            )

            st.subheader("2. Evaluación ordenada de aristas")
            st.dataframe(pd.DataFrame(pasos_kr), use_container_width=True)
            st.success(f"Costo total del MST: **{costo_mst:g}**")

# 9. RUTA CRITICA (CPM)
elif seleccion == "9. Ruta crítica (CPM)":
    st.header(" #9 Modelos de Redes — Ruta crítica (CPM)")
    st.caption("Ingresa actividades, duración y predecesoras (puedes usar letras o números).")

    n_act = st.number_input("Número de actividades", min_value=1, max_value=15, value=None, step=1, key="cpm_n")
    acts_data = []
    if n_act is not None:
        for i in range(int(n_act)):
            c1, c2, c3 = st.columns([1.2, 1, 1.8])
            nom_a = c1.text_input(f"Actividad #{i+1}", value="", placeholder="Ej. A o 1", key=f"cpm_a_{i}").strip()
            dur_a = c2.number_input(f"Duración #{i+1}", min_value=0.0, value=None, step=1.0, key=f"cpm_d_{i}")
            pred_a = c3.text_input(
                f"Predecesoras #{i+1} (separadas por coma)",
                value="",
                placeholder="Ej. A, B o vacío si inicia",
                key=f"cpm_p_{i}",
            ).strip()
            acts_data.append((nom_a or f"Act_{i+1}", dur_a, pred_a))

    if st.button("Calcular ruta crítica", type="primary", key="cpm_btn"):
        if n_act is None or any(d is None for _, d, _ in acts_data):
            st.warning("Completa la duración de todas las actividades.")
        else:
            nombres = [a for a, _, _ in acts_data]
            if len(set(nombres)) != len(nombres):
                st.warning("Los nombres de las actividades no deben repetirse.")
            else:
                dur = {a: float(d) for a, d, _ in acts_data}
                preds = {}
                for a, _, p_str in acts_data:
                    lista_p = [x.strip() for x in p_str.split(",") if x.strip()]
                    preds[a] = lista_p

                if any(p not in dur for lista in preds.values() for p in lista):
                    st.warning("Revisa que todas las predecesoras existan en la lista de actividades.")
                else:
                    es, ef = {}, {}
                    for a in nombres:
                        es[a] = max([ef[p] for p in preds[a]], default=0.0)
                        ef[a] = es[a] + dur[a]

                    proyecto_fin = max(ef.values(), default=0.0)
                    sucesores = {a: [] for a in nombres}
                    for a in nombres:
                        for p in preds[a]:
                            sucesores[p].append(a)

                    lf, ls = {}, {}
                    for a in reversed(nombres):
                        lf[a] = min([ls[s] for s in sucesores[a]], default=proyecto_fin)
                        ls[a] = lf[a] - dur[a]

                    tabla_cpm = []
                    criticas = []
                    for a in nombres:
                        holgura = ls[a] - es[a]
                        if abs(holgura) < 1e-7:
                            holgura = 0.0
                        es_crit = np.isclose(holgura, 0.0)
                        if es_crit:
                            criticas.append(a)
                        tabla_cpm.append({
                            "Actividad": a,
                            "Duración": dur[a],
                            "ES": es[a],
                            "EF": ef[a],
                            "LS": ls[a],
                            "LF": lf[a],
                            "Holgura": holgura,
                            "Crítica": "Sí" if es_crit else "No",
                        })

                    st.subheader("1. Tabla de tiempos y holguras (CPM)")
                    st.dataframe(pd.DataFrame(tabla_cpm), use_container_width=True)

                    st.subheader("2. Diagrama de Red CPM (Rojo = Ruta crítica)")
                    nodos_cpm_lbl = [f"{a}\n({dur[a]:g})" for a in nombres]
                    idx_map = {a: i for i, a in enumerate(nombres)}
                    aristas_cpm = []
                    resaltadas_cpm = set()
                    criticas_set = set(criticas)
                    nodos_crit_idx = {idx_map[a] for a in criticas}

                    for a in nombres:
                        for p in preds[a]:
                            ui, vi = idx_map[p], idx_map[a]
                            aristas_cpm.append((ui, vi, ""))
                            if p in criticas_set and a in criticas_set and np.isclose(ef[p], es[a]):
                                resaltadas_cpm.add((ui, vi))

                    if aristas_cpm:
                        coords_cpm = calcular_posiciones_cpm_cadena(nombres, preds, criticas)
                        dibujar_grafo_red(
                            nodos_cpm_lbl,
                            aristas_cpm,
                            dirigido=True,
                            titulo=f"Diagrama de Red CPM (Rojo = Ruta Crítica) — Duración total: {proyecto_fin:g}",
                            resaltadas=resaltadas_cpm,
                            color_resaltado="#e74c3c",
                            nodos_resaltados=nodos_crit_idx,
                            color_nodo_resaltado="#e74c3c",
                            mostrar_etiquetas_aristas=False,
                            posiciones_personalizadas=coords_cpm,
                            flechas_en_resaltadas=True,
                            flechas_en_normales=False,
                        )
                    else:
                        st.info("Agrega predecesoras en las actividades para mostrar las conexiones de precedencia en el grafo CPM.")

                    st.info(f"Duración total del proyecto: **{proyecto_fin:g}**")
                    if criticas:
                        st.success(f"Actividades críticas (holgura = 0): **{', '.join(criticas)}** ({' → '.join(criticas)})")

# 10. ESTRATEGIAS PURAS Y MIXTAS
elif seleccion == "10. Estrategias puras y mixtas":
    st.header(" #10 Teoría de Juegos — Estrategias puras y mixtas")
    st.caption("Matriz de pagos para el Jugador 1 (filas) frente al Jugador 2 (columnas).")

    c1, c2 = st.columns(2)
    n_f = c1.number_input("Estrategias Jugador 1 (filas)", min_value=2, max_value=5, value=None, step=1, key="tj_f")
    n_c = c2.number_input("Estrategias Jugador 2 (columnas)", min_value=2, max_value=5, value=None, step=1, key="tj_c")

    mat_tj = []
    if n_f is not None and n_c is not None:
        nf, nc = int(n_f), int(n_c)
        st.subheader("Matriz de pagos (Jugador 1)")
        for i in range(nf):
            cols = st.columns(nc)
            mat_tj.append([cols[j].number_input(f"F{i+1},C{j+1}", value=None, step=1.0, key=f"tj_v_{i}_{j}") for j in range(nc)])

    if st.button("Analizar juego", type="primary", key="tj_btn"):
        if n_f is None or n_c is None or any(v is None for fila in mat_tj for v in fila):
            st.warning("Completa todos los valores de la matriz de pagos.")
        else:
            M = np.array(mat_tj, dtype=float)
            min_filas = np.min(M, axis=1)
            max_cols = np.max(M, axis=0)
            maximin = float(np.max(min_filas))
            minimax = float(np.min(max_cols))

            st.write(f"• Máximo de mínimos por fila (Maximin): **{maximin:g}**")
            st.write(f"• Mínimo de máximos por columna (Minimax): **{minimax:g}**")

            if np.isclose(maximin, minimax):
                sillas = [(int(i), int(j)) for i in range(M.shape[0]) for j in range(M.shape[1]) if np.isclose(M[i, j], maximin)]
                sillas_txt = ", ".join(f"(F{i+1}, C{j+1})" for i, j in sillas)
                st.success(f"Existe **punto de silla (estrategia pura)** en {sillas_txt} con valor **{maximin:g}**.")
            else:
                st.info("No hay punto de silla en estrategias puras; corresponde analizar **estrategias mixtas**.")
                if M.shape == (2, 2):
                    a, b = M[0, 0], M[0, 1]
                    c_v, d = M[1, 0], M[1, 1]
                    denom_p = (a - b - c_v + d)
                    if not np.isclose(denom_p, 0.0):
                        p = (d - b) / denom_p
                        if 0.0 <= p <= 1.0:
                            ve1 = p * a + (1 - p) * c_v
                            st.write(f"• Estrategia mixta Jugador 1: **p = {p:.3f}** en Fila 1, **1 - p = {1 - p:.3f}** en Fila 2 → VE = **{ve1:.3f}**")
                    denom_q = (a - b - c_v + d)
                    if not np.isclose(denom_q, 0.0):
                        q = (d - c_v) / denom_q
                        if 0.0 <= q <= 1.0:
                            st.write(f"• Estrategia mixta Jugador 2: **q = {q:.3f}** en Col 1, **1 - q = {1 - q:.3f}** en Col 2")

# 11. ARBOL DE DECISIONES
elif seleccion == "11. Árbol de decisiones":
    st.header(" #11 Teoría de Juegos — Árbol de decisiones")
    st.caption("Evalúa alternativas de decisión, escenarios con probabilidad y pagos/utilidades mediante Valor Esperado (VE).")

    col_d1, col_d2 = st.columns(2)
    objetivo_ad = col_d1.selectbox("Criterio de decisión", [None, "Maximizar", "Minimizar"], key="ad_obj")
    n_alt = col_d2.number_input("Número de alternativas (ramas de decisión)", min_value=1, max_value=6, value=None, step=1, key="ad_nalt")

    alternativas_data = []
    if n_alt is not None:
        for i in range(int(n_alt)):
            st.divider()
            st.subheader(f"Alternativa {i+1}")
            c_nom, c_tipo, c_esc = st.columns([1.4, 1.2, 1.2])
            nombre_alt = c_nom.text_input(
                f"Nombre de la alternativa {i+1}",
                value="",
                placeholder=f"Ej. Opción {i+1} o A",
                key=f"ad_nom_{i}",
            ).strip()
            tipo_rama = c_tipo.selectbox(
                f"Tipo de rama #{i+1}",
                ["Con incertidumbre (probabilidades)", "Pago directo (sin azar)"],
                key=f"ad_tipo_{i}",
            )

            if tipo_rama == "Pago directo (sin azar)":
                pago_dir = st.number_input(f"Pago / resultado directo #{i+1}", value=None, step=1.0, key=f"ad_pago_dir_{i}")
                alternativas_data.append({
                    "nombre": nombre_alt or f"Alternativa {i+1}",
                    "tipo": "directo",
                    "pago": pago_dir,
                    "escenarios": [],
                })
            else:
                n_esc = c_esc.number_input(
                    f"N.º de escenarios #{i+1}",
                    min_value=1,
                    max_value=6,
                    value=None,
                    step=1,
                    key=f"ad_nesc_{i}",
                )
                escenarios = []
                if n_esc is not None:
                    for j in range(int(n_esc)):
                        e1, e2, e3 = st.columns([1.2, 1, 1])
                        nom_e = e1.text_input(
                            f"Escenario {j+1} (Alt {i+1})",
                            value="",
                            placeholder=f"E{j+1}",
                            key=f"ad_enom_{i}_{j}",
                        ).strip()
                        prob_e = e2.number_input(
                            f"Probabilidad p_{j+1} (0 a 1)",
                            min_value=0.0,
                            max_value=1.0,
                            value=None,
                            step=0.05,
                            key=f"ad_prob_{i}_{j}",
                        )
                        pago_e = e3.number_input(
                            f"Pago / utilidad #{j+1}",
                            value=None,
                            step=1.0,
                            key=f"ad_pago_{i}_{j}",
                        )
                        escenarios.append({
                            "nombre": nom_e or f"Esc {j+1}",
                            "prob": prob_e,
                            "pago": pago_e,
                        })
                alternativas_data.append({
                    "nombre": nombre_alt or f"Alternativa {i+1}",
                    "tipo": "azar",
                    "n_esc": n_esc,
                    "escenarios": escenarios,
                })

    if st.button("Evaluar árbol de decisiones", type="primary", key="ad_btn"):
        if objetivo_ad is None or n_alt is None:
            st.warning("Selecciona el criterio y el número de alternativas.")
        else:
            error_validacion = False
            for alt in alternativas_data:
                if alt["tipo"] == "directo":
                    if alt["pago"] is None:
                        st.warning(f"Completa el pago directo de '{alt['nombre']}'.")
                        error_validacion = True
                        break
                else:
                    if alt["n_esc"] is None or any(e["prob"] is None or e["pago"] is None for e in alt["escenarios"]):
                        st.warning(f"Completa todas las probabilidades y pagos de '{alt['nombre']}'.")
                        error_validacion = True
                        break
                    suma_p = sum(float(e["prob"]) for e in alt["escenarios"])
                    if not np.isclose(suma_p, 1.0, atol=1e-3):
                        st.warning(f"En '{alt['nombre']}', las probabilidades suman {suma_p:g}; deben sumar 1.0.")
                        error_validacion = True
                        break

            if not error_validacion:
                resumen = []
                for idx_a, alt in enumerate(alternativas_data):
                    if alt["tipo"] == "directo":
                        ve = float(alt["pago"])
                        detalle = f"Pago directo = {ve:g}"
                    else:
                        ve = sum(float(e["prob"]) * float(e["pago"]) for e in alt["escenarios"])
                        detalle = " + ".join(f"({float(e['prob']):g}×{float(e['pago']):g})" for e in alt["escenarios"])
                    resumen.append({
                        "idx": idx_a,
                        "Alternativa": alt["nombre"],
                        "Cálculo": detalle,
                        "Valor Esperado (VE)": round(ve, 4),
                    })

                mejor_alt = (
                    max(resumen, key=lambda r: r["Valor Esperado (VE)"])
                    if objetivo_ad == "Maximizar"
                    else min(resumen, key=lambda r: r["Valor Esperado (VE)"])
                )

                st.divider()
                st.subheader("1. Evaluación paso a paso (valor esperado)")
                for r in resumen:
                    marca = " ⭐ **(ÓPTIMA)**" if r["idx"] == mejor_alt["idx"] else ""
                    st.write(f"• **{r['Alternativa']}**: {r['Cálculo']} = **{r['Valor Esperado (VE)']:g}**{marca}")

                st.dataframe(
                    pd.DataFrame([{k: v for k, v in r.items() if k != "idx"} for r in resumen]),
                    use_container_width=True,
                )

                st.subheader("2. Diagrama del árbol de decisiones")
                fig, ax = plt.subplots(figsize=(9.5, max(4.8, 1.35 * len(alternativas_data))))
                x_raiz = 0.05
                x_alt = 0.42
                x_fin = 0.82
                y_raiz = 0.5

                n_a = len(alternativas_data)
                ys_alt = np.linspace(0.85, 0.15, n_a) if n_a > 1 else [0.5]

                ax.scatter([x_raiz], [y_raiz], s=550, marker="s", color="#1d4ed8", edgecolors="#172554", lw=2, zorder=5)
                ax.text(x_raiz, y_raiz, "D", color="white", fontweight="bold", ha="center", va="center", zorder=6)

                for idx_a, alt in enumerate(alternativas_data):
                    ya = ys_alt[idx_a]
                    es_opt = idx_a == mejor_alt["idx"]
                    col_r = "#dc2626" if es_opt else "#64748b"
                    lw_r = 2.6 if es_opt else 1.5
                    ve_a = resumen[idx_a]["Valor Esperado (VE)"]

                    ax.plot([x_raiz, x_alt], [y_raiz, ya], color=col_r, lw=lw_r, zorder=2)
                    ax.text(
                        (x_raiz + x_alt) / 2,
                        (y_raiz + ya) / 2 + 0.03,
                        f"{alt['nombre']} (VE={ve_a:g})",
                        fontsize=8.5,
                        fontweight="bold" if es_opt else "normal",
                        color="#991b1b" if es_opt else "#0f172a",
                        ha="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col_r, lw=1.0),
                        zorder=5,
                    )

                    if alt["tipo"] == "directo":
                        ax.scatter([x_alt], [ya], s=320, color="#0284c7", edgecolors="#0f172a", lw=1.5, zorder=4)
                        ax.plot([x_alt, x_fin], [ya, ya], color=col_r, lw=lw_r, zorder=2)
                        ax.text(
                            x_fin + 0.02,
                            ya,
                            f"Pago: {float(alt['pago']):g}",
                            va="center",
                            fontsize=9,
                            fontweight="bold" if es_opt else "normal",
                        )
                    else:
                        ax.scatter([x_alt], [ya], s=420, marker="o", color="#f59e0b", edgecolors="#78350f", lw=1.8, zorder=5)
                        ax.text(x_alt, ya, "P", color="#111827", fontweight="bold", ha="center", va="center", zorder=6)

                        esc_list = alt["escenarios"]
                        m_e = len(esc_list)
                        span = min(0.18, 0.65 / max(n_a, 1))
                        ys_e = np.linspace(ya + span, ya - span, m_e) if m_e > 1 else [ya]

                        for j, esc in enumerate(esc_list):
                            ye = ys_e[j]
                            ax.plot([x_alt, x_fin], [ya, ye], color=col_r, lw=lw_r * 0.85, zorder=2)
                            lbl_e = f"{esc['nombre']} (p={float(esc['prob']):g}) → {float(esc['pago']):g}"
                            ax.text(
                                (x_alt + x_fin) / 2,
                                (ya + ye) / 2 + 0.02,
                                lbl_e,
                                fontsize=8,
                                ha="center",
                                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", lw=0.8),
                                zorder=4,
                            )

                ax.set_xlim(-0.02, 1.05)
                ax.set_ylim(0.0, 1.0)
                ax.axis("off")
                ax.set_title(f"Árbol de decisiones ({objetivo_ad})", fontsize=11.5, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                st.success(
                    f"Decisión óptima ({objetivo_ad}): **{mejor_alt['Alternativa']}** "
                    f"con **Valor Esperado = {mejor_alt['Valor Esperado (VE)']:g}**"
                )
                
