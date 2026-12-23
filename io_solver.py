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
    ],
}
opciones = ["Inicio"] + [m for grupo in METODOS.values() for m in grupo]


# FUNCIÓN AUXILIAR: DIBUJAR GRAFOS DE REDES (CON ETIQUETAS SEPARADAS)
def dibujar_grafo_red(nodos, aristas_info, dirigido=True, titulo="Red", resaltadas=None):
    resaltadas = resaltadas or set()
    n = len(nodos)
    if n == 0:
        return

    angulos = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    pos = {i: (np.cos(angulos[i]), np.sin(angulos[i])) for i in range(n)}

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    ordenadas_dibujo = sorted(
        aristas_info,
        key=lambda item: 1 if ((item[0], item[1]) in resaltadas or (not dirigido and (item[1], item[0]) in resaltadas)) else 0,
    )

    for idx_a, (u, v, lbl) in enumerate(ordenadas_dibujo):
        if u not in pos or v not in pos:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        es_res = (u, v) in resaltadas or (not dirigido and (v, u) in resaltadas)
        color_a = "#dc2626" if es_res else "#475569"
        lw_a = 2.8 if es_res else 1.6
        z_a = 3 if es_res else 2

        if dirigido:
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color_a,
                    lw=lw_a,
                    shrinkA=20,
                    shrinkB=20,
                    connectionstyle="arc3,rad=0.10",
                ),
                zorder=z_a,
            )
        else:
            ax.plot([x1, x2], [y1, y2], color=color_a, lw=lw_a, zorder=z_a)

        dx, dy = x2 - x1, y2 - y1
        largo = np.hypot(dx, dy)
        if largo > 1e-6:
            nx_vec, ny_vec = -dy / largo, dx / largo
        else:
            nx_vec, ny_vec = 0.0, 1.0

        lado = 0.11 if (idx_a % 2 == 0) else -0.11
        mx = (x1 + x2) / 2 + nx_vec * lado
        my = (y1 + y2) / 2 + ny_vec * lado

        ax.text(
            mx,
            my,
            str(lbl),
            fontsize=9,
            fontweight="bold" if es_res else "normal",
            color="#991b1b" if es_res else "#0f172a",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc="white",
                ec="#dc2626" if es_res else "#94a3b8",
                lw=1.2 if es_res else 0.8,
                alpha=0.96,
            ),
            zorder=5,
        )

    xs = [pos[i][0] for i in range(n)]
    ys = [pos[i][1] for i in range(n)]
    ax.scatter(xs, ys, s=700, color="#1d4ed8", edgecolors="#172554", linewidths=2.2, zorder=4)

    for i, etiqueta in enumerate(nodos):
        ax.text(
            pos[i][0],
            pos[i][1],
            str(etiqueta),
            color="white",
            fontsize=9.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
        )

    ax.set_title(titulo, fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)


# FUNCIÓN AUXILIAR: OBTENER NOMBRES DE NODOS (LETRAS O NÚMEROS)
def solicitar_nombres_nodos(n_nodos, prefijo_key):
    st.subheader("Nombres / letras de los nodos")
    cols = st.columns(min(int(n_nodos), 5))
    nombres = []
    for i in range(int(n_nodos)):
        with cols[i % len(cols)]:
            val = st.text_input(f"Nodo {i+1}", value="", placeholder="Ej. A", key=f"{prefijo_key}_nom_{i}")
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
    st.caption("Ingresa nodos (ej. S, A, B, C, D, E, T), fuente, sumidero y aristas con capacidades.")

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
            st.warning("Completa el nombre o letra de todos los nodos.")
        elif len(set(nombres_nodos)) != len(nombres_nodos):
            st.warning("Los nombres o letras de los nodos no deben repetirse.")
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
            for u_o, v_o in np.argwhere(cap_orig > 0):
                enviado = max(0.0, cap_orig[u_o, v_o] - cap_res[u_o, v_o])
                aristas_finales.append((int(u_o), int(v_o), f"{enviado:g}/{cap_orig[u_o, v_o]:g}"))
            dibujar_grafo_red(
                nombres_nodos,
                aristas_finales,
                dirigido=True,
                titulo=f"Flujo final / Capacidad ({fuente_nom} → {sumidero_nom})",
            )

            st.success(f"Flujo máximo total de {fuente_nom} a {sumidero_nom}: **{flujo_total:g}**")

# 7. RUTA MAS CORTA (DIJKSTRA)
elif seleccion == "7. Ruta más corta (Dijkstra)":
    st.header(" #7 Modelos de Redes — Ruta más corta (Dijkstra)")
    st.caption("Puedes usar letras o nombres en los nodos (ej. A, B, C, D). Verás la red, el procedimiento y la ruta.")

    c1, c2, c3 = st.columns(3)
    n_nodos = c1.number_input("Número de nodos", min_value=2, max_value=10, value=None, step=1, key="dj_n")

    nombres_nodos = []
    if n_nodos is not None:
        nombres_nodos = solicitar_nombres_nodos(int(n_nodos), "dj")

    nodos_listos = bool(n_nodos is not None and all(nombres_nodos) and len(set(nombres_nodos)) == len(nombres_nodos))
    nodos_opts = nombres_nodos if nodos_listos else []

    inicio_nom = c2.selectbox("Nodo inicio", [None] + nodos_opts, key="dj_s")
    fin_nom = c3.selectbox("Nodo destino", [None] + nodos_opts, key="dj_t")

    dirigido = st.checkbox("Grafo dirigido", value=False, key="dj_dir")
    n_aristas = st.number_input("Número de conexiones", min_value=1, max_value=25, value=None, step=1, key="dj_m")

    aristas_raw = []
    if n_aristas is not None and nodos_listos:
        st.subheader("Conexiones y pesos")
        for i in range(int(n_aristas)):
            col1, col2, col3 = st.columns(3)
            u = col1.selectbox(f"Nodo A #{i+1}", [None] + nodos_opts, key=f"dj_u_{i}")
            v = col2.selectbox(f"Nodo B #{i+1}", [None] + nodos_opts, key=f"dj_v_{i}")
            w = col3.number_input(f"Peso/distancia #{i+1}", min_value=0.0, value=None, step=1.0, key=f"dj_w_{i}")
            aristas_raw.append((u, v, w))

    if st.button("Calcular ruta más corta", type="primary", key="dj_btn"):
        if n_nodos is None or not all(nombres_nodos):
            st.warning("Completa el nombre o letra de todos los nodos.")
        elif len(set(nombres_nodos)) != len(nombres_nodos):
            st.warning("Los nombres o letras de los nodos no deben repetirse.")
        elif inicio_nom is None or fin_nom is None or n_aristas is None or any(None in a for a in aristas_raw):
            st.warning("Completa todos los campos antes de calcular.")
        else:
            N = int(n_nodos)
            idx_map = {nom: i for i, nom in enumerate(nombres_nodos)}
            s_idx = idx_map[inicio_nom]
            t_idx = idx_map[fin_nom]
            aristas = [(idx_map[u], idx_map[v], float(w)) for u, v, w in aristas_raw]

            st.divider()
            st.subheader("1. Gráfica de la red")
            dibujar_grafo_red(
                nombres_nodos,
                [(u, v, f"{w:g}") for u, v, w in aristas],
                dirigido=dirigido,
                titulo="Grafo de distancias / costos",
            )

            ady = {i: [] for i in range(N)}
            for u, v, w in aristas:
                ady[u].append((v, w))
                if not dirigido:
                    ady[v].append((u, w))

            dist = [np.inf] * N
            prev = [-1] * N
            dist[s_idx] = 0.0
            pq = [(0.0, s_idx)]
            pasos_dj = []
            paso_num = 1

            while pq:
                d_act, u = heapq.heappop(pq)
                if d_act > dist[u]:
                    continue
                for v, w in ady[u]:
                    nueva_d = dist[u] + w
                    if nueva_d < dist[v]:
                        dist[v] = nueva_d
                        prev[v] = u
                        heapq.heappush(pq, (nueva_d, v))
                        pasos_dj.append(
                            f"Paso {paso_num}: desde **{nombres_nodos[u]}** hacia **{nombres_nodos[v]}** "
                            f"(peso {w:g}) → distancia a {nombres_nodos[v]} = **{nueva_d:g}**."
                        )
                        paso_num += 1

            st.subheader("2. Procedimiento paso a paso")
            if pasos_dj:
                for p in pasos_dj:
                    st.write("• " + p)
            else:
                st.info("No hubo actualizaciones de distancia.")

            st.dataframe(
                pd.DataFrame({
                    "Nodo": nombres_nodos,
                    "Distancia mínima": [d if not np.isinf(d) else "Inalcanzable" for d in dist],
                    "Anterior": [nombres_nodos[p] if p != -1 else "-" for p in prev],
                }),
                use_container_width=True,
            )

            st.subheader("3. Ruta más corta y gráfica resaltada")
            if np.isinf(dist[t_idx]):
                st.warning(f"No hay ruta desde {inicio_nom} hasta {fin_nom}.")
            else:
                camino = []
                cur = t_idx
                while cur != -1:
                    camino.append(cur)
                    cur = prev[cur]
                camino.reverse()
                camino_noms = [nombres_nodos[k] for k in camino]
                resalt = {(camino[k], camino[k + 1]) for k in range(len(camino) - 1)}
                dibujar_grafo_red(
                    nombres_nodos,
                    [(u, v, f"{w:g}") for u, v, w in aristas],
                    dirigido=dirigido,
                    titulo=f"Ruta más corta: {' → '.join(camino_noms)}",
                    resaltadas=resalt,
                )
                st.success(f"Ruta más corta: **{' → '.join(camino_noms)}** | Costo/distancia: **{dist[t_idx]:g}**")

# 8. ARBOL DE EXPANSION MINIMA (KRUSKAL)
elif seleccion == "8. Árbol de expansión mínima (Kruskal)":
    st.header(" #8 Modelos de Redes — Árbol de expansión mínima (Kruskal)")
    st.caption("Puedes usar letras o nombres en los nodos (ej. A, B, C, D). Verás la red, el procedimiento y el árbol resultante.")

    n_nodos = st.number_input("Número de nodos", min_value=2, max_value=10, value=None, step=1, key="kr_n")

    nombres_nodos = []
    if n_nodos is not None:
        nombres_nodos = solicitar_nombres_nodos(int(n_nodos), "kr")

    nodos_listos = bool(n_nodos is not None and all(nombres_nodos) and len(set(nombres_nodos)) == len(nombres_nodos))
    nodos_opts = nombres_nodos if nodos_listos else []

    n_aristas = st.number_input("Número de aristas", min_value=1, max_value=25, value=None, step=1, key="kr_m")

    aristas_raw = []
    if n_aristas is not None and nodos_listos:
        st.subheader("Aristas y costos")
        for i in range(int(n_aristas)):
            col1, col2, col3 = st.columns(3)
            u = col1.selectbox(f"Nodo A #{i+1}", [None] + nodos_opts, key=f"kr_u_{i}")
            v = col2.selectbox(f"Nodo B #{i+1}", [None] + nodos_opts, key=f"kr_v_{i}")
            w = col3.number_input(f"Costo #{i+1}", min_value=0.0, value=None, step=1.0, key=f"kr_w_{i}")
            aristas_raw.append((u, v, w))

    if st.button("Calcular Kruskal", type="primary", key="kr_btn"):
        if n_nodos is None or not all(nombres_nodos):
            st.warning("Completa el nombre o letra de todos los nodos.")
        elif len(set(nombres_nodos)) != len(nombres_nodos):
            st.warning("Los nombres o letras de los nodos no deben repetirse.")
        elif n_aristas is None or any(None in a for a in aristas_raw):
            st.warning("Completa todos los campos antes de calcular.")
        else:
            N = int(n_nodos)
            idx_map = {nom: i for i, nom in enumerate(nombres_nodos)}
            aristas = [(float(w), idx_map[u], idx_map[v]) for u, v, w in aristas_raw]

            st.divider()
            st.subheader("1. Grafo original")
            dibujar_grafo_red(
                nombres_nodos,
                [(u, v, f"{w:g}") for w, u, v in aristas],
                dirigido=False,
                titulo="Grafo original",
            )

            padre = list(range(N))

            def find(x):
                while padre[x] != x:
                    padre[x] = padre[padre[x]]
                    x = padre[x]
                return x

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra == rb:
                    return False
                padre[rb] = ra
                return True

            mst = []
            mst_pares = set()
            pasos_kr = []
            costo_total = 0.0

            for idx, (w, u, v) in enumerate(sorted(aristas, key=lambda t: t[0]), start=1):
                u_lbl, v_lbl = nombres_nodos[u], nombres_nodos[v]
                if u == v:
                    pasos_kr.append(f"Paso {idx}: arista ({u_lbl}–{v_lbl}) costo {w:g} → Descartada (bucle).")
                elif union(u, v):
                    mst.append({"Desde": u_lbl, "Hacia": v_lbl, "Costo": w})
                    mst_pares.add((u, v))
                    costo_total += w
                    pasos_kr.append(f"Paso {idx}: arista ({u_lbl}–{v_lbl}) costo {w:g} → **Aceptada**.")
                else:
                    pasos_kr.append(f"Paso {idx}: arista ({u_lbl}–{v_lbl}) costo {w:g} → Descartada (forma ciclo).")

            st.subheader("2. Procedimiento paso a paso")
            for p in pasos_kr:
                st.write("• " + p)

            if mst:
                st.dataframe(pd.DataFrame(mst), use_container_width=True)

            st.subheader("3. Árbol de expansión mínima")
            dibujar_grafo_red(
                nombres_nodos,
                [(u, v, f"{w:g}") for w, u, v in aristas],
                dirigido=False,
                titulo="Árbol de expansión mínima (resaltado)",
                resaltadas=mst_pares,
            )

            if len(mst) == N - 1:
                st.success(f"Costo total mínimo: **{costo_total:g}** ({len(mst)} aristas).")
            else:
                st.warning(f"Grafo no conectado ({len(mst)} de {N - 1} aristas). Costo parcial: **{costo_total:g}**.")

# 9. RUTA CRITICA (CPM)
elif seleccion == "9. Ruta crítica (CPM)":
    st.header(" #9 Modelos de Redes — Ruta crítica (CPM)")
    st.caption("Ingresa las actividades, duraciones y predecesoras. Verás el procedimiento, la tabla y la red.")

    n_act = st.number_input("Número de actividades", min_value=1, max_value=15, value=None, step=1, key="cpm_n")
    acts_raw = []
    if n_act is not None:
        st.subheader("Actividades")
        for i in range(int(n_act)):
            c1, c2, c3 = st.columns([1.2, 1, 1.8])
            nombre = c1.text_input(f"Actividad #{i+1}", value="", key=f"cpm_nom_{i}")
            dur = c2.number_input(f"Duración #{i+1}", min_value=0.0, value=None, step=1.0, key=f"cpm_dur_{i}")
            pred_txt = c3.text_input(f"Predecesoras #{i+1} (coma si hay varias)", value="", key=f"cpm_pred_{i}")
            acts_raw.append((nombre.strip(), dur, pred_txt.strip()))

    if st.button("Calcular ruta crítica", type="primary", key="cpm_btn"):
        if n_act is None or any(not nom or dur is None for nom, dur, _ in acts_raw):
            st.warning("Ingresa el nombre y la duración de todas las actividades.")
        else:
            acts = []
            for nom, dur, p_txt in acts_raw:
                preds = [p.strip() for p in p_txt.split(",") if p.strip()]
                acts.append({"id": nom, "dur": float(dur), "preds": preds})

            ES = {a["id"]: 0.0 for a in acts}
            EF = {a["id"]: a["dur"] for a in acts}

            for _ in range(len(acts) + 1):
                for a in acts:
                    aid = a["id"]
                    preds_val = [p for p in a["preds"] if p in EF]
                    es_val = max(EF[p] for p in preds_val) if preds_val else 0.0
                    ES[aid] = es_val
                    EF[aid] = es_val + a["dur"]

            dur_proyecto = max(EF.values()) if EF else 0.0
            LF = {a["id"]: dur_proyecto for a in acts}
            LS = {a["id"]: dur_proyecto - a["dur"] for a in acts}

            for _ in range(len(acts) + 1):
                for a in reversed(acts):
                    aid = a["id"]
                    sucesores = [b["id"] for b in acts if aid in b["preds"]]
                    lf_val = min(LS[s] for s in sucesores) if sucesores else dur_proyecto
                    LF[aid] = lf_val
                    LS[aid] = lf_val - a["dur"]

            tabla_cpm = []
            criticas = set()
            for a in acts:
                aid = a["id"]
                holgura = LS[aid] - ES[aid]
                es_crit = abs(holgura) < 1e-6
                if es_crit:
                    criticas.add(aid)
                tabla_cpm.append({
                    "Actividad": aid,
                    "Duración": a["dur"],
                    "ES": ES[aid],
                    "EF": EF[aid],
                    "LS": LS[aid],
                    "LF": LF[aid],
                    "Holgura": round(holgura, 4),
                    "Crítica": "Sí" if es_crit else "No",
                })

            st.divider()
            st.subheader("1. Procedimiento paso a paso")
            st.write("• **Pase hacia adelante:** ES = máx(EF predecesoras), EF = ES + duración.")
            st.write("• **Pase hacia atrás:** LF = mín(LS sucesoras), LS = LF - duración.")
            st.write("• **Holgura:** LS - ES (las actividades con holgura 0 forman la ruta crítica).")

            st.subheader("2. Tabla CPM")
            st.dataframe(pd.DataFrame(tabla_cpm), use_container_width=True)

            st.subheader("3. Red de precedencias")
            ids_nodos = [a["id"] for a in acts]
            idx_map = {aid: idx for idx, aid in enumerate(ids_nodos)}
            aristas_cpm = []
            resalt_cpm = set()
            for a in acts:
                aid = a["id"]
                for p in a["preds"]:
                    if p in idx_map:
                        aristas_cpm.append((idx_map[p], idx_map[aid], f"{a['dur']:g}"))
                        if p in criticas and aid in criticas:
                            resalt_cpm.add((idx_map[p], idx_map[aid]))

            dibujar_grafo_red(
                ids_nodos,
                aristas_cpm,
                dirigido=True,
                titulo="Red de actividades (CPM)",
                resaltadas=resalt_cpm,
            )

            st.success(
                f"Duración total: **{dur_proyecto:g}** | "
                f"Actividades críticas: **{', '.join([a['id'] for a in acts if a['id'] in criticas]) or 'Ninguna'}**"
            )

# 10. TEORIA DE JUEGOS (ESTRATEGIAS PURAS Y MIXTAS)
elif seleccion == "10. Estrategias puras y mixtas":
    st.header(" #10 Teoría de juegos — Estrategias puras y mixtas")
    st.caption("A (filas) maximiza su pago; B (columnas) minimiza el pago de A. Hay punto de silla cuando Maximin = Minimax (mínimo de fila = máximo de columna).")

    c1, c2 = st.columns(2)
    filas = c1.number_input("Estrategias de A (filas)", min_value=2, max_value=8, value=None, step=1, key="tj_filas")
    columnas = c2.number_input("Estrategias de B (columnas)", min_value=2, max_value=8, value=None, step=1, key="tj_cols")

    matriz_datos = []
    if filas is not None and columnas is not None:
        f_int, c_int = int(filas), int(columnas)
        st.subheader("Matriz de pagos (Jugador A)")
        for i in range(f_int):
            cols_ui = st.columns(c_int)
            matriz_datos.append([cols_ui[j].number_input(f"A{i+1} vs B{j+1}", value=None, step=1.0, key=f"tj_pay_{i}_{j}") for j in range(c_int)])

    if st.button("Resolver juego", type="primary", key="tj_resolver"):
        if filas is None or columnas is None or any(v is None for fila in matriz_datos for v in fila):
            st.warning("Completa las dimensiones y todos los valores de la matriz.")
        else:
            M = np.array(matriz_datos, dtype=float)
            min_filas = np.min(M, axis=1)
            max_cols = np.max(M, axis=0)
            maximin = float(np.max(min_filas))
            minimax = float(np.min(max_cols))
            hay_silla = bool(np.isclose(maximin, minimax))

            celdas_silla = []
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if np.isclose(M[i, j], min_filas[i]) and np.isclose(M[i, j], max_cols[j]):
                        celdas_silla.append((i, j, float(M[i, j])))

            st.divider()
            st.subheader("Paso 1. Mínimo de cada fila (Maximin) y máximo de cada columna (Minimax)")
            col_a, col_b = st.columns(2)
            with col_a:
                st.dataframe(
                    pd.DataFrame({
                        "Estrategia A": [f"A{i+1}" for i in range(M.shape[0])],
                        "Mínimo de fila": min_filas,
                    }),
                    use_container_width=True,
                )
                st.write(f"**Maximin** = mayor de los mínimos de fila = **{maximin:g}**")

            with col_b:
                st.dataframe(
                    pd.DataFrame({
                        "Estrategia B": [f"B{j+1}" for j in range(M.shape[1])],
                        "Máximo de columna": max_cols,
                    }),
                    use_container_width=True,
                )
                st.write(f"**Minimax** = menor de los máximos de columna = **{minimax:g}**")

            st.subheader("Paso 2. ¿Cómo saber si tiene punto de silla?")
            st.write(
                "Regla: existe **punto de silla** si **Maximin = Minimax** y la celda es a la vez el "
                "**mínimo de su fila** y el **máximo de su columna**."
            )

            if hay_silla and celdas_silla:
                desc_celdas = [f"(A{i+1}, B{j+1}) con valor {val:g}" for i, j, val in celdas_silla]
                st.success(
                    f"**Sí tiene punto de silla** porque Maximin ({maximin:g}) = Minimax ({minimax:g}). "
                    f"Ubicación: **{', '.join(desc_celdas)}** → Valor del juego **V = {maximin:g}** (estrategia pura)."
                )
            else:
                st.warning(
                    f"**No tiene punto de silla** porque Maximin ({maximin:g}) ≠ Minimax ({minimax:g}). "
                    "Ninguna celda es mínimo de su fila y máximo de su columna a la vez; se analizan **estrategias mixtas**."
                )

                st.subheader("Paso 3. Estrategias mixtas")
                if M.shape == (2, 2):
                    a, b = M[0, 0], M[0, 1]
                    c, d = M[1, 0], M[1, 1]
                    den = a - b - c + d
                    if np.isclose(den, 0):
                        st.error("El denominador (a - b - c + d) es 0.")
                    else:
                        p = (d - c) / den
                        q = (d - b) / den
                        V = (a * d - b * c) / den
                        st.write(f"p (A1) = {p:.4f} ({p*100:.2f}%), 1 - p (A2) = {1-p:.4f} ({(1-p)*100:.2f}%)")
                        st.write(f"q (B1) = {q:.4f} ({q*100:.2f}%), 1 - q (B2) = {1-q:.4f} ({(1-q)*100:.2f}%)")
                        st.write(f"Valor esperado V = **{V:.4f}**")
                else:
                    st.info("La fórmula directa de estrategias mixtas está implementada para matrices de **2×2**.")

st.divider()
st.caption("Proyecto académico · Investigación de Operaciones")
