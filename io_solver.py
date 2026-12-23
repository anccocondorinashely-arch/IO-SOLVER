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


# FUNCIÓN AUXILIAR: DIBUJAR GRAFOS DE REDES (MENOS CRUCES Y SIN RECORTES)
def dibujar_grafo_red(nodos, aristas_info, dirigido=True, titulo="Red", resaltadas=None):
    resaltadas = resaltadas or set()
    n = len(nodos)
    if n == 0:
        return

    if n == 1:
        coords = [(0.0, 0.0)]
    elif n == 2:
        coords = [(-1.1, 0.0), (1.1, 0.0)]
    elif n == 3:
        coords = [(-1.2, 0.35), (0.0, -0.35), (1.2, 0.35)]
    else:
        n_cols = int(np.ceil(np.sqrt(n)))
        coords = []
        for idx in range(n):
            col = idx % n_cols
            items_en_col = sum(1 for k in range(n) if (k % n_cols) == col)
            pos_en_col = sum(1 for k in range(idx) if (k % n_cols) == col)

            x = -1.35 + (2.70 * col / max(n_cols - 1, 1))
            if items_en_col == 1:
                y = 0.0
            else:
                y = 1.05 - (2.10 * pos_en_col / (items_en_col - 1))

            if items_en_col > 1:
                y += 0.12 if col % 2 == 0 else -0.12
            coords.append((x, y))

    pos = {i: coords[i] for i in range(n)}

    fig, ax = plt.subplots(figsize=(8.8, 5.8))

    ordenadas_dibujo = sorted(
        aristas_info,
        key=lambda item: 1
        if ((item[0], item[1]) in resaltadas or (not dirigido and (item[1], item[0]) in resaltadas))
        else 0,
    )

    for idx_a, (u, v, lbl) in enumerate(ordenadas_dibujo):
        if u not in pos or v not in pos:
            continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        es_res = (u, v) in resaltadas or (not dirigido and (v, u) in resaltadas)
        color_a = "#dc2626" if es_res else "#64748b"
        lw_a = 2.8 if es_res else 1.5
        z_a = 3 if es_res else 2

        tiene_inversa = any(a == v and b == u for a, b, _ in aristas_info)
        rad = 0.15 if (dirigido and tiene_inversa) else (0.05 if dirigido else 0.0)

        if dirigido:
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color_a,
                    lw=lw_a,
                    shrinkA=22,
                    shrinkB=22,
                    connectionstyle=f"arc3,rad={rad}",
                ),
                zorder=z_a,
            )
        else:
            ax.plot([x1, x2], [y1, y2], color=color_a, lw=lw_a, zorder=z_a)

        dx, dy = x2 - x1, y2 - y1
        largo = np.hypot(dx, dy)
        nx_vec, ny_vec = (-dy / largo, dx / largo) if largo > 1e-6 else (0.0, 1.0)

        offset = 0.14 if (idx_a % 2 == 0) else -0.14
        if rad > 0:
            offset = 0.16
        mx = (x1 + x2) / 2 + nx_vec * offset
        my = (y1 + y2) / 2 + ny_vec * offset

        ax.text(
            mx,
            my,
            str(lbl),
            fontsize=8.5,
            fontweight="bold" if es_res else "normal",
            color="#991b1b" if es_res else "#0f172a",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="white",
                ec="#dc2626" if es_res else "#cbd5e1",
                lw=1.1 if es_res else 0.8,
                alpha=0.96,
            ),
            zorder=5,
        )

    xs = [pos[i][0] for i in range(n)]
    ys = [pos[i][1] for i in range(n)]
    ax.scatter(xs, ys, s=650, color="#1d4ed8", edgecolors="#172554", linewidths=2.0, zorder=4)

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
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.55, 1.55)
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
            v = col2.selectbox(
