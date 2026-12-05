import math
from itertools import combinations
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st

st.set_page_config(
    page_title="IO SOLVER · Python",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos inspirados en la interfaz original de IO SOLVER
st.markdown("""
<style>
    .stApp { background-color: #f5f7fa; color: #1c2b3b; }
    [data-testid="stSidebar"] { background-color: #10263e; }
    [data-testid="stSidebar"] * { color: #d9e4ef !important; }
    .hero-banner {
        background: linear-gradient(112deg, #142f4c, #1b527c);
        color: #ffffff;
        padding: 28px 32px;
        border-radius: 14px;
        margin-bottom: 20px;
    }
    .hero-banner p { color: #d0deeb; margin-bottom: 0; }
    .metric-box {
        background: #ffffff;
        border: 1px solid #e5eaf0;
        border-radius: 10px;
        padding: 14px 16px;
        text-align: center;
    }
    .metric-box small { color: #718096; font-weight: 700; font-size: 11px; text-transform: uppercase; }
    .metric-box h3 { color: #1e6fa8; margin: 4px 0 0 0; font-size: 24px; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 1. MOTOR DE MÉTODO GRÁFICO (2 VARIABLES)
# ==========================================
def solve_2x2(r1, r2):
    det = r1["a"] * r2["b"] - r2["a"] * r1["b"]
    if abs(det) < 1e-10:
        return None
    x = (r1["c"] * r2["b"] - r2["c"] * r1["b"]) / det
    y = (r1["a"] * r2["c"] - r2["a"] * r1["c"]) / det
    return {"x": x, "y": y}


def convex_hull(points):
    pts = sorted(points, key=lambda p: (p["x"], p["y"]))
    if len(pts) <= 2:
        return pts
    cross = lambda o, a, b: (a["x"] - o["x"]) * (b["y"] - o["y"]) - (a["y"] - o["y"]) * (b["x"] - o["x"])
    lo, up = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    return lo[:-1] + up[:-1]


def resolver_grafico(sense, c1, c2, cons):
    lines = cons + [
        {"a": 1.0, "b": 0.0, "sign": ">=", "c": 0.0},
        {"a": 0.0, "b": 1.0, "sign": ">=", "c": 0.0},
    ]
    candidates = [{"x": 0.0, "y": 0.0}]
    for r1, r2 in combinations(lines, 2):
        p = solve_2x2(r1, r2)
        if p is not None and math.isfinite(p["x"]) and math.isfinite(p["y"]):
            candidates.append(p)

    def feasible(p):
        for r in lines:
            v = r["a"] * p["x"] + r["b"] * p["y"]
            if r["sign"] == "<=" and v > r["c"] + 1e-7:
                return False
            if r["sign"] == ">=" and v < r["c"] - 1e-7:
                return False
            if r["sign"] == "=" and abs(v - r["c"]) > 1e-7:
                return False
        return True

    unique = []
    for p in candidates:
        if feasible(p) and not any(abs(q["x"] - p["x"]) < 1e-6 and abs(q["y"] - p["y"]) < 1e-6 for q in unique):
            unique.append(p)

    if not unique:
        return None

    for p in unique:
        p["z"] = c1 * p["x"] + c2 * p["y"]

    unique.sort(key=lambda p: p["z"], reverse=(sense == "max"))
    return unique


def dibujar_grafico(cons, pts, best):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=100)
    max_x = max([10.0] + [p["x"] * 1.25 for p in pts] + [r["c"] / r["a"] * 1.1 for r in cons if r["a"] > 0 and r["c"] > 0])
    max_y = max([10.0] + [p["y"] * 1.25 for p in pts] + [r["c"] / r["b"] * 1.1 for r in cons if r["b"] > 0 and r["c"] > 0])
    x_lim = min(max(max_x, 10.0), 10000.0)
    y_lim = min(max(max_y, 10.0), 10000.0)

    hull = convex_hull(pts)
    if len(hull) >= 3:
        ax.fill([p["x"] for p in hull], [p["y"] for p in hull], color="#298bc1", alpha=0.18, label="Región factible")

    colors = ["#df8b43", "#6c7fca", "#2e9b7b", "#b26bb8"]
    for i, r in enumerate(cons):
        col = colors[i % len(colors)]
        lbl = f"{r['a']}x₁ + {r['b']}x₂ {r['sign']} {r['c']}"
        if abs(r["b"]) > 1e-10:
            xs = [0, x_lim]
            ys = [(r["c"] - r["a"] * x) / r["b"] for x in xs]
            ax.plot(xs, ys, color=col, lw=1.8, label=lbl)
        elif abs(r["a"]) > 1e-10:
            ax.axvline(x=r["c"] / r["a"], color=col, lw=1.8, label=lbl)

    ax.scatter([p["x"] for p in pts], [p["y"] for p in pts], color="#287fb6", zorder=4, s=35)
    ax.scatter([best["x"]], [best["y"]], color="#16845b", edgecolor="white", lw=1.5, zorder=5, s=110, label="Óptimo")
    ax.annotate("Óptimo", (best["x"], best["y"]), textcoords="offset points", xytext=(8, 8), fontweight="bold", color="#176d4e")

    ax.set_xlim(0, x_lim)
    ax.set_ylim(0, y_lim)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


# ==========================================
# 2. MOTOR SIMPLEX / GRAN M (n VARIABLES)
# ==========================================
def resolver_simplex_gran_m(sense, c, cons, M=1e6):
    n_vars = len(c)
    obj = np.array(c, dtype=float) if sense == "max" else -np.array(c, dtype=float)
    m = len(cons)
    A_rows, rhs_list, signs = [], [], []

    for r in cons:
        row_orig = np.array(r["coeffs"], dtype=float)
        sign = r["sign"]
        rhs = float(r["rhs"])
        if rhs < 0:
            rhs *= -1
            row_orig *= -1
            sign = ">=" if sign == "<=" else ("<=" if sign == ">=" else "=")
        A_rows.append(row_orig)
        rhs_list.append(rhs)
        signs.append(sign)

    extra_cols = []
    for i, s in enumerate(signs):
        if s == "<=":
            extra_cols.append(("s", i))
        elif s == ">=":
            extra_cols.append(("e", i))
            extra_cols.append(("a", i))
        elif s == "=":
            extra_cols.append(("a", i))

    total_cols = n_vars + len(extra_cols)
    var_names = [f"x{j+1}" for j in range(n_vars)]
    c_ext = list(obj)
    art_indices = []

    for kind, _ in extra_cols:
        if kind == "s":
            var_names.append(f"s{len([k for k in var_names if k.startswith('s')])+1}")
            c_ext.append(0.0)
        elif kind == "e":
            var_names.append(f"e{len([k for k in var_names if k.startswith('e')])+1}")
            c_ext.append(0.0)
        elif kind == "a":
            a_idx = len(var_names)
            var_names.append(f"A{len(art_indices)+1}")
            c_ext.append(-M)
            art_indices.append(a_idx)

    c_ext = np.array(c_ext, dtype=float)
    tableau = np.zeros((m + 1, total_cols + 1), dtype=float)
    basis = []

    for i in range(m):
        tableau[i, :n_vars] = A_rows[i]
        tableau[i, -1] = rhs_list[i]

    col_cursor = n_vars
    for kind, row_i in extra_cols:
        if kind == "s":
            tableau[row_i, col_cursor] = 1.0
            basis.append(col_cursor)
        elif kind == "e":
            tableau[row_i, col_cursor] = -1.0
        elif kind == "a":
            tableau[row_i, col_cursor] = 1.0
            basis.append(col_cursor)
        col_cursor += 1

    tableau[m, :total_cols] = -c_ext
    for i, b_col in enumerate(basis):
        if abs(c_ext[b_col]) > 1e-9:
            tableau[m, :] += c_ext[b_col] * tableau[i, :]

    iterations = []
    for it in range(50):
        entering = int(np.argmin(tableau[m, :total_cols]))
        min_rc = tableau[m, entering]
        row_labels = [var_names[b] for b in basis] + ["Z"]
        col_headers = var_names + ["LD"]

        if min_rc >= -1e-7:
            iterations.append({
                "iter": it,
                "status": "Óptimo",
                "entering": None,
                "leaving": None,
                "table": tableau.copy(),
                "row_labels": row_labels,
                "col_headers": col_headers,
            })
            break

        ratios = [tableau[i, -1] / tableau[i, entering] if tableau[i, entering] > 1e-7 else np.inf for i in range(m)]
        leaving = int(np.argmin(ratios))
        if np.isinf(ratios[leaving]):
            return {"status": "No acotado", "iterations": iterations}

        iterations.append({
            "iter": it,
            "status": "Iteración",
            "entering": var_names[entering],
            "leaving": var_names[basis[leaving]],
            "table": tableau.copy(),
            "row_labels": row_labels,
            "col_headers": col_headers,
        })

        pivot = tableau[leaving, entering]
        tableau[leaving, :] /= pivot
        for i in range(m + 1):
            if i != leaving:
                tableau[i, :] -= tableau[i, entering] * tableau[leaving, :]
        basis[leaving] = entering

    sol = {f"x{j+1}": 0.0 for j in range(n_vars)}
    for i, b_col in enumerate(basis):
        val = max(0.0, tableau[i, -1])
        if b_col in art_indices and val > 1e-5:
            return {"status": "Infactible", "iterations": iterations}
        if b_col < n_vars:
            sol[f"x{b_col+1}"] = val

    z_val = tableau[m, -1] if sense == "max" else -tableau[m, -1]
    return {"status": "Óptimo", "z": z_val, "sol": sol, "iterations": iterations}


# ==========================================
# 3. MOTOR DE MODELOS DE REDES
# ==========================================
def parse_edges(text):
    edges = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.replace("->", ",").split(",")]
        if len(parts) < 3:
            continue
        edges.append((parts[0], parts[1], float(parts[2])))
    return edges


def ford_fulkerson_iteraciones(edges, source, sink):
    cap = {}
    adj = {}
    for u, v, w in edges:
        cap[(u, v)] = cap.get((u, v), 0.0) + float(w)
        cap.setdefault((v, u), 0.0)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    if source not in adj or sink not in adj or source == sink:
        return 0.0, {}, []

    flow = {edge: 0.0 for edge in cap}
    iteraciones = []
    paso = 0

    while True:
        parent = {source: None}
        queue = deque([source])

        while queue and sink not in parent:
            curr = queue.popleft()
            for nxt in sorted(adj.get(curr, [])):
                residual = cap[(curr, nxt)] - flow[(curr, nxt)]
                if nxt not in parent and residual > 1e-9:
                    parent[nxt] = curr
                    queue.append(nxt)

        if sink not in parent:
            break

        path_nodes = []
        path_edges = []
        bottleneck = math.inf
        node = sink
        while parent[node] is not None:
            prev = parent[node]
            path_nodes.append(node)
            path_edges.append((prev, node))
            residual = cap[(prev, node)] - flow[(prev, node)]
            if residual < bottleneck:
                bottleneck = residual
            node = prev
        path_nodes.append(source)
        path_nodes.reverse()
        path_edges.reverse()

        for u, v in path_edges:
            flow[(u, v)] += bottleneck
            flow[(v, u)] -= bottleneck

        paso += 1
        total_actual = sum(max(0.0, flow[(source, v)]) for v in adj.get(source, []))
        iteraciones.append({
            "iteracion": paso,
            "camino": " → ".join(path_nodes),
            "aristas": path_edges,
            "incremento": round(bottleneck, 4),
            "flujo_acumulado": round(total_actual, 4),
        })

    flujo_maximo = sum(max(0.0, flow[(source, v)]) for v in adj.get(source, []))
    flujo_por_arista = {k: round(max(0.0, v), 4) for k, v in flow.items() if cap[k] > 0}
    return flujo_maximo, flujo_por_arista, iteraciones


def dibujar_grafo(edges, directed=False, highlight_edges=None, edge_labels_custom=None):
    G = nx.DiGraph() if directed else nx.Graph()
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)

    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=100)

    highlight_set = set()
    if highlight_edges:
        for u, v in highlight_edges:
            highlight_set.add((u, v))
            if not directed:
                highlight_set.add((v, u))

    normal_e = [(u, v) for u, v in G.edges() if (u, v) not in highlight_set]
    high_e = [(u, v) for u, v in G.edges() if (u, v) in highlight_set]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#e8f3fc", edgecolors="#2477bd", linewidths=2, node_size=750)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_weight="bold", font_color="#142b45")
    nx.draw_networkx_edges(G, pos, edgelist=normal_e, ax=ax, edge_color="#94a3b8", width=1.6, arrows=directed, arrowsize=16)
    nx.draw_networkx_edges(G, pos, edgelist=high_e, ax=ax, edge_color="#16845b", width=3.0, arrows=directed, arrowsize=18)

    labels = edge_labels_custom if edge_labels_custom else {(u, v): f"{d['weight']}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_size=9, font_color="#1c2b3b")
    ax.axis("off")
    fig.tight_layout()
    return fig


# ==========================================
# 4. MOTOR CPM / PERT (RUTA CRÍTICA)
# ==========================================
def resolver_cpm_pert(activities):
    nodes = {}
    for act in activities:
        aid = act["id"].strip()
        if not aid:
            continue
        nodes[aid] = {
            "id": aid,
            "desc": act.get("desc", ""),
            "dur": float(act["dur"]),
            "var": float(act.get("var", 0.0)),
            "preds": [p.strip() for p in act["preds"] if p.strip() and p.strip() != "-"],
            "succs": [],
            "es": 0.0,
            "ef": 0.0,
            "ls": 0.0,
            "lf": 0.0,
            "slack": 0.0,
            "critical": False,
        }

    in_degree = {k: 0 for k in nodes}
    for aid, data in nodes.items():
        for p in data["preds"]:
            if p not in nodes:
                raise ValueError(f"La actividad '{aid}' depende de '{p}', que no existe.")
            nodes[p]["succs"].append(aid)
            in_degree[aid] += 1

    queue = deque([k for k, deg in in_degree.items() if deg == 0])
    topo_order = []
    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in nodes[u]["succs"]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                queue.append(v)

    if len(topo_order) != len(nodes):
        raise ValueError("Se detectó una dependencia circular (ciclo) entre las actividades.")

    for u in topo_order:
        es = max([nodes[p]["ef"] for p in nodes[u]["preds"]], default=0.0)
        nodes[u]["es"] = es
        nodes[u]["ef"] = es + nodes[u]["dur"]

    project_duration = max([n["ef"] for n in nodes.values()], default=0.0)

    for u in reversed(topo_order):
        lf = min([nodes[s]["ls"] for s in nodes[u]["succs"]], default=project_duration)
        nodes[u]["lf"] = lf
        nodes[u]["ls"] = lf - nodes[u]["dur"]
        nodes[u]["slack"] = round(nodes[u]["ls"] - nodes[u]["es"], 6)
        nodes[u]["critical"] = abs(nodes[u]["slack"]) < 1e-6

    critical_activities = [nodes[u]["id"] for u in topo_order if nodes[u]["critical"]]
    critical_variance = sum(nodes[u]["var"] for u in topo_order if nodes[u]["critical"])
    return {
        "order": topo_order,
        "nodes": nodes,
        "duration": project_duration,
        "critical_activities": critical_activities,
        "critical_std": math.sqrt(critical_variance),
    }


def dibujar_red_cpm(cpm_res):
    nodes = cpm_res["nodes"]
    order = cpm_res["order"]
    G = nx.DiGraph()

    G.add_node("INICIO", critical=True)
    G.add_node("FIN", critical=True)

    for aid in order:
        G.add_node(aid, critical=nodes[aid]["critical"])
        if not nodes[aid]["preds"]:
            G.add_edge("INICIO", aid, critical=nodes[aid]["critical"])
        for p in nodes[aid]["preds"]:
            is_crit_edge = nodes[p]["critical"] and nodes[aid]["critical"] and abs(nodes[p]["ef"] - nodes[aid]["es"]) < 1e-6
            G.add_edge(p, aid, critical=is_crit_edge)
        if not nodes[aid]["succs"]:
            is_fin_crit = nodes[aid]["critical"] and abs(nodes[aid]["ef"] - cpm_res["duration"]) < 1e-6
            G.add_edge(aid, "FIN", critical=is_fin_crit)

    levels = {}
    for aid in order:
        lvl = int(round(nodes[aid]["es"]))
        levels.setdefault(lvl, []).append(aid)

    pos = {"INICIO": (-1.5, 0.0)}
    sorted_lvls = sorted(levels.keys())
    for x_idx, lvl in enumerate(sorted_lvls):
        group = levels[lvl]
        for y_idx, aid in enumerate(group):
            y_pos = (len(group) - 1) / 2.0 - y_idx
            pos[aid] = (x_idx * 1.8, y_pos * 1.4)
    pos["FIN"] = (len(sorted_lvls) * 1.8, 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=100)
    crit_nodes = [n for n, d in G.nodes(data=True) if d.get("critical")]
    norm_nodes = [n for n, d in G.nodes(data=True) if not d.get("critical")]

    crit_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("critical")]
    norm_edges = [(u, v) for u, v, d in G.edges(data=True) if not d.get("critical")]

    nx.draw_networkx_nodes(G, pos, nodelist=norm_nodes, ax=ax, node_color="#e8f3fc", edgecolors="#2477bd", linewidths=1.8, node_size=900)
    nx.draw_networkx_nodes(G, pos, nodelist=crit_nodes, ax=ax, node_color="#fee2e2", edgecolors="#dc2626", linewidths=2.2, node_size=950)

    labels = {}
    for n in G.nodes():
        if n in ("INICIO", "FIN"):
            labels[n] = n
        else:
            labels[n] = f"{n}\n({nodes[n]['dur']:g})"
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=8.5, font_weight="bold", font_color="#1c2b3b")

    nx.draw_networkx_edges(G, pos, edgelist=norm_edges, ax=ax, edge_color="#94a3b8", width=1.5, arrows=True, arrowsize=15)
    nx.draw_networkx_edges(G, pos, edgelist=crit_edges, ax=ax, edge_color="#dc2626", width=2.8, arrows=True, arrowsize=17)

    ax.set_title("Diagrama de Red (Rojo = Ruta Crítica)", fontsize=10, color="#334155")
    ax.axis("off")
    fig.tight_layout()
    return fig


# ==========================================
# NAVEGACIÓN PRINCIPAL
# ==========================================
with st.sidebar:
    st.markdown("### IO SOLVER")
    st.caption("Operations Research · Python")
    seccion = st.radio(
        "Módulos activos",
        [
            "Inicio",
            "Método gráfico",
            "Simplex / Gran M",
            "Modelos de redes",
            "CPM / PERT",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Versión Python · PL, Redes y CPM/PERT")

if seccion == "Inicio":
    st.markdown("""
    <div class="hero-banner">
        <small style="letter-spacing:1.5px; color:#8dc6ed; font-weight:700;">PLATAFORMA DE APRENDIZAJE Y CÁLCULO</small>
        <h1 style="margin:6px 0 10px 0;">Investigación de Operaciones, resuelta paso a paso.</h1>
        <p>Modela tus ejercicios, ejecuta los algoritmos de <strong>Programación Lineal</strong>, <strong>Modelos de Redes</strong> y <strong>CPM / PERT</strong> y comprende de dónde sale cada resultado.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 01 · Método gráfico")
        st.write("Optimización de 2 variables con región factible, vértices y punto óptimo.")
        st.markdown("#### 03 · Modelos de redes")
        st.write("Kruskal, Prim, Dijkstra y Ford-Fulkerson con iteraciones y visualización de grafos.")
    with c2:
        st.markdown("#### 02 · Simplex / Gran M")
        st.write("Modelos lineales de n variables con restricciones ≤, ≥ e =, mostrando tablas de iteración.")
        st.markdown("#### 04 · CPM / PERT")
        st.write("Tiempos tempranos y tardíos (ES, EF, LS, LF), holguras, ruta crítica y desviación PERT.")

elif seccion == "Método gráfico":
    st.title("Método gráfico")
    st.caption("Maximización o minimización con dos variables de decisión (x₁, x₂ ≥ 0).")

    if "g_cons" not in st.session_state:
        st.session_state.g_cons = [
            {"a": 6.0, "b": 4.0, "sign": "<=", "c": 240.0},
            {"a": 2.0, "b": 3.0, "sign": "<=", "c": 120.0},
            {"a": 1.0, "b": 0.0, "sign": "<=", "c": 35.0},
        ]
        st.session_state.g_c1 = 900.0
        st.session_state.g_c2 = 700.0
        st.session_state.g_sense = "max"

    _, top_r = st.columns([3, 1])
    with top_r:
        if st.button("Cargar ejemplo del informe", use_container_width=True):
            st.session_state.g_cons = [
                {"a": 6.0, "b": 4.0, "sign": "<=", "c": 240.0},
                {"a": 2.0, "b": 3.0, "sign": "<=", "c": 120.0},
                {"a": 1.0, "b": 0.0, "sign": "<=", "c": 35.0},
            ]
            st.session_state.g_c1 = 900.0
            st.session_state.g_c2 = 700.0
            st.session_state.g_sense = "max"
            st.rerun()

    col_in, col_out = st.columns([1, 1.45])
    with col_in:
        st.subheader("1. Define el modelo")
        sense_lbl = st.radio("Tipo de optimización", ["Maximizar", "Minimizar"], index=0 if st.session_state.g_sense == "max" else 1, horizontal=True)
        sense = "max" if sense_lbl == "Maximizar" else "min"

        fo1, fo2 = st.columns(2)
        c1 = fo1.number_input("Coeficiente x₁ (Z)", value=float(st.session_state.g_c1), step=10.0)
        c2 = fo2.number_input("Coeficiente x₂ (Z)", value=float(st.session_state.g_c2), step=10.0)

        st.markdown("**Restricciones**")
        for idx, r in enumerate(st.session_state.g_cons):
            rc1, rc2, rc3, rc4, rc5 = st.columns([1.2, 1.2, 1.1, 1.3, 0.6])
            r["a"] = rc1.number_input(f"a_{idx}", value=float(r["a"]), key=f"ga_{idx}", label_visibility="collapsed")
            r["b"] = rc2.number_input(f"b_{idx}", value=float(r["b"]), key=f"gb_{idx}", label_visibility="collapsed")
            r["sign"] = rc3.selectbox(f"s_{idx}", ["<=", ">=", "="], index=["<=", ">=", "="].index(r["sign"]), key=f"gs_{idx}", label_visibility="collapsed")
            r["c"] = rc4.number_input(f"c_{idx}", value=float(r["c"]), key=f"gc_{idx}", label_visibility="collapsed")
            if rc5.button("✕", key=f"del_{idx}"):
                st.session_state.g_cons.pop(idx)
                st.rerun()

        b_add, b_clr = st.columns(2)
        if b_add.button("+ Agregar restricción", use_container_width=True):
            st.session_state.g_cons.append({"a": 1.0, "b": 1.0, "sign": "<=", "c": 10.0})
            st.rerun()
        if b_clr.button("Limpiar", use_container_width=True):
            st.session_state.g_cons = [{"a": 1.0, "b": 1.0, "sign": "<=", "c": 10.0}]
            st.rerun()

        st.button("Resolver modelo", type="primary", use_container_width=True)

    with col_out:
        st.subheader("2. Solución y análisis")
        pts = resolver_grafico(sense, c1, c2, st.session_state.g_cons)
        if not pts:
            st.error("No se encontraron vértices factibles. Revisa las restricciones.")
        else:
            best = pts[0]
            m1, m2, m3 = st.columns(3)
            m1.markdown(f'<div class="metric-box"><small>Valor óptimo (Z)</small><h3>{best["z"]:,.4f}</h3></div>', unsafe_allow_html=True)
            m2.markdown(f'<div class="metric-box"><small>Variable x₁</small><h3>{best["x"]:,.4f}</h3></div>', unsafe_allow_html=True)
            m3.markdown(f'<div class="metric-box"><small>Variable x₂</small><h3>{best["y"]:,.4f}</h3></div>', unsafe_allow_html=True)

            st.markdown("")
            st.pyplot(dibujar_grafico(st.session_state.g_cons, pts, best))

            tabla_pts = [
                {
                    "Vértice": chr(65 + i),
                    "x₁": round(p["x"], 4),
                    "x₂": round(p["y"], 4),
                    "Z": round(p["z"], 4),
                    "Estado": "Óptimo" if i == 0 else "Factible",
                }
                for i, p in enumerate(pts)
            ]
            st.dataframe(tabla_pts, use_container_width=True, hide_index=True)

elif seccion == "Simplex / Gran M":
    st.title("Simplex / Gran M")
    st.caption("Resuelve modelos lineales de n variables con restricciones ≤, ≥ e =.")

    c_top1, c_top2 = st.columns(2)
    sense_s = "max" if c_top1.selectbox("Objetivo", ["Maximizar", "Minimizar"]) == "Maximizar" else "min"
    n_vars = int(c_top2.number_input("Número de variables (x₁ ... xₙ)", min_value=2, max_value=8, value=2, step=1))

    st.markdown("**Función objetivo**")
    obj_cols = st.columns(n_vars)
    c_coeffs = [obj_cols[j].number_input(f"c_{j+1} (x{j+1})", value=900.0 if j == 0 else (700.0 if j == 1 else 0.0), key=f"s_c_{j}") for j in range(n_vars)]

    n_cons = int(st.number_input("Número de restricciones", min_value=1, max_value=10, value=3, step=1))
    defaults = [([6.0, 4.0], "<=", 240.0), ([2.0, 3.0], "<=", 120.0), ([1.0, 0.0], "<=", 35.0)]
    cons_s = []
    for i in range(n_cons):
        cols = st.columns(n_vars + 2)
        def_row, def_sg, def_rhs = defaults[i] if i < len(defaults) and n_vars == 2 else ([0.0] * n_vars, "<=", 0.0)
        coeffs = [cols[j].number_input(f"a_{i}_{j}", value=float(def_row[j]), key=f"sa_{i}_{j}", label_visibility="collapsed") for j in range(n_vars)]
        sign = cols[n_vars].selectbox(f"sg_{i}", ["<=", ">=", "="], index=["<=", ">=", "="].index(def_sg), key=f"ssg_{i}", label_visibility="collapsed")
        rhs = cols[n_vars + 1].number_input(f"rhs_{i}", value=float(def_rhs), key=f"srhs_{i}", label_visibility="collapsed")
        cons_s.append({"coeffs": coeffs, "sign": sign, "rhs": rhs})

    if st.button("Ejecutar Simplex / Gran M", type="primary"):
        res = resolver_simplex_gran_m(sense_s, c_coeffs, cons_s)
        if res["status"] != "Óptimo":
            st.error(f"Estado del modelo: {res['status']}")
        else:
            st.success(f"Solución óptima encontrada: Z = {res['z']:,.4f}")
            st.json(res["sol"])
            with st.expander("Ver tablas de iteraciones", expanded=True):
                for it_data in res["iterations"]:
                    st.markdown(f"**Iteración {it_data['iter']}** — Entra: `{it_data['entering']}` | Sale: `{it_data['leaving']}`")
                    df_t = {"Base / Fila": it_data["row_labels"]}
                    for idx, col in enumerate(it_data["col_headers"]):
                        df_t[col] = [round(float(val), 3) for val in it_data["table"][:, idx]]
                    st.dataframe(df_t, use_container_width=True, hide_index=True)

elif seccion == "Modelos de redes":
    st.title("Modelos de redes")
    st.caption("Árbol de expansión mínima (Kruskal y Prim), Ruta más corta (Dijkstra) y Flujo máximo (Ford-Fulkerson).")

    algoritmo = st.selectbox(
        "Selecciona algoritmo",
        [
            "Árbol de expansión mínima (Kruskal)",
            "Árbol de expansión mínima (Prim)",
            "Ruta más corta (Dijkstra)",
            "Flujo máximo (Ford-Fulkerson)",
        ],
    )

    ejemplo_edges = "A, B, 4\nA, C, 2\nB, C, 1\nB, D, 5\nC, D, 8\nC, E, 10\nD, E, 2\nD, F, 6\nE, F, 3"
    raw_edges = st.text_area(
        "Aristas (formato: origen, destino, peso/capacidad — una por línea)",
        value=ejemplo_edges,
        height=160,
    )
    edges = parse_edges(raw_edges)

    if not edges:
        st.warning("Ingresa al menos una arista válida.")
    else:
        nodes = sorted({u for u, v, _ in edges} | {v for u, v, _ in edges})
        col_g1, col_g2 = st.columns([1.2, 1])

        if "expansión mínima" in algoritmo:
            G_undir = nx.Graph()
            for u, v, w in edges:
                G_undir.add_edge(u, v, weight=w)
            method = "kruskal" if "Kruskal" in algoritmo else "prim"
            mst = nx.minimum_spanning_tree(G_undir, weight="weight", algorithm=method)
            mst_edges = list(mst.edges())
            total_w = sum(d["weight"] for _, _, d in mst.edges(data=True))

            with col_g1:
                st.pyplot(dibujar_grafo(edges, directed=False, highlight_edges=mst_edges))
            with col_g2:
                st.metric("Costo / Peso total MST", f"{total_w:,.4f}")
                st.dataframe([{"Origen": u, "Destino": v, "Peso": d["weight"]} for u, v, d in mst.edges(data=True)], use_container_width=True, hide_index=True)

        elif "Dijkstra" in algoritmo:
            G_dir = nx.DiGraph()
            for u, v, w in edges:
                G_dir.add_edge(u, v, weight=w)
            origen = st.selectbox("Nodo origen", nodes)
            destino = st.selectbox("Nodo destino", nodes, index=len(nodes) - 1)
            try:
                path = nx.dijkstra_path(G_dir, source=origen, target=destino, weight="weight")
                dist = nx.dijkstra_path_length(G_dir, source=origen, target=destino, weight="weight")
                path_edges = list(zip(path[:-1], path[1:]))
                with col_g1:
                    st.pyplot(dibujar_grafo(edges, directed=True, highlight_edges=path_edges))
                with col_g2:
                    st.metric("Distancia mínima", f"{dist:,.4f}")
                    st.info("Ruta: " + " → ".join(path))
            except nx.NetworkXNoPath:
                st.error("No existe ruta entre los nodos seleccionados.")

        elif "Ford-Fulkerson" in algoritmo:
            fuente = st.selectbox("Nodo fuente (S)", nodes)
            sumidero = st.selectbox("Nodo sumidero (T)", nodes, index=len(nodes) - 1)

            flow_val, flow_edges_map, iteraciones = ford_fulkerson_iteraciones(edges, fuente, sumidero)

            cap_map = {}
            for u, v, w in edges:
                cap_map[(u, v)] = cap_map.get((u, v), 0.0) + float(w)

            used_edges = [e for e, f_amt in flow_edges_map.items() if f_amt > 0]
            custom_lbls = {
                (u, v): f"{flow_edges_map.get((u, v), 0.0):g}/{cap:g}"
                for (u, v), cap in cap_map.items()
            }

            with col_g1:
                st.pyplot(dibujar_grafo(edges, directed=True, highlight_edges=used_edges, edge_labels_custom=custom_lbls))
            with col_g2:
                st.metric("Flujo máximo", f"{flow_val:,.4f}")
                st.metric("Iteraciones realizadas", len(iteraciones))
                st.caption("Etiquetas en formato: flujo enviado / capacidad")

            st.markdown("### Iteraciones (caminos aumentantes)")
            if not iteraciones:
                st.info("No hay caminos aumentantes disponibles desde la fuente hacia el sumidero.")
            else:
                tabla_iter = [
                    {
                        "Iteración": it["iteracion"],
                        "Camino aumentante": it["camino"],
                        "Flujo enviado (Δ)": it["incremento"],
                        "Flujo acumulado": it["flujo_acumulado"],
                    }
                    for it in iteraciones
                ]
                st.dataframe(tabla_iter, use_container_width=True, hide_index=True)

                num_it = st.selectbox(
                    "Ver camino resaltado de la iteración:",
                    options=[it["iteracion"] for it in iteraciones],
                    format_func=lambda x: f"Iteración {x}",
                )
                it_sel = next(it for it in iteraciones if it["iteracion"] == num_it)
                st.caption(f"Camino: **{it_sel['camino']}** | Incremento: **{it_sel['incremento']}** | Acumulado: **{it_sel['flujo_acumulado']}**")
                st.pyplot(dibujar_grafo(edges, directed=True, highlight_edges=it_sel["aristas"], edge_labels_custom=custom_lbls))

elif seccion == "CPM / PERT":
    st.title("CPM / PERT")
    st.caption("Cálculo de tiempos tempranos (ES, EF), tardíos (LS, LF), holguras, ruta crítica y estimaciones PERT.")

    modo_cpm = st.radio("Tipo de estimación de tiempos", ["CPM (Duración determinística)", "PERT (3 tiempos: Optimista, Más probable, Pesimista)"], horizontal=True)
    es_pert = modo_cpm.startswith("PERT")

    if not es_pert:
        ejemplo_cpm = (
            "A, Diseño inicial, 4, -\n"
            "B, Compra de materiales, 6, A\n"
            "C, Preparación de terreno, 5, A\n"
            "D, Construcción base, 7, B;C\n"
            "E, Instalación eléctrica, 3, B\n"
            "F, Acabados finales, 4, D;E"
        )
        st.caption("Formato por línea: `Actividad, Descripción, Duración, Precedencias (separadas por ; o - si no tiene)`")
        raw_act = st.text_area("Actividades CPM", value=ejemplo_cpm, height=170)
    else:
        ejemplo_pert = (
            "A, Diseño inicial, 2, 4, 6, -\n"
            "B, Compra de materiales, 4, 6, 11, A\n"
            "C, Preparación de terreno, 3, 5, 7, A\n"
            "D, Construcción base, 5, 7, 12, B;C\n"
            "E, Instalación eléctrica, 2, 3, 4, B\n"
            "F, Acabados finales, 3, 4, 8, D;E"
        )
        st.caption("Formato por línea: `Actividad, Descripción, t_optimista (a), t_probable (m), t_pesimista (b), Precedencias`")
        raw_act = st.text_area("Actividades PERT", value=ejemplo_pert, height=170)

    if st.button("Calcular Ruta Crítica (CPM / PERT)", type="primary"):
        try:
            activities = []
            for line in raw_act.strip().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",")]
                if not es_pert:
                    if len(parts) < 4:
                        raise ValueError(f"Línea incompleta: '{line}'. Se esperan 4 campos.")
                    aid, desc, dur, preds_str = parts[0], parts[1], float(parts[2]), parts[3]
                    var = 0.0
                else:
                    if len(parts) < 6:
                        raise ValueError(f"Línea incompleta: '{line}'. Se esperan 6 campos.")
                    aid, desc = parts[0], parts[1]
                    a, m, b = float(parts[2]), float(parts[3]), float(parts[4])
                    dur = (a + 4.0 * m + b) / 6.0
                    var = ((b - a) / 6.0) ** 2
                    preds_str = parts[5]

                preds = [p.strip() for p in preds_str.replace(" ", ";").split(";") if p.strip() and p.strip() != "-"]
                activities.append({"id": aid, "desc": desc, "dur": dur, "var": var, "preds": preds})

            if not activities:
                st.warning("Ingresa al menos una actividad.")
            else:
                res_cpm = resolver_cpm_pert(activities)
                m1, m2, m3 = st.columns(3)
                m1.markdown(f'<div class="metric-box"><small>Duración del proyecto</small><h3>{res_cpm["duration"]:.2f}</h3></div>', unsafe_allow_html=True)
                m2.markdown(f'<div class="metric-box"><small>Ruta crítica</small><h3>{" → ".join(res_cpm["critical_activities"])}</h3></div>', unsafe_allow_html=True)
                if es_pert:
                    m3.markdown(f'<div class="metric-box"><small>Desviación estándar (σ)</small><h3>{res_cpm["critical_std"]:.3f}</h3></div>', unsafe_allow_html=True)
                else:
                    m3.markdown(f'<div class="metric-box"><small>Actividades críticas</small><h3>{len(res_cpm["critical_activities"])} / {len(activities)}</h3></div>', unsafe_allow_html=True)

                st.markdown("")
                st.pyplot(dibujar_red_cpm(res_cpm))

                tabla_cpm = []
                for aid in res_cpm["order"]:
                    n = res_cpm["nodes"][aid]
                    row = {
                        "Act.": n["id"],
                        "Descripción": n["desc"],
                        "Duración (te)": round(n["dur"], 3),
                        "ES": round(n["es"], 3),
                        "EF": round(n["ef"], 3),
                        "LS": round(n["ls"], 3),
                        "LF": round(n["lf"], 3),
                        "Holgura": round(n["slack"], 3),
                        "¿Crítica?": "SÍ" if n["critical"] else "No",
                    }
                    if es_pert:
                        row["Varianza (σ²)"] = round(n["var"], 4)
                    tabla_cpm.append(row)

                st.dataframe(tabla_cpm, use_container_width=True, hide_index=True)

        except Exception as exc:
            st.error(f"Error al procesar el proyecto: {exc}")