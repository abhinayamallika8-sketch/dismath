import base64
import os
from itertools import islice

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="Graph Theory in Recommendation Systems", page_icon="🧭", layout="wide")

TEAL, DEEP, AMBER, CORAL, SAND = "#0F766E", "#134E4A", "#F59E0B", "#E4572E", "#FAF7F2"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
html, body, [class*="css"] {{font-family:'Plus Jakarta Sans',sans-serif;}}
h1,h2,h3 {{color:{DEEP}; font-weight:800;}}
.hero {{background:linear-gradient(120deg,{DEEP} 0%,{TEAL} 60%,#2DA59A 100%); color:white;
        border-radius:22px; padding:34px 38px; margin-bottom:22px;
        box-shadow:0 10px 30px rgba(15,118,110,.25);}}
.hero h1 {{color:white; margin:0 0 6px 0; font-size:2.1rem;}}
.hero p {{margin:0; opacity:.9; font-size:1.02rem;}}
.pill {{display:inline-block; background:rgba(255,255,255,.18); border-radius:999px;
        padding:3px 12px; font-size:.8rem; margin:12px 6px 0 0;}}
.card {{background:white; border-radius:18px; padding:22px; border:1px solid #E5E7EB;
        box-shadow:0 4px 14px rgba(0,0,0,.05); height:100%;}}
.card h4 {{margin:10px 0 2px 0; color:{DEEP};}}
.badge {{display:inline-block; background:#FEF3C7; color:#92400E; border-radius:8px;
         padding:2px 10px; font-size:.78rem; font-weight:600;}}
.avatar {{width:92px; height:92px; border-radius:50%; background:linear-gradient(135deg,{TEAL},{AMBER});
          color:white; display:flex; align-items:center; justify-content:center; font-size:30px; font-weight:800;}}
.step {{border-left:4px solid {AMBER}; padding:4px 0 4px 14px; margin:8px 0;}}
[data-testid="stMetric"] {{background:white; border:1px solid #E5E7EB; border-radius:14px; padding:12px 16px;}}
.stTabs [data-baseweb="tab"] {{font-weight:600;}}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# DATA (coordinates and road distances are approximate)
# =====================================================================
# name: (latitude, longitude, code, interests)
CITIES = {
    "Serang":      (-6.120, 106.150, "SRG", ["History", "Beach"]),
    "Jakarta":     (-6.200, 106.817, "JKT", ["History", "Shopping", "Culinary"]),
    "Bogor":       (-6.595, 106.806, "BGR", ["Nature", "Culinary"]),
    "Bandung":     (-6.917, 107.619, "BDG", ["Nature", "Shopping", "Culinary"]),
    "Cirebon":     (-6.732, 108.552, "CBN", ["History", "Culinary"]),
    "Tasikmalaya": (-7.327, 108.220, "TSM", ["Nature"]),
    "Tegal":       (-6.869, 109.140, "TGL", ["Culinary", "Beach"]),
    "Purwokerto":  (-7.421, 109.234, "PWT", ["Nature", "Culinary"]),
    "Semarang":    (-6.967, 110.420, "SMG", ["History", "Culinary"]),
    "Yogyakarta":  (-7.796, 110.369, "YOG", ["History", "Beach", "Culinary"]),
    "Solo":        (-7.575, 110.824, "SLO", ["History", "Shopping", "Culinary"]),
    "Madiun":      (-7.630, 111.523, "MDN", ["Culinary"]),
    "Kediri":      (-7.848, 112.018, "KDR", ["History", "Nature"]),
    "Surabaya":    (-7.258, 112.752, "SBY", ["History", "Shopping", "Culinary"]),
    "Malang":      (-7.966, 112.633, "MLG", ["Nature", "Culinary"]),
    "Probolinggo": (-7.754, 113.216, "PBL", ["Nature"]),
    "Jember":      (-8.172, 113.700, "JBR", ["Nature", "Beach"]),
    "Banyuwangi":  (-8.219, 114.369, "BWI", ["Nature", "Beach"]),
}

ROADS = [
    ("Serang", "Jakarta", 85), ("Serang", "Bogor", 125),
    ("Jakarta", "Bogor", 60), ("Jakarta", "Bandung", 150), ("Jakarta", "Cirebon", 220),
    ("Bogor", "Bandung", 125),
    ("Bandung", "Cirebon", 130), ("Bandung", "Tasikmalaya", 115),
    ("Cirebon", "Tegal", 75), ("Cirebon", "Purwokerto", 140),
    ("Tasikmalaya", "Purwokerto", 150),
    ("Tegal", "Semarang", 165), ("Tegal", "Purwokerto", 110),
    ("Purwokerto", "Yogyakarta", 170), ("Purwokerto", "Semarang", 210),
    ("Semarang", "Yogyakarta", 130), ("Semarang", "Solo", 100), ("Semarang", "Surabaya", 350),
    ("Yogyakarta", "Solo", 65),
    ("Solo", "Madiun", 110),
    ("Madiun", "Surabaya", 170), ("Madiun", "Kediri", 85),
    ("Kediri", "Surabaya", 125), ("Kediri", "Malang", 100),
    ("Surabaya", "Malang", 95), ("Surabaya", "Probolinggo", 100),
    ("Malang", "Probolinggo", 95),
    ("Probolinggo", "Jember", 100), ("Probolinggo", "Banyuwangi", 190),
    ("Jember", "Banyuwangi", 105),
]

# Edit roles/tasks here. Photos: put files in /photos named by first name (abhinaya.jpg, evan.jpg, dewa.png)
TEAM = [
    {"name": "Abhinaya Mallika", "id": "021202600028", "role": "Project Coordinator & Content",
     "tasks": ["Coordinated the work plan and member responsibilities.",
               "Wrote the explanations of graph theory concepts and the conclusion.",
               "Reviewed the final result against the project requirements."]},
    {"name": "Evan Ali Ryan Kamil", "id": "021202600009", "role": "Python Developer",
     "tasks": ["Built the route finder and recommendation logic.",
               "Implemented the bipartite graph and GNN demo.",
               "Debugged and refined the program."]},
    {"name": "I Dewa Bagus Uttara Dananjaya", "id": "021202600011", "role": "Design, Testing & Documentation",
     "tasks": ["Designed the layout and visual style of the web app.",
               "Tested every page and checked the output.",
               "Prepared the repository, README and deployment."]},
]

ROUTE_COLORS = [[245, 158, 11], [228, 87, 46], [124, 58, 237], [37, 99, 235], [16, 185, 129]]

# =====================================================================
# GRAPH FUNCTIONS
# =====================================================================
@st.cache_resource
def build_graph():
    G = nx.Graph()
    G.add_nodes_from(CITIES)
    G.add_weighted_edges_from(ROADS)
    return G


def path_length(G, path):
    return sum(G[a][b]["weight"] for a, b in zip(path, path[1:]))


def find_routes(G, start, end, k, via=None):
    """k shortest simple paths (Yen's algorithm), optionally forced through a city."""
    paths = nx.shortest_simple_paths(G, start, end, weight="weight")
    if via:
        paths = (p for p in paths if via in p)
    return list(islice(paths, k))


def travel_time(km, speed):
    m = round(km / speed * 60)
    return f"{m // 60} h {m % 60:02d} min"


def recommend(G, start, interests, method, k):
    dist, paths = nx.single_source_dijkstra(G, start, weight="weight")
    rank = None
    if method == "Personalized PageRank":
        H = G.copy()
        for _, _, d in H.edges(data=True):
            d["closeness"] = 1 / d["weight"]        # shorter road = stronger link
        rank = nx.pagerank(H, alpha=0.85, weight="closeness",
                           personalization={n: 1 if n == start else 0 for n in H})
    rows = []
    for city, info in CITIES.items():
        matched = sorted(set(interests) & set(info[3]))
        if city == start or (interests and not matched):
            continue
        match = len(matched) / len(interests) if interests else 1
        score = rank[city] * match if rank else match / (dist[city] / 100)
        rows.append({"City": city, "Matching interests": ", ".join(matched) or "-",
                     "Distance (km)": dist[city], "Shortest route": " → ".join(paths[city]),
                     "Score": round(score, 4)})
    return sorted(rows, key=lambda r: r["Score"], reverse=True)[:k]


# =====================================================================
# VISUAL HELPERS
# =====================================================================
def hero(title, subtitle, pills=()):
    chips = "".join(f"<span class='pill'>{p}</span>" for p in pills)
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p>{chips}</div>", unsafe_allow_html=True)


def route_map(routes, highlight=(), tilt=True):
    """routes: list of (path, rgb). First route is the main one."""
    lonlat = lambda c: [CITIES[c][1], CITIES[c][0]]
    main = routes[0][0] if routes else []
    km = {(a, b): d for a, b, d in ROADS}
    km.update({(b, a): d for a, b, d in ROADS})
    layers = [
        pdk.Layer("LineLayer", pd.DataFrame([{"s": lonlat(a), "t": lonlat(b), "name": f"{a} – {b}: {d} km"}
                                             for a, b, d in ROADS]),
                  get_source_position="s", get_target_position="t", get_color=[100, 116, 139, 110],
                  get_width=2, width_min_pixels=2, pickable=True)]
    for i, (p, col) in reversed(list(enumerate(routes))):
        layers.append(pdk.Layer("PathLayer", pd.DataFrame([{"path": [lonlat(c) for c in p], "name": f"Route {i + 1}"}]),
                                get_path="path", get_color=col, get_width=9 if i == 0 else 4,
                                width_min_pixels=6 if i == 0 else 3, pickable=True))
    cities = pd.DataFrame([{"name": c, "pos": lonlat(c),
                            "color": [228, 87, 46] if (c in main or c in highlight) else [15, 118, 110]}
                           for c in CITIES])
    layers.append(pdk.Layer("ScatterplotLayer", cities, get_position="pos", get_fill_color="color",
                            get_radius=9000, radius_min_pixels=6, pickable=True))
    layers.append(pdk.Layer("TextLayer", cities, get_position="pos", get_text="name", get_size=13,
                            get_color=[19, 78, 74], get_pixel_offset=[0, 16], font_weight=700))
    if main:
        labels = pd.DataFrame([{"pos": [(CITIES[a][1] + CITIES[b][1]) / 2, (CITIES[a][0] + CITIES[b][0]) / 2],
                                "text": f"{km[(a, b)]} km"} for a, b in zip(main, main[1:])])
        layers.append(pdk.Layer("TextLayer", labels, get_position="pos", get_text="text", get_size=12,
                                get_color=[146, 64, 14], background=True,
                                get_background_color=[254, 243, 199, 230]))
    view = pdk.ViewState(latitude=-7.5, longitude=110.2, zoom=5.4, pitch=50 if tilt else 0, bearing=0)
    style = getattr(getattr(pdk, "map_styles", None), "CARTO_LIGHT", None)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, map_style=style,
                             tooltip={"text": "{name}"}), height=560)
    st.caption("Drag to pan, scroll to zoom, hold Ctrl (or right-click) and drag to rotate. "
               "Lines show graph connections, not the exact shape of the roads.")


def network_figure(G, route=()):
    route_edges = {frozenset(e) for e in zip(route, route[1:])}
    fig = go.Figure()
    for a, b, d in G.edges(data=True):
        on = frozenset((a, b)) in route_edges
        x = [CITIES[a][1], CITIES[b][1]]
        y = [CITIES[a][0], CITIES[b][0]]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=CORAL if on else "#B6C6CE", width=5 if on else 1.5)))
        fig.add_annotation(x=sum(x) / 2, y=sum(y) / 2, text=str(d["weight"]), showarrow=False,
                           font=dict(size=10, color="#92400E" if on else "#64748B"),
                           bgcolor="white", borderpad=1)
    fig.add_trace(go.Scatter(
        x=[CITIES[c][1] for c in G], y=[CITIES[c][0] for c in G], mode="markers+text",
        text=[CITIES[c][2] for c in G], textfont=dict(color="white", size=10), customdata=list(G),
        hovertemplate="%{customdata}<extra></extra>", showlegend=False,
        marker=dict(size=30, color=[CORAL if c in route else TEAL for c in G],
                    line=dict(color="white", width=2))))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    return fig


POS4 = {"A": (0, 1), "B": (2, 1), "C": (2, -0.4), "D": (0, -0.4)}


def small_graph(edges, loops=()):
    fig = go.Figure()
    t = np.linspace(0, 1, 30)
    for a, b, bend in edges:
        (x1, y1), (x2, y2) = POS4[a], POS4[b]
        cx, cy = (x1 + x2) / 2 - (y2 - y1) * bend, (y1 + y2) / 2 + (x2 - x1) * bend
        fig.add_trace(go.Scatter(x=(1 - t) ** 2 * x1 + 2 * t * (1 - t) * cx + t ** 2 * x2,
                                 y=(1 - t) ** 2 * y1 + 2 * t * (1 - t) * cy + t ** 2 * y2,
                                 mode="lines", line=dict(color=TEAL, width=3), hoverinfo="skip"))
    th = np.linspace(0, 2 * np.pi, 40)
    for v in loops:
        x, y = POS4[v]
        up = 1 if y > 0 else -1
        fig.add_trace(go.Scatter(x=x + 0.27 * np.cos(th), y=y + 0.27 * up + 0.27 * np.sin(th),
                                 mode="lines", line=dict(color=AMBER, width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[p[0] for p in POS4.values()], y=[p[1] for p in POS4.values()],
                             mode="markers+text", text=list(POS4), textfont=dict(color="white", size=15),
                             marker=dict(size=44, color=DEEP), hoverinfo="skip"))
    fig.update_layout(showlegend=False, height=330, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-0.8, 2.8]),
                      yaxis=dict(visible=False, range=[-1.3, 1.9], scaleanchor="x"))
    return fig


# =====================================================================
# SHARED DATA FOR BIPARTITE + GNN PAGES
# =====================================================================
LIKES = {"Andi": ["Action", "Comedy"], "Budi": ["Comedy", "Romance"],
         "Citra": ["Romance", "Animation"], "Dewi": ["Action", "Horror"]}
GENRES = ["Action", "Comedy", "Romance", "Animation", "Horror"]
MOVIES = {"Action": "Movie A", "Comedy": "Movie B", "Romance": "Movie C",
          "Animation": "Movie D", "Horror": "Movie E"}
# genre features: (Excitement, Emotion, Humor)
GENRE_F = {"Action": (0.90, 0.30, 0.20), "Comedy": (0.30, 0.40, 0.95), "Romance": (0.20, 0.95, 0.40),
           "Animation": (0.50, 0.55, 0.80), "Horror": (0.95, 0.20, 0.05)}
USER_F = {"Andi": (0.52, 0.48, 0.50), "Budi": (0.48, 0.52, 0.50),
          "Citra": (0.50, 0.50, 0.52), "Dewi": (0.50, 0.50, 0.48)}


def bipartite_graph():
    B = nx.Graph()
    B.add_nodes_from(LIKES, bipartite=0)
    B.add_nodes_from(GENRES, bipartite=1)
    B.add_edges_from((u, g) for u, gs in LIKES.items() for g in gs)
    return B


# =====================================================================
# PAGES
# =====================================================================
G = build_graph()
names = list(CITIES)

with st.sidebar:
    st.markdown("## 🧭 Graph Atlas")
    st.caption("Discrete Mathematics · Final Project")
    page = st.radio("Navigate", ["Team", "Route Finder", "Recommendation", "Graph Theory",
                                 "Bipartite Graph", "GNN", "Conclusion"], label_visibility="collapsed")
    st.divider()
    st.caption("Case study: Java Island · 18 cities · 30 roads")

if page == "Team":
    hero("Graph Theory in Recommendation Systems",
         "How vertices, edges and weights help us find routes and suggest destinations.",
         ["Dijkstra", "Yen's k-shortest paths", "PageRank", "Bipartite graph", "GNN"])
    st.subheader("Meet the team")
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    photos = [os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs
              if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    cols = st.columns(len(TEAM))
    for col, m in zip(cols, TEAM):
        first = m["name"].split()[0].lower()
        initials = "".join(w[0] for w in m["name"].split()[:2]).upper()
        pic = f"<div class='avatar'>{initials}</div>"
        match = next((p for p in photos if os.path.basename(p).lower().startswith(first)), None)
        if match:
            ext = match.lower().rsplit(".", 1)[1]
            with open(match, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode()
            pic = (f"<img src='data:image/{'jpeg' if ext == 'jpg' else ext};base64,{b64}' "
                   f"style='width:92px;height:92px;border-radius:50%;object-fit:cover'>")
        tasks = "".join(f"<li>{t}</li>" for t in m["tasks"])
        col.markdown(f"<div class='card'>{pic}<h4>{m['name']}</h4><span class='badge'>{m['role']}</span>"
                     f"<p style='color:#6B7280;font-size:.85rem;margin:8px 0'>Student ID {m['id']}</p>"
                     f"<ul style='padding-left:18px;font-size:.9rem'>{tasks}</ul></div>", unsafe_allow_html=True)

elif page == "Route Finder":
    hero("Route Finder", "Compare the shortest routes between two cities on Java Island.", ["Dijkstra", "Yen's algorithm"])
    c1, c2, c3 = st.columns(3)
    start = c1.selectbox("From", names, index=names.index("Surabaya"))
    end = c2.selectbox("To", names, index=names.index("Bandung"))
    via = c3.selectbox("Pass through (optional)", ["Any"] + [n for n in names if n not in (start, end)])
    c4, c5, c6 = st.columns([2, 2, 1])
    k = c4.slider("Routes to compare", 1, 5, 3)
    speed = c5.slider("Average speed (km/h)", 30, 100, 60)
    tilt = c6.toggle("3D tilt", value=True)

    if start == end:
        st.warning("Please choose two different cities.")
        st.stop()
    paths = find_routes(G, start, end, k, None if via == "Any" else via)
    if not paths:
        st.warning("No route found.")
        st.stop()
    lengths = [path_length(G, p) for p in paths]
    labels = [f"Route {i + 1}" for i in range(len(paths))]

    m1, m2, m3 = st.columns(3)
    m1.metric("Shortest distance", f"{lengths[0]} km")
    m2.metric("Estimated time", travel_time(lengths[0], speed))
    m3.metric("Stops in between", len(paths[0]) - 2)
    st.success(" → ".join(paths[0]))

    chosen = st.radio("Highlight on map", labels, horizontal=True)
    order = [labels.index(chosen)] + [i for i in range(len(paths)) if labels[i] != chosen]
    show_all = st.toggle("Show all routes on the map", value=True)
    tab_map, tab_table, tab_steps = st.tabs(["🗺️ Map", "📊 Comparison", "👣 Step by step"])
    with tab_map:
        route_map([(paths[i], ROUTE_COLORS[i]) for i in (order if show_all else order[:1])], tilt=tilt)
        st.markdown(" ".join(
            f"<span style='color:rgb{tuple(ROUTE_COLORS[i])};font-size:20px'>●</span> {labels[i]}&emsp;"
            for i in range(len(paths))), unsafe_allow_html=True)
    with tab_table:
        table = pd.DataFrame({"Route": labels, "Path": [" → ".join(p) for p in paths],
                              "Stops in between": [len(p) - 2 for p in paths], "Distance (km)": lengths,
                              "Extra vs shortest (km)": [d - lengths[0] for d in lengths],
                              "Estimated time": [travel_time(d, speed) for d in lengths]})
        st.dataframe(table, hide_index=True)
        fig = go.Figure(go.Bar(x=labels, y=lengths, marker_color=[AMBER if l == chosen else TEAL for l in labels],
                               text=[f"{d} km" for d in lengths], textposition="outside"))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Distance (km)",
                          plot_bgcolor="white")
        st.plotly_chart(fig)
    with tab_steps:
        p, total = paths[labels.index(chosen)], 0
        for n, (a, b) in enumerate(zip(p, p[1:]), 1):
            total += G[a][b]["weight"]
            st.markdown(f"<div class='step'><b>{n}. {a} → {b}</b> · {G[a][b]['weight']} km "
                        f"<span style='color:#6B7280'>(total {total} km)</span></div>", unsafe_allow_html=True)
        st.caption("Distances are approximate. Time ignores traffic, tolls and rest stops.")

elif page == "Recommendation":
    hero("Destination Recommendation", "Tell us where you are and what you enjoy. The graph does the rest.",
         ["Nearest (Dijkstra)", "Personalized PageRank"])
    c1, c2 = st.columns(2)
    start = c1.selectbox("I am in", names, index=names.index("Surabaya"))
    interests = c2.multiselect("I like", sorted({t for v in CITIES.values() for t in v[3]}), default=["Nature"])
    c3, c4 = st.columns([2, 1])
    method = c3.radio("Method", ["Nearest (Dijkstra)", "Personalized PageRank"], horizontal=True)
    k = c4.slider("Recommendations", 1, 8, 3)
    rows = recommend(G, start, interests, method, k)
    if not rows:
        st.info("No city matches. Try other interests.")
        st.stop()
    st.success(f"⭐ Top pick: **{rows[0]['City']}** · {rows[0]['Distance (km)']} km away")
    best = nx.dijkstra_path(G, start, rows[0]["City"], weight="weight")
    route_map([(best, ROUTE_COLORS[0])], highlight=[r["City"] for r in rows])
    df = pd.DataFrame(rows)
    left, right = st.columns([3, 2])
    left.dataframe(df, hide_index=True)
    fig = go.Figure(go.Bar(x=df["Score"], y=df["City"], orientation="h", marker_color=TEAL))
    fig.update_layout(height=60 + 42 * len(df), margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="white",
                      yaxis=dict(autorange="reversed"), xaxis_title="Score")
    right.plotly_chart(fig)
    st.caption("Nearest: score = interest match ÷ (distance / 100 km). "
               "PageRank: score = personalized PageRank from the start city × interest match.")

elif page == "Graph Theory":
    hero("Graph Theory Basics", "The weighted graph behind our route finder, and the main types of graphs.",
         ["Weighted", "Undirected", "Simple graph"])
    c1, c2 = st.columns(2)
    start = c1.selectbox("From", names, index=names.index("Surabaya"))
    end = c2.selectbox("To", names, index=names.index("Bandung"))
    path = nx.dijkstra_path(G, start, end, weight="weight")
    st.write(f"**Shortest path:** {' → '.join(path)} ({path_length(G, path)} km)")
    st.plotly_chart(network_figure(G, path))
    st.caption("  ·  ".join(f"{v[2]} = {c}" for c, v in CITIES.items()))

    st.subheader("Types of graphs")
    square = [("A", "B", 0), ("B", "C", 0), ("C", "D", 0), ("D", "A", 0), ("A", "C", 0)]
    double = [("A", "B", 0.3), ("A", "B", -0.3), ("B", "C", 0), ("C", "D", 0.3), ("C", "D", -0.3), ("D", "A", 0)]
    t1, t2, t3 = st.tabs(["Simple graph", "Multigraph", "Pseudograph"])
    with t1:
        a, b = st.columns(2)
        a.plotly_chart(small_graph(square))
        b.markdown("A **simple graph** has **no loops** and **no multiple edges**: at most one edge between two "
                   "different vertices.\n\nDegrees: deg(A)=3, deg(B)=2, deg(C)=3, deg(D)=2.")
        b.info("Our Java city graph is simple, weighted (km) and undirected.")
    with t2:
        a, b = st.columns(2)
        a.plotly_chart(small_graph(double))
        b.markdown("A **multigraph** allows **multiple edges** between the same pair of vertices, but **no loops**. "
                   "Here A–B and C–D each have two edges.\n\nDegrees: all four vertices have degree 3.\n\n"
                   "Example: two different roads connecting the same two cities.")
    with t3:
        a, b = st.columns(2)
        a.plotly_chart(small_graph(double, loops=["A", "C"]))
        b.markdown("A **pseudograph** allows **loops** and **multiple edges**. A loop adds **2** to the degree.\n\n"
                   "Degrees: deg(A)=5, deg(B)=3, deg(C)=5, deg(D)=3.\n\n"
                   "Example: a round-trip tour that starts and ends in the same city.")
    st.dataframe(pd.DataFrame({"Type": ["Simple graph", "Multigraph", "Pseudograph"],
                               "Multiple edges": ["No", "Yes", "Yes"], "Loops": ["No", "No", "Yes"]}),
                 hide_index=True)
    st.latex(r"\text{Handshaking theorem: } \sum_{v\in V}\deg(v)=2|E|")

elif page == "Bipartite Graph":
    hero("Bipartite Graph", "Users on one side, movie genres on the other. Edges mean “likes”.",
         ["Set U: users", "Set V: genres"])
    user = st.selectbox("Choose a user", list(LIKES))
    B = bipartite_graph()
    pos = {u: (0, 3.6 - i * 1.2) for i, u in enumerate(LIKES)}
    pos.update({g: (3, 4 - i * 1.1) for i, g in enumerate(GENRES)})
    fig = go.Figure()
    for a, b in B.edges():
        mine = user in (a, b)
        fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                 hoverinfo="skip", line=dict(color=CORAL if mine else "#B6C6CE",
                                                              width=5 if mine else 1.8)))
    for grp, color, side in ((list(LIKES), DEEP, "middle left"), (GENRES, AMBER, "middle right")):
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in grp], y=[pos[n][1] for n in grp], mode="markers+text",
                                 text=grp, textposition=side, textfont=dict(size=14),
                                 marker=dict(size=26, color=color, line=dict(color="white", width=2))))
    fig.update_layout(showlegend=False, height=440, margin=dict(l=40, r=40, t=10, b=0), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-1.2, 4.2]), yaxis=dict(visible=False))
    st.plotly_chart(fig)
    st.write("A **bipartite graph** splits its vertices into two disjoint sets, U and V, so that every edge joins "
             "a vertex in U to a vertex in V and no edge stays inside one set.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Vertices", B.number_of_nodes())
    m2.metric("Edges", B.number_of_edges())
    m3.metric(f"Degree of {user}", B.degree(user))
    m4.metric("Bipartite?", "Yes" if nx.is_bipartite(B) else "No")

    st.subheader("Adjacency matrix (users × genres)")
    st.dataframe(pd.DataFrame([[int(B.has_edge(u, g)) for g in GENRES] for u in LIKES],
                              index=list(LIKES), columns=GENRES))
    st.subheader(f"Recommendation for {user}")
    st.success("Matches your genres: " + ", ".join(f"{MOVIES[g]} ({g})" for g in LIKES[user]))
    st.write("**Discover something new** along the path: user → shared genre → similar user → new genre")
    for other in LIKES:
        for shared in sorted(set(LIKES[user]) & set(LIKES[other])) if other != user else []:
            for new in sorted(set(LIKES[other]) - set(LIKES[user])):
                st.markdown(f"<div class='step'>{user} → {shared} → {other} → {new}: try <b>{MOVIES[new]}</b></div>",
                            unsafe_allow_html=True)
    st.caption("Users, likes and movie names are made-up examples.")

elif page == "GNN":
    hero("Graph Neural Network (GNN)", "Learning from nodes and the connections between them.",
         ["Message passing", "Embeddings", "3D demo"])
    st.subheader("What is a GNN?")
    st.write("A Graph Neural Network is a machine learning model built to learn from data shaped like a graph. "
             "Instead of looking at each data point on its own, a GNN also uses the relationships between "
             "objects. **Nodes** are the objects, **edges** are the relationships, and the model finds "
             "patterns that are invisible when each object is viewed alone.")
    st.subheader("How does it work?")
    st.write("A GNN uses **message passing**: nodes exchange information with their neighbours, in three stages.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("<div class='card'><h4>1. Information gathering</h4>Every node starts with its own "
                "<b>features</b>.</div>", unsafe_allow_html=True)
    c2.markdown("<div class='card'><h4>2. Message passing</h4>Each node receives the features of its "
                "neighbours and combines them with its own.</div>", unsafe_allow_html=True)
    c3.markdown("<div class='card'><h4>3. Information updating</h4>The node updates its representation "
                "(embedding) using what it collected.</div>", unsafe_allow_html=True)
    st.write("")
    st.latex(r"h_v^{(k+1)}=\frac{1}{|N(v)|+1}\Big(h_v^{(k)}+\sum_{u\in N(v)}h_u^{(k)}\Big)")
    st.caption("Simplest rule: each node becomes the average of itself and its neighbours. Real GNNs also "
               "multiply by learned weight matrices and apply a non-linear function.")
    st.subheader("Why does it matter?")
    st.write("GNNs shine when relationships matter as much as the data itself. In a recommender, a GNN can learn "
             "from user–genre links which users are similar and suggest content they have not seen yet. "
             "Other uses: social networks, traffic and road networks, molecules in healthcare, and fraud "
             "detection in financial transactions.")

    st.subheader("3D demo: message passing on the bipartite graph")
    nodes = list(LIKES) + list(GENRE_F)
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for u, gs in LIKES.items():
        for g in gs:
            A[idx[u], idx[g]] = A[idx[g], idx[u]] = 1
    A_hat = A + np.eye(len(nodes))
    P = A_hat / A_hat.sum(axis=1, keepdims=True)
    H = [np.array([USER_F.get(n) or GENRE_F[n] for n in nodes], dtype=float)]
    for _ in range(3):
        H.append(P @ H[-1])

    c1, c2 = st.columns(2)
    user = c1.selectbox("Choose a user", list(LIKES), key="gnn_user")
    rounds = c2.slider("Message passing rounds (k)", 0, 3, 2)
    Hk = H[rounds]
    fig = go.Figure()
    ex, ey, ez = [], [], []
    for u, gs in LIKES.items():
        for g in gs:
            for pt in (u, g):
                ex.append(Hk[idx[pt]][0]); ey.append(Hk[idx[pt]][1]); ez.append(Hk[idx[pt]][2])
            ex.append(None); ey.append(None); ez.append(None)
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(color="#B6C6CE", width=4), hoverinfo="skip"))
    for n in nodes:                                   # dotted trail from k=0 to current round
        tr = np.array([H[t][idx[n]] for t in range(rounds + 1)])
        fig.add_trace(go.Scatter3d(x=tr[:, 0], y=tr[:, 1], z=tr[:, 2], mode="lines",
                                   line=dict(color="#CBD5E1", width=2, dash="dot"), hoverinfo="skip"))
    for grp, color, size in (([u for u in LIKES if u != user], DEEP, 8), (list(GENRE_F), AMBER, 8), ([user], CORAL, 12)):
        fig.add_trace(go.Scatter3d(
            x=[Hk[idx[n]][0] for n in grp], y=[Hk[idx[n]][1] for n in grp], z=[Hk[idx[n]][2] for n in grp],
            mode="markers+text", text=grp, textposition="top center",
            marker=dict(size=size, color=color, line=dict(color="white", width=2)),
            hovertemplate="%{text}<br>Excitement %{x:.2f}<br>Emotion %{y:.2f}<br>Humor %{z:.2f}<extra></extra>"))
    ax = lambda t: dict(title=t, range=[0, 1], backgroundcolor="#F3F7F6", gridcolor="#D5E2DF", showbackground=True)
    fig.update_layout(showlegend=False, height=560, margin=dict(l=0, r=0, t=0, b=0),
                      scene=dict(xaxis=ax("Excitement"), yaxis=ax("Emotion"), zaxis=ax("Humor"),
                                 camera=dict(eye=dict(x=1.5, y=1.5, z=0.9))))
    st.plotly_chart(fig)
    st.caption("Drag to rotate. Dark teal = users, amber = genres, orange = chosen user. At k = 0 all users sit near "
               "the neutral centre; each round moves them toward the genres they like. After too many rounds all "
               "nodes look alike (over-smoothing), which is why real GNNs use only a few layers.")

    st.subheader(f"Step by step for {user}")
    nb = [n for n in nodes if A[idx[user], idx[n]] == 1]
    st.markdown(f"<div class='step'><b>1. Gathering:</b> {user} starts with (Excitement, Emotion, Humor) = "
                f"{tuple(H[0][idx[user]].round(2))}</div>"
                f"<div class='step'><b>2. Message passing:</b> messages from "
                + ", ".join(f"{n} {tuple(H[0][idx[n]].round(2))}" for n in nb) + "</div>"
                f"<div class='step'><b>3. Updating:</b> average of these {len(nb) + 1} vectors = "
                f"{tuple(H[1][idx[user]].round(2))}</div>", unsafe_allow_html=True)

    st.subheader(f"Recommendation for {user} after {rounds} round(s)")
    if rounds == 0:
        st.info("Move the slider to k ≥ 1 to see recommendations. At k = 0 users have no learned preferences yet.")
    else:
        rows = []
        for g in GENRE_F:
            if g in LIKES[user]:
                continue
            d = float(np.linalg.norm(Hk[idx[user]] - Hk[idx[g]]))
            rows.append({"Genre": g, "Suggested movie": MOVIES[g], "Distance in embedding space": round(d, 3),
                         "Similarity score": round(1 / (1 + d), 3)})
        rows.sort(key=lambda r: -r["Similarity score"])
        st.success(f"Top recommendation: {rows[0]['Suggested movie']} ({rows[0]['Genre']})")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("The genre whose embedding is closest to the user's embedding is recommended. This demo uses "
                   "fixed, made-up features and no training; it only illustrates message passing.")

else:
    hero("Conclusion", "What we learned from modelling Java Island as a graph.")
    st.write("Graph theory gives recommendation systems a simple way to describe relationships. In our route "
             "finder, cities are vertices and roads are weighted edges, so Dijkstra's algorithm finds the "
             "shortest route and Yen's algorithm compares alternatives. The same graph supports destination "
             "recommendations, either by nearest distance or by Personalized PageRank, which also accounts "
             "for how well each city is connected to the starting point.")
    st.write("We use a bipartite graph for the user and genre example because it represents two distinct sets "
             "of vertices clearly. By separating the sets, we can read the connections between them directly "
             "from the adjacency matrix and recommend new items by following paths from a user, through a "
             "shared genre and a similar user, to a genre the user has not seen.")
    st.write("A Graph Neural Network extends this idea. Through message passing, each node updates its "
             "representation using its neighbours, so users with similar tastes end up close to each other in "
             "embedding space and the closest genre can be recommended. Together, these methods show that "
             "relationships between data are often as informative as the data itself.")
