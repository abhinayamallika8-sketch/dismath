import json
import os
from itertools import islice

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Nusantara Graph Explorer", page_icon="🧭", layout="wide")

# =====================================================================
# 1. DATA  (semua waktu dan biaya adalah PERKIRAAN untuk demo)
# =====================================================================
ISLANDS = {"Sumatera": "#E76F51", "Jawa": "#2A9D8F", "Bali": "#E9C46A", "NTB": "#F4A261",
           "NTT": "#9B5DE5", "Kalimantan": "#3A86FF", "Sulawesi": "#EF476F", "Papua": "#06A77D"}
TAGS = ["Pantai", "Alam", "Budaya", "Kuliner", "Petualangan"]

# kota: (lintang, bujur, pulau, tipe wisata)
CITIES = {
    "Banda Aceh": (5.55, 95.32, "Sumatera", ["Budaya", "Pantai"]),
    "Medan": (3.60, 98.67, "Sumatera", ["Kuliner", "Budaya"]),
    "Padang": (-0.95, 100.42, "Sumatera", ["Kuliner", "Pantai"]),
    "Palembang": (-2.98, 104.78, "Sumatera", ["Kuliner", "Budaya"]),
    "Bandar Lampung": (-5.43, 105.26, "Sumatera", ["Pantai", "Alam"]),
    "Jakarta": (-6.20, 106.82, "Jawa", ["Kuliner", "Budaya"]),
    "Bandung": (-6.92, 107.62, "Jawa", ["Alam", "Kuliner"]),
    "Yogyakarta": (-7.80, 110.37, "Jawa", ["Budaya", "Kuliner"]),
    "Surabaya": (-7.26, 112.75, "Jawa", ["Kuliner", "Budaya"]),
    "Banyuwangi": (-8.22, 114.37, "Jawa", ["Alam", "Petualangan", "Pantai"]),
    "Denpasar": (-8.65, 115.22, "Bali", ["Pantai", "Kuliner", "Budaya"]),
    "Ubud": (-8.51, 115.26, "Bali", ["Budaya", "Alam"]),
    "Mataram": (-8.58, 116.12, "NTB", ["Pantai", "Petualangan"]),
    "Sumbawa Besar": (-8.49, 117.42, "NTB", ["Pantai", "Petualangan"]),
    "Labuan Bajo": (-8.50, 119.89, "NTT", ["Pantai", "Petualangan", "Alam"]),
    "Ende": (-8.84, 121.66, "NTT", ["Alam", "Budaya"]),
    "Kupang": (-10.18, 123.61, "NTT", ["Pantai", "Kuliner"]),
    "Pontianak": (-0.03, 109.34, "Kalimantan", ["Kuliner", "Budaya"]),
    "Banjarmasin": (-3.32, 114.59, "Kalimantan", ["Kuliner", "Budaya"]),
    "Balikpapan": (-1.27, 116.83, "Kalimantan", ["Pantai", "Kuliner"]),
    "Makassar": (-5.15, 119.43, "Sulawesi", ["Kuliner", "Pantai", "Budaya"]),
    "Rantepao": (-2.97, 119.90, "Sulawesi", ["Budaya", "Alam"]),
    "Palu": (-0.90, 119.87, "Sulawesi", ["Pantai", "Budaya"]),
    "Manado": (1.47, 124.84, "Sulawesi", ["Pantai", "Kuliner", "Alam"]),
    "Sorong": (-0.88, 131.26, "Papua", ["Petualangan"]),
    "Raja Ampat": (-0.57, 130.80, "Papua", ["Pantai", "Alam", "Petualangan"]),
    "Jayapura": (-2.53, 140.72, "Papua", ["Budaya", "Alam"]),
    "Wamena": (-4.09, 138.95, "Papua", ["Budaya", "Petualangan", "Alam"]),
}

# (kota A, kota B, moda, waktu jam, biaya Rp ribu). Dua kota boleh punya beberapa moda.
LINKS = [
    ("Banda Aceh", "Medan", "Darat", 11, 300), ("Banda Aceh", "Medan", "Pesawat", 1.5, 700),
    ("Medan", "Padang", "Darat", 18, 450), ("Medan", "Padang", "Pesawat", 1.5, 650),
    ("Padang", "Palembang", "Darat", 20, 500), ("Padang", "Palembang", "Pesawat", 1.5, 700),
    ("Palembang", "Bandar Lampung", "Darat", 7, 200),
    ("Bandar Lampung", "Jakarta", "Kapal", 6, 200),
    ("Palembang", "Jakarta", "Pesawat", 1.2, 650), ("Medan", "Jakarta", "Pesawat", 2.5, 1000),
    ("Padang", "Jakarta", "Pesawat", 2, 850),
    ("Jakarta", "Bandung", "Kereta", 0.7, 250), ("Jakarta", "Bandung", "Darat", 3, 100),
    ("Bandung", "Yogyakarta", "Kereta", 7, 250), ("Bandung", "Yogyakarta", "Darat", 9, 200),
    ("Jakarta", "Yogyakarta", "Pesawat", 1.3, 650), ("Jakarta", "Surabaya", "Pesawat", 1.7, 800),
    ("Yogyakarta", "Surabaya", "Kereta", 4.5, 300), ("Yogyakarta", "Surabaya", "Darat", 7, 200),
    ("Surabaya", "Banyuwangi", "Kereta", 6.5, 250), ("Surabaya", "Banyuwangi", "Darat", 7, 150),
    ("Banyuwangi", "Denpasar", "Kapal", 5, 120),
    ("Surabaya", "Denpasar", "Pesawat", 1.2, 650), ("Jakarta", "Denpasar", "Pesawat", 2, 900),
    ("Yogyakarta", "Denpasar", "Pesawat", 1.5, 700),
    ("Denpasar", "Ubud", "Darat", 1.2, 50),
    ("Denpasar", "Mataram", "Kapal", 5, 100), ("Denpasar", "Mataram", "Pesawat", 0.6, 500),
    ("Mataram", "Sumbawa Besar", "Kapal", 7, 150),
    ("Mataram", "Labuan Bajo", "Pesawat", 1.2, 800),
    ("Sumbawa Besar", "Labuan Bajo", "Kapal", 14, 300),
    ("Denpasar", "Labuan Bajo", "Pesawat", 1.5, 900), ("Denpasar", "Kupang", "Pesawat", 2, 1000),
    ("Labuan Bajo", "Ende", "Darat", 10, 300), ("Ende", "Kupang", "Pesawat", 1.2, 600),
    ("Labuan Bajo", "Kupang", "Pesawat", 1.5, 800),
    ("Jakarta", "Pontianak", "Pesawat", 1.7, 850), ("Pontianak", "Banjarmasin", "Pesawat", 1.5, 900),
    ("Banjarmasin", "Balikpapan", "Darat", 8, 250), ("Banjarmasin", "Balikpapan", "Pesawat", 1, 650),
    ("Surabaya", "Banjarmasin", "Pesawat", 1.5, 700), ("Surabaya", "Balikpapan", "Pesawat", 2, 800),
    ("Jakarta", "Balikpapan", "Pesawat", 2.2, 1000),
    ("Makassar", "Rantepao", "Darat", 8, 200),
    ("Makassar", "Palu", "Pesawat", 1.2, 700), ("Makassar", "Palu", "Darat", 20, 400),
    ("Palu", "Manado", "Pesawat", 1.5, 900), ("Makassar", "Manado", "Pesawat", 2, 1100),
    ("Balikpapan", "Makassar", "Pesawat", 1.3, 700), ("Surabaya", "Makassar", "Pesawat", 2, 900),
    ("Jakarta", "Makassar", "Pesawat", 2.7, 1100), ("Makassar", "Labuan Bajo", "Pesawat", 1.5, 900),
    ("Makassar", "Sorong", "Pesawat", 2.5, 1500), ("Manado", "Sorong", "Pesawat", 2, 1400),
    ("Sorong", "Raja Ampat", "Kapal", 2, 150),
    ("Makassar", "Jayapura", "Pesawat", 4, 2200), ("Sorong", "Jayapura", "Pesawat", 2, 1500),
    ("Jayapura", "Wamena", "Pesawat", 1, 900),
]
MODES = ["Darat", "Kereta", "Kapal", "Pesawat"]
MODE_STYLE = {"Darat": ("-", "#6C757D"), "Kereta": ("-", "#8D6E63"),
              "Kapal": (":", "#0077B6"), "Pesawat": ("--", "#B565D9")}
HUBS = {"Sumatera": "Medan", "Jawa": "Jakarta", "Bali": "Denpasar", "NTB": "Mataram",
        "NTT": "Labuan Bajo", "Kalimantan": "Balikpapan", "Sulawesi": "Makassar", "Papua": "Sorong"}

# Anggota tim dibaca dari team.json (edit file itu, tidak perlu mengubah kode).
# Foto (opsional): taruh di folder "foto/" dengan nama depan, contoh foto/budi.jpg
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "team.json"), encoding="utf-8") as f:
    TEAM = json.load(f)

PERSONAS = {"Rani": ["Yogyakarta", "Ubud", "Bandung"], "Bimo": ["Raja Ampat", "Labuan Bajo", "Banyuwangi"],
            "Sari": ["Medan", "Makassar", "Padang"], "Dika": ["Wamena", "Rantepao", "Ende"]}

LABEL_OFFSET = {"Banyuwangi": (-0.4, 0.5, "right"), "Ubud": (0, 0.6, "center"),
                "Denpasar": (-0.4, -1.2, "right"), "Mataram": (0.3, 0.6, "left"),
                "Sumbawa Besar": (0, -1.2, "center"), "Kupang": (0, -1.2, "center"),
                "Raja Ampat": (-0.3, 0.6, "right"), "Surabaya": (0, 0.6, "center"),
                "Jakarta": (-0.4, 0.5, "right"), "Bandung": (0.2, -1.2, "center")}


# =====================================================================
# 2. FUNGSI GRAF
# =====================================================================
def build_graph(criterion="Waktu", modes=tuple(MODES)):
    """Graf sederhana. Untuk tiap pasangan kota dipilih satu moda terbaik menurut kriteria."""
    best = {}
    for a, b, mode, jam, biaya in LINKS:
        if mode not in modes:
            continue
        key = tuple(sorted((a, b)))
        val = biaya if criterion == "Biaya" else jam
        if key not in best or val < best[key][0]:
            best[key] = (val, mode, jam, biaya)
    G = nx.Graph()
    G.add_nodes_from(CITIES)
    for (a, b), (val, mode, jam, biaya) in best.items():
        weight = 1000 + jam if criterion == "Transit" else val   # transit: sedikit sisi dulu, lalu waktu
        G.add_edge(a, b, weight=weight, mode=mode, jam=jam, biaya=biaya)
    return G


def totals(G, path):
    jam = sum(G[a][b]["jam"] for a, b in zip(path, path[1:]))
    biaya = sum(G[a][b]["biaya"] for a, b in zip(path, path[1:]))
    return jam, biaya


def legs(G, path):
    return [{"Dari": a, "Ke": b, "Moda": G[a][b]["mode"], "Waktu (jam)": G[a][b]["jam"],
             "Biaya (Rp ribu)": G[a][b]["biaya"]} for a, b in zip(path, path[1:])]


def jam_txt(h):
    m = round(h * 60)
    return f"{m // 60} j {m % 60:02d} m"


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


# =====================================================================
# 3. GAMBAR
# =====================================================================
def draw_map(path_edges=(), marked=(), title=""):
    fig, ax = plt.subplots(figsize=(14, 5.8), dpi=120)
    for a, b, mode, _, _ in LINKS:
        ls, col = MODE_STYLE[mode]
        ax.plot([CITIES[a][1], CITIES[b][1]], [CITIES[a][0], CITIES[b][0]],
                ls=ls, color=col, lw=0.9, alpha=0.35, zorder=1)
    for a, b in path_edges:
        ax.plot([CITIES[a][1], CITIES[b][1]], [CITIES[a][0], CITIES[b][0]],
                color="#D00000", lw=3.2, zorder=3, solid_capstyle="round")
    for c, (lat, lon, isl, _) in CITIES.items():
        big = c in marked
        ax.scatter(lon, lat, s=150 if big else 55, color=ISLANDS[isl], zorder=4,
                   edgecolors="#D00000" if big else "white", linewidths=2.2 if big else 1)
        dx, dy, ha = LABEL_OFFSET.get(c, (0, 0.6, "center"))
        ax.text(lon + dx, lat + dy, c, fontsize=6.5, ha=ha, zorder=5,
                fontweight="bold" if big else "normal")
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=8, label=isl)
               for isl, col in ISLANDS.items()]
    handles += [Line2D([0], [0], ls=ls, color=col, lw=1.6, label=m) for m, (ls, col) in MODE_STYLE.items()]
    ax.legend(handles=handles, loc="lower left", ncol=3, fontsize=7, frameon=True)
    ax.set_aspect("equal")
    ax.set_xlim(93, 142)
    ax.set_ylim(-11.5, 7)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# =====================================================================
# 4. HALAMAN
# =====================================================================
G_time = build_graph("Waktu")
G_cost = build_graph("Biaya")
names = list(CITIES)

st.title("🧭 Nusantara Graph Explorer")
st.caption("Teori graf untuk rute dan rekomendasi destinasi antar pulau di Indonesia "
           "(Sumatera, Jawa, Bali, NTB, NTT, Kalimantan, Sulawesi, Papua)")

page = st.sidebar.radio("Menu", ["👥 Tim", "🧭 Pencari Rute", "⭐ Rekomendasi", "🕸️ Graf & Hub",
                                 "🔗 Graf Bipartit", "🧠 GNN", "🏁 Kesimpulan"])

# ------------------------------------------------------------------ TIM
if page == "👥 Tim":
    st.header("Profil Tim")
    st.write("Proyek akhir Matematika Diskrit: penerapan teori graf pada sistem rekomendasi perjalanan.")
    here = os.path.dirname(os.path.abspath(__file__))
    for m in TEAM:
        photo = None
        for ext in ("jpg", "jpeg", "png", "webp"):
            p = os.path.join(here, "foto", f"{m['name'].split()[0].lower()}.{ext}")
            if os.path.exists(p):
                photo = p
                break
        with st.container(border=True):
            c1, c2 = st.columns([1, 4])
            if photo:
                c1.image(photo, width=140)
            else:
                initials = "".join(w[0] for w in m["name"].split()[:2]).upper()
                c1.markdown(f"<div style='width:110px;height:110px;border-radius:50%;background:#2A9D8F;"
                            f"color:white;display:flex;align-items:center;justify-content:center;"
                            f"font-size:36px;font-weight:bold'>{initials}</div>", unsafe_allow_html=True)
            c2.subheader(m["name"])
            c2.write(f"**NIM:** {m['id']}  \n**Peran:** {m['role']}")
            c2.markdown("**Kontribusi:**\n" + "\n".join(f"- {t}" for t in m["tasks"]))

# ------------------------------------------------------------------ RUTE
elif page == "🧭 Pencari Rute":
    st.header("Pencari Rute Antar Pulau")
    st.write("Setiap jalur punya beberapa pilihan moda (darat, kereta, kapal, pesawat). "
             "Pilih prioritas dan moda yang boleh dipakai, lalu graf akan dicari rutenya.")
    c1, c2 = st.columns(2)
    a = c1.selectbox("Dari", names, index=names.index("Banda Aceh"))
    b = c2.selectbox("Ke", names, index=names.index("Raja Ampat"))
    c3, c4 = st.columns([2, 1])
    crit = c3.radio("Prioritas", ["Tercepat", "Termurah", "Transit paling sedikit"], horizontal=True)
    k = c4.slider("Jumlah rute dibandingkan", 1, 4, 3)
    modes = st.multiselect("Moda yang boleh dipakai", MODES, default=MODES)
    ckey = {"Tercepat": "Waktu", "Termurah": "Biaya", "Transit paling sedikit": "Transit"}[crit]

    if a == b:
        st.warning("Pilih dua kota yang berbeda.")
    elif not modes:
        st.warning("Pilih minimal satu moda.")
    else:
        Gx = build_graph(ckey, tuple(modes))
        try:
            paths = list(islice(nx.shortest_simple_paths(Gx, a, b, weight="weight"), k))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            paths = []
        if not paths:
            st.error("Tidak ada rute dengan moda yang dipilih. Coba tambah moda lain.")
        else:
            labels = [f"Rute {i + 1}" for i in range(len(paths))]
            pick = st.radio("Sorot di peta", labels, horizontal=True)
            p = paths[labels.index(pick)]
            jam, biaya = totals(Gx, p)
            m1, m2, m3 = st.columns(3)
            m1.metric("Waktu tempuh", jam_txt(jam))
            m2.metric("Biaya", f"Rp {biaya:,.0f} ribu")
            m3.metric("Transit", len(p) - 2)
            show(draw_map(list(zip(p, p[1:])), set(p), f"{pick}: {' → '.join(p)}"))

            st.subheader("Perbandingan rute")
            rows = []
            for lb, q in zip(labels, paths):
                j, c = totals(Gx, q)
                rows.append({"Rute": lb, "Jalur": " → ".join(q), "Transit": len(q) - 2,
                             "Waktu (jam)": round(j, 1), "Biaya (Rp ribu)": c,
                             "Moda": ", ".join(sorted({Gx[x][y]["mode"] for x, y in zip(q, q[1:])}))})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.subheader(f"Rincian segmen: {pick}")
            st.dataframe(pd.DataFrame(legs(Gx, p)), hide_index=True)
            st.caption("Algoritma Dijkstra (dan algoritma Yen untuk rute alternatif) bekerja pada bobot yang "
                       "sesuai prioritas: jam, rupiah, atau jumlah sisi. Data adalah perkiraan.")

# ------------------------------------------------------------------ REKOMENDASI
elif page == "⭐ Rekomendasi":
    st.header("Rekomendasi Destinasi")
    c1, c2 = st.columns(2)
    start = c1.selectbox("Aku sedang di", names, index=names.index("Jakarta"))
    method = c2.radio("Metode", ["Skor gabungan (minat + waktu + biaya)", "Mirip tujuan favoritku (bipartit)"])
    c3, c4, c5 = st.columns(3)
    max_jam = c3.slider("Waktu tempuh maksimal (jam)", 3, 40, 12)
    budget = c4.slider("Anggaran maksimal (Rp ribu)", 300, 5000, 2000, step=100)
    islands = c5.multiselect("Pulau tujuan", list(ISLANDS), default=list(ISLANDS))
    top_n = st.slider("Jumlah rekomendasi", 1, 8, 5)

    t_dist, t_path = nx.single_source_dijkstra(G_time, start, weight="weight")
    c_dist, c_path = nx.single_source_dijkstra(G_cost, start, weight="weight")

    if method.startswith("Skor"):
        interests = st.multiselect("Aku suka", TAGS, default=["Pantai", "Petualangan"])
        w1, w2, w3 = st.columns(3)
        wm = w1.slider("Bobot minat", 0, 10, 6)
        wt = w2.slider("Bobot waktu", 0, 10, 3)
        wc = w3.slider("Bobot biaya", 0, 10, 2)
        fav = None
    else:
        others = [n for n in names if n != start]
        fav = st.selectbox("Tujuan yang pernah kusukai", others,
                           index=others.index("Yogyakarta") if "Yogyakarta" in others else 0)
        interests = []

    rows = []
    for city, (_, _, isl, tags) in CITIES.items():
        if city == start or isl not in islands or city not in t_dist:
            continue
        t, cst = t_dist[city], c_dist[city]
        if t > max_jam or cst > budget:
            continue
        time_s, cost_s = 1 - t / max_jam, 1 - cst / budget
        if fav is None:
            matched = sorted(set(interests) & set(tags))
            if interests and not matched:
                continue
            match = len(matched) / len(interests) if interests else 1
            total_w = (wm + wt + wc) or 1
            score = (wm * match + wt * time_s + wc * cost_s) / total_w
            why = ", ".join(matched) or "-"
        else:
            sim = jaccard(CITIES[fav][3], tags)
            score = 0.7 * sim + 0.3 * time_s
            why = f"mirip {fav}: {sim:.0%}"
        rows.append({"Kota": city, "Pulau": isl, "Alasan": why, "Waktu tercepat (jam)": round(t, 1),
                     "Biaya termurah (Rp ribu)": cst, "Skor": round(score, 3)})
    rows.sort(key=lambda r: -r["Skor"])
    rows = rows[:top_n]

    if not rows:
        st.info("Tidak ada destinasi yang memenuhi batas waktu, anggaran, dan pulau yang dipilih. "
                "Longgarkan salah satunya.")
    else:
        best = rows[0]["Kota"]
        p = t_path[best]
        st.success(f"⭐ Rekomendasi teratas: {best} ({rows[0]['Pulau']}), "
                   f"rute tercepat {jam_txt(t_dist[best])}: {' → '.join(p)}")
        show(draw_map(list(zip(p, p[1:])), {r["Kota"] for r in rows} | {start},
                      "Kota bertanda merah = rekomendasi; garis merah = rute tercepat ke rekomendasi teratas"))
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Waktu diambil dari rute tercepat dan biaya dari rute termurah, jadi keduanya bisa berasal "
                   "dari rute yang berbeda. Skor gabungan = rata-rata berbobot dari kecocokan minat, "
                   "sisa waktu, dan sisa anggaran. Metode bipartit memakai kemiripan Jaccard antar tipe wisata.")

# ------------------------------------------------------------------ GRAF & HUB
elif page == "🕸️ Graf & Hub":
    st.header("Jenis Graf dan Kota Hub")
    st.subheader("Tiga jenis graf")

    def degrees(edges, loops=()):
        d = {v: 0 for v in "ABCD"}
        for u, v, _ in edges:
            d[u] += 1
            d[v] += 1
        for v in loops:
            d[v] += 2
        return d

    pos = {"A": (0, 1), "B": (2, 1), "C": (2, -0.4), "D": (0, -0.4)}
    simple = [("A", "B", 0), ("B", "C", 0), ("C", "D", 0), ("D", "A", 0), ("A", "C", 0)]
    multi = [("A", "B", 0.3), ("A", "B", -0.3), ("B", "C", 0), ("C", "D", 0.3), ("C", "D", -0.3), ("D", "A", 0)]
    kinds = [("Graf sederhana", simple, ()), ("Multigraf", multi, ()), ("Pseudograf", multi, ("A", "C"))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=130)
    for ax, (title, edges, loops) in zip(axes, kinds):
        for u, v, rad in edges:
            ax.add_patch(FancyArrowPatch(pos[u], pos[v], connectionstyle=f"arc3,rad={rad}",
                                         arrowstyle="-", color="#3A86FF", lw=2.2))
        for v in loops:
            x, y = pos[v]
            up = 1 if y > 0 else -1
            ax.add_patch(Circle((x, y + 0.28 * up), 0.28, fill=False, color="#E76F51", lw=2.2))
        for v, (x, y) in pos.items():
            ax.scatter(x, y, s=600, color="#264653", zorder=3)
            ax.text(x, y, v, color="white", ha="center", va="center", fontweight="bold", zorder=4)
        ax.set_title(f"{title}\nderajat: " + ", ".join(f"{v}={d}" for v, d in degrees(edges, loops).items()),
                     fontsize=9)
        ax.set_xlim(-0.7, 2.7)
        ax.set_ylim(-1.2, 1.8)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    show(fig)
    st.markdown("""
| Jenis | Sisi ganda | Loop |
|---|---|---|
| Graf sederhana | Tidak | Tidak |
| Multigraf | Ya | Tidak |
| Pseudograf | Ya | Ya (menambah 2 pada derajat) |
""")

    multi_g = nx.MultiGraph()
    multi_g.add_nodes_from(CITIES)
    multi_g.add_edges_from((a, b) for a, b, *_ in LINKS)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Simpul |V|", G_time.number_of_nodes())
    m2.metric("Sisi graf sederhana", G_time.number_of_edges())
    m3.metric("Sisi multigraf (per moda)", multi_g.number_of_edges())
    m4.metric("Σ derajat multigraf", sum(d for _, d in multi_g.degree()))
    st.info("Data asli kita adalah **multigraf**: pasangan kota yang sama bisa punya beberapa moda. "
            "Setelah memilih satu moda terbaik per pasangan, jadilah graf sederhana berbobot. "
            "Teorema jabat tangan berlaku: Σ derajat = 2 × jumlah sisi.")

    st.subheader("Kota hub")
    bc = nx.betweenness_centrality(G_time, weight="weight")
    hub = pd.DataFrame({"Kota": names, "Pulau": [CITIES[n][2] for n in names],
                        "Derajat": [G_time.degree(n) for n in names],
                        "Betweenness": [round(bc[n], 3) for n in names]}).sort_values(
        "Betweenness", ascending=False)
    c1, c2 = st.columns(2)
    c1.dataframe(hub.head(10), hide_index=True)
    c2.bar_chart(hub.head(10), x="Kota", y="Betweenness")
    st.write("Betweenness tinggi artinya kota itu sering dilewati rute tercepat, yaitu kota penghubung utama.")

    st.subheader("Simulasi: kota ditutup")
    cut = sorted(nx.articulation_points(G_time))
    st.write(f"**Simpul potong** (jika ditutup, graf terpecah): {', '.join(cut) or '-'}")
    close = st.selectbox("Tutup kota", names, index=names.index(cut[0]) if cut else 0)
    H = G_time.copy()
    H.remove_node(close)
    comps = sorted(nx.connected_components(H), key=len, reverse=True)
    if len(comps) == 1:
        st.success(f"Jaringan tetap terhubung tanpa {close}.")
    else:
        lost = sorted(set().union(*comps[1:]))
        st.error(f"Tanpa {close}, graf terpecah menjadi {len(comps)} bagian. Terputus: {', '.join(lost)}.")

# ------------------------------------------------------------------ BIPARTIT
elif page == "🔗 Graf Bipartit":
    st.header("Graf Bipartit: Destinasi dan Tipe Wisata")
    B = nx.Graph()
    B.add_nodes_from(names)
    B.add_nodes_from(TAGS)
    B.add_edges_from((c, t) for c, v in CITIES.items() for t in v[3])
    order = sorted(names, key=lambda c: (list(ISLANDS).index(CITIES[c][2]), c))
    ypos = {c: len(order) - i for i, c in enumerate(order)}
    gap = len(order) / (len(TAGS) + 1)
    ypos.update({t: len(order) - gap * (i + 1) + 1 for i, t in enumerate(TAGS)})

    sel = st.selectbox("Sorot tipe wisata", TAGS)
    fig, ax = plt.subplots(figsize=(9, 10), dpi=110)
    for c, t in ((u, v) if u in CITIES else (v, u) for u, v in B.edges()):
        hit = t == sel
        ax.plot([0, 3], [ypos[c], ypos[t]], color="#E76F51" if hit else "#C9D6DF",
                lw=2.4 if hit else 0.8, zorder=1)
    for c in order:
        ax.scatter(0, ypos[c], s=55, color=ISLANDS[CITIES[c][2]], zorder=2)
        ax.text(-0.15, ypos[c], f"{c} ({CITIES[c][2]})", ha="right", va="center", fontsize=7)
    for t in TAGS:
        ax.scatter(3, ypos[t], s=260, color="#E76F51" if t == sel else "#264653", zorder=2)
        ax.text(3.2, ypos[t], t, va="center", fontsize=10, fontweight="bold")
    ax.text(0, len(order) + 1.5, "Himpunan U: destinasi", ha="center", fontweight="bold")
    ax.text(3, len(order) + 1.5, "Himpunan V: tipe wisata", ha="center", fontweight="bold")
    ax.set_xlim(-2.6, 4.2)
    ax.axis("off")
    show(fig)

    st.write(f"**Simpul:** {B.number_of_nodes()} • **Sisi:** {B.number_of_edges()} • "
             f"**Bipartit?** {'Ya' if nx.is_bipartite(B) else 'Tidak'} • "
             f"**Destinasi bertipe {sel}:** {B.degree(sel)}")
    st.subheader("Matriks ketetanggaan (destinasi × tipe)")
    st.dataframe(pd.DataFrame([[int(B.has_edge(c, t)) for t in TAGS] for c in order],
                              index=order, columns=TAGS))

    st.subheader("Proyeksi: destinasi yang mirip")
    st.write("Dua destinasi dianggap mirip jika berbagi tipe wisata. Ukurannya adalah kemiripan Jaccard: "
             "|irisan| / |gabungan|.")
    ref = st.selectbox("Destinasi acuan", names, index=names.index("Labuan Bajo"))
    sims = sorted(((jaccard(CITIES[ref][3], CITIES[c][3]), c) for c in names if c != ref), reverse=True)[:6]
    st.dataframe(pd.DataFrame([{"Destinasi": c, "Pulau": CITIES[c][2],
                                "Tipe bersama": ", ".join(sorted(set(CITIES[ref][3]) & set(CITIES[c][3])))
                                or "-", "Jaccard": round(s, 2)} for s, c in sims]), hide_index=True)

# ------------------------------------------------------------------ GNN
elif page == "🧠 GNN":
    st.header("Graph Neural Network (GNN) untuk Rekomendasi")
    st.write("GNN belajar dari graf dengan **message passing**: setiap simpul mengumpulkan informasi "
             "dari tetangganya lalu memperbarui dirinya. Pada rekomendasi, simpul wisatawan menyerap "
             "ciri destinasi yang ia sukai.")
    st.latex(r"h_v^{(k+1)}=\frac{1}{|N(v)|+1}\Big(h_v^{(k)}+\sum_{u\in N(v)}h_u^{(k)}\Big)")
    st.caption("Ini aturan paling sederhana (rata-rata diri sendiri dan tetangga). GNN sungguhan juga memakai "
               "matriks bobot yang dilatih dan fungsi non-linear.")

    c1, c2 = st.columns(2)
    user = c1.selectbox("Pilih wisatawan (contoh fiktif)", list(PERSONAS))
    rounds = c2.slider("Putaran message passing (k)", 1, 3, 2)

    nodes = list(PERSONAS) + names
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for u, liked_list in PERSONAS.items():
        for c in liked_list:
            A[idx[u], idx[c]] = A[idx[c], idx[u]] = 1
    P = A + np.eye(len(nodes))
    P = P / P.sum(axis=1, keepdims=True)
    X = np.zeros((len(nodes), len(TAGS)))
    for u in PERSONAS:
        X[idx[u]] = 0.2                                   # wisatawan belum punya informasi
    for c, v in CITIES.items():
        X[idx[c]] = [1.0 if t in v[3] else 0.0 for t in TAGS]   # fitur kota = tipe wisata (one-hot)
    H = [X]
    for _ in range(3):
        H.append(P @ H[-1])

    liked = PERSONAS[user]
    st.write(f"**{user}** menyukai: {', '.join(liked)}")
    st.subheader("Perubahan representasi wisatawan")
    st.bar_chart(pd.DataFrame([H[r][idx[user]] for r in range(rounds + 1)],
                              index=[f"k={r}" for r in range(rounds + 1)], columns=TAGS).T)
    st.write(f"1. **Awal (k=0):** semua tipe bernilai sama, {tuple(H[0][idx[user]].round(2))}.")
    st.write(f"2. **Pengumpulan pesan:** {user} menerima vektor dari " + ", ".join(
        f"{c} {tuple(H[0][idx[c]].round(1))}" for c in liked) + ".")
    st.write(f"3. **Pembaruan (k=1):** rata-rata {len(liked) + 1} vektor = {tuple(H[1][idx[user]].round(2))}.")

    def cos(u, v):
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

    cand = [{"Kota": c, "Pulau": CITIES[c][2],
             "Kemiripan (cosine)": round(cos(H[rounds][idx[user]], H[rounds][idx[c]]), 3)}
            for c in names if c not in liked]
    cand.sort(key=lambda r: -r["Kemiripan (cosine)"])
    st.subheader(f"Rekomendasi untuk {user} setelah {rounds} putaran")
    st.success(f"Teratas: {cand[0]['Kota']} ({cand[0]['Pulau']})")
    st.dataframe(pd.DataFrame(cand[:6]), hide_index=True)
    st.caption("Demo ini memakai fitur tetap dan tanpa pelatihan, hanya untuk menunjukkan ide message passing. "
               "Terlalu banyak putaran membuat semua simpul mirip (over-smoothing).")

# ------------------------------------------------------------------ KESIMPULAN
else:
    st.header("Kesimpulan: Paspor Nusantara")
    tab1, tab2, tab3 = st.tabs(["🛂 Stempel Paspor", "🌏 Grand Tour 8 Pulau", "✍️ Penutup"])

    with tab1:
        far = nx.dijkstra_path_length(G_time, "Banda Aceh", "Jayapura", weight="weight")
        stamps = [
            ("Graf & multigraf", f"{G_time.number_of_nodes()} kota dan {G_time.number_of_edges()} jalur "
                                 f"(graf sederhana), {len(LINKS)} pilihan moda (multigraf)."),
            ("Dijkstra", f"Banda Aceh ke Jayapura bisa ditempuh sekitar {jam_txt(far)} dengan rute tercepat."),
            ("Simpul potong", f"{len(list(nx.articulation_points(G_time)))} kota adalah penghubung kritis "
                              "yang jika tutup memutus jaringan."),
            ("Graf bipartit", "Destinasi dan tipe wisata membentuk dua himpunan terpisah; "
                              "kemiripan dihitung dari proyeksinya."),
            ("Rekomendasi", "Skor gabungan menyeimbangkan minat, waktu, dan biaya sesuai bobot pengguna."),
            ("GNN", "Message passing membuat wisatawan menyerap ciri destinasi yang ia sukai."),
        ]
        for row in (stamps[:3], stamps[3:]):
            cols = st.columns(3)
            for col, (title, text) in zip(cols, row):
                with col.container(border=True):
                    st.markdown(f"### 🔖 {title}")
                    st.write(text)

    with tab2:
        st.write("Satu perjalanan yang singgah di **satu kota hub per pulau**. Ini mirip mencari lintasan "
                 "Hamilton: setiap simpul tujuan dikunjungi tepat sekali. Kita pakai heuristik "
                 "*nearest neighbor* (selalu ke hub terdekat berikutnya).")
        start_isl = st.selectbox("Mulai dari pulau", list(HUBS), index=1)
        cur = HUBS[start_isl]
        left = [h for h in HUBS.values() if h != cur]
        full, order_rows = [cur], []
        while left:
            nxt = min(left, key=lambda h: nx.dijkstra_path_length(G_time, cur, h, weight="weight"))
            seg = nx.dijkstra_path(G_time, cur, nxt, weight="weight")
            order_rows.append({"Dari": cur, "Ke hub": nxt, "Pulau": CITIES[nxt][2],
                               "Waktu (jam)": round(totals(G_time, seg)[0], 1)})
            full += seg[1:]
            left.remove(nxt)
            cur = nxt
        jam, biaya = totals(G_time, full)
        m1, m2, m3 = st.columns(3)
        m1.metric("Pulau dikunjungi", len(HUBS))
        m2.metric("Total waktu", jam_txt(jam))
        m3.metric("Total biaya", f"Rp {biaya:,.0f} ribu")
        show(draw_map(list(zip(full, full[1:])), set(HUBS.values()), "Grand Tour 8 pulau (garis merah)"))
        st.dataframe(pd.DataFrame(order_rows), hide_index=True)
        st.caption("Hasil heuristik belum tentu paling singkat. Mencari tur terbaik adalah masalah "
                   "Traveling Salesman yang sulit (NP-hard).")

    with tab3:
        st.markdown("""
Teori graf mengubah peta Indonesia yang luas menjadi model yang bisa dihitung. Kota menjadi simpul,
jalur menjadi sisi, dan waktu atau biaya menjadi bobot. Dari model yang sama kita bisa mencari rute,
menemukan kota hub, memeriksa ketahanan jaringan, dan memberi rekomendasi yang disesuaikan.

Graf bipartit dipakai karena hubungan terjadi antara dua kelompok berbeda (destinasi dan tipe wisata),
bukan di dalam satu kelompok. GNN memperluas ide ini: informasi mengalir lewat sisi sehingga rekomendasi
memanfaatkan pola dari banyak hubungan sekaligus.
""")
        if st.button("🛂 Cap paspor kami"):
            st.balloons()
