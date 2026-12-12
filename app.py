# -*- coding: utf-8 -*-
"""
app.py - Dashboard Streamlit (Tahap 4, Bagian 1): kerangka, koneksi, ringkasan data, EDA.

Cara menjalankan (folder yang sama dengan common.py dan folder figures/):
    python -m streamlit run app.py

Prinsip:
- Tab 1-5 hanya MEMBACA (SELECT) dari MySQL. Tidak ada INSERT/UPDATE/DELETE.
- Tab 6 (Proyek 2, CRUD observasi baru) menulis HANYA ke database terpisah ai_jobs_crud
  lewat paket observasi/. Tabel penelitian tidak pernah ditulis.
- Tab 1-6 tidak melatih ulang model. Hasil model (Bagian 2) dibaca dari berkas figures/.
- Tab 7 (Proyek 2, P3) melatih ulang model ATAS PERMINTAAN pengguna dengan observasi CRUD untuk
  menunjukkan perubahan performa. Ia hanya MEMBACA figures/ dan database penelitian, dan menulis
  HANYA tabel riwayat_pelatihan di ai_jobs_crud. Hasil artikel tidak berubah.
- Tidak ada angka hasil yang ditulis tangan: semua dihitung dari MySQL atau dibaca dari berkas.
"""
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import make_engine, fetch_df, scalar, connection_hint  # noqa: E402
from observasi.referensi import muat_referensi  # noqa: E402  (Proyek 2)
from observasi.ui import tab_kelola_observasi  # noqa: E402  (Proyek 2)
from observasi.ui_latih import tab_latih_ulang  # noqa: E402  (Proyek 2, P3)

FIG_DIR = Path(__file__).resolve().parent / "figures"
ALPHA = 0.05  # konvensi ambang signifikansi; bukan hasil penelitian

# ---------------------------------------------------------------- peran kolom
TARGET = "hiring_trend"
NOMINAL_COLS = ["job_title", "industry", "country"]
ORDINAL_COLS = ["education_level", "company_size", "remote_work_possibility",
                "automation_level", "ai_tool_usage", "upskilling_needed"]
CAT_COLS = NOMINAL_COLS + ORDINAL_COLS
NUM_A = ["years_experience", "average_salary_usd", "work_hours_per_week"]
NUM_B_EXTRA = ["job_growth_2030", "future_demand_score", "ai_replacement_risk"]
NUM_DROPPED = ["performance_score", "job_satisfaction"]
NUM_ALL = NUM_A + NUM_B_EXTRA + NUM_DROPPED + ["education_rank", "company_size_rank"]
CLASS_ORDER = ["Declining", "Stable", "Growing"]

FEATURE_QUERY = """
SELECT e.employee_id,
       jt.job_title_name   AS job_title,
       ind.industry_name   AS industry,
       c.country_name      AS country,
       ed.education_name   AS education_level,
       ed.level_rank       AS education_rank,
       cs.size_name        AS company_size,
       cs.size_rank        AS company_size_rank,
       e.years_experience,
       e.average_salary_usd,
       e.work_hours_per_week,
       e.remote_work_possibility,
       e.automation_level,
       e.ai_tool_usage,
       e.upskilling_needed,
       e.job_growth_2030,
       e.future_demand_score,
       e.ai_replacement_risk,
       e.performance_score,
       e.job_satisfaction,
       ht.trend_name       AS hiring_trend
FROM employees e
JOIN job_titles jt       ON jt.job_title_id       = e.job_title_id
JOIN industries ind      ON ind.industry_id       = e.industry_id
JOIN countries c         ON c.country_id          = e.country_id
JOIN education_levels ed ON ed.education_level_id = e.education_level_id
JOIN company_sizes cs    ON cs.company_size_id    = e.company_size_id
JOIN hiring_trends ht    ON ht.hiring_trend_id    = e.hiring_trend_id
ORDER BY e.employee_id
"""
SKILL_QUERY = """
SELECT es.employee_id, s.skill_name
FROM employee_skills es
JOIN skills s ON s.skill_id = es.skill_id
"""
INFO_QUERIES = {
    "version": "SELECT VERSION()",
    "n_employees": "SELECT COUNT(*) FROM employees",
    "n_pairs": "SELECT COUNT(*) FROM employee_skills",
}


# ================================================================ logika data
# Fungsi di bagian ini tidak memakai Streamlit (mudah diuji tanpa browser).
def prepare_frames(df, skills_long):
    """Rapikan tipe data dan bentuk matriks skill multi-hot."""
    df = df.copy()
    int_cols = NUM_A + ["job_growth_2030", "education_rank", "company_size_rank"]
    float_cols = ["future_demand_score", "ai_replacement_risk"] + NUM_DROPPED
    for c in int_cols:
        df[c] = df[c].astype(int)
    for c in float_cols:
        df[c] = df[c].astype(float)
    for c in CAT_COLS + [TARGET]:
        df[c] = df[c].astype(str).astype(object)
    df = df.set_index("employee_id")
    skill_matrix = (pd.crosstab(skills_long["employee_id"], skills_long["skill_name"])
                    .clip(upper=1).reindex(df.index))
    n_no_skill = int(skill_matrix.isna().any(axis=1).sum())
    skill_matrix = skill_matrix.fillna(0).astype(int)
    return df, skill_matrix, n_no_skill


def quality_summary(df, skill_matrix, n_no_skill):
    """Angka kualitas data, dihitung dari data yang dimuat."""
    return {
        "n_rows": len(df),
        "n_cols_db": df.shape[1] + 1,           # + employee_id yang dijadikan index
        "n_na": int(df.isna().sum().sum()),
        "id_unik": bool(df.index.is_unique),
        "n_skill_unik": skill_matrix.shape[1],
        "skill_min": int(skill_matrix.sum(axis=1).min()),
        "skill_max": int(skill_matrix.sum(axis=1).max()),
        "n_no_skill": n_no_skill,
        "n_dup_fitur": int(df.drop(columns=[TARGET]).join(skill_matrix).duplicated().sum()),
    }


def target_summary(df):
    vc = df[TARGET].value_counts().reindex(CLASS_ORDER)
    tab = pd.DataFrame({"jumlah": vc, "persen": vc / len(df) * 100})
    chi2, p = stats.chisquare(vc.values)
    top = [str(c) for c in vc.index if vc[c] == vc.max()]   # bisa lebih dari satu bila seri
    return tab, float(vc.max() / len(df)), top, float(chi2), float(p)


def numeric_range_table(df):
    return df[NUM_ALL].agg(["min", "max", "mean", "std"]).T


def category_uniformity(df):
    rows = []
    for c in CAT_COLS:
        v = df[c].value_counts()
        k = len(v)
        chi2, p = stats.chisquare(v.values)
        rows.append({"kolom": c, "n_kategori": k, "porsi_seragam": 1 / k,
                     "porsi_min": v.min() / len(df), "porsi_maks": v.max() / len(df),
                     "p_seragam": p})
    return pd.DataFrame(rows).set_index("kolom")


def correlation_summary(df):
    pear = df[NUM_ALL].corr(method="pearson")
    spear = df[NUM_ALL].corr(method="spearman")
    iu = np.triu_indices(len(NUM_ALL), k=1)
    rows = []
    for a, b in combinations(NUM_ALL, 2):
        r, p = stats.pearsonr(df[a], df[b])
        rows.append({"var_1": a, "var_2": b, "pearson_r": r, "p": p})
    pairs = pd.DataFrame(rows)
    m = len(pairs)
    pairs["p_bonferroni"] = (pairs["p"] * m).clip(upper=1)
    pairs["abs_r"] = pairs["pearson_r"].abs()
    pairs = pairs.sort_values("abs_r", ascending=False).reset_index(drop=True)
    return {
        "pear": pear, "pairs": pairs, "m": m,
        "mean_abs_r": float(pairs["abs_r"].mean()),
        "max_abs_r": float(pairs["abs_r"].iloc[0]),
        "max_pair": (pairs["var_1"].iloc[0], pairs["var_2"].iloc[0]),
        "max_abs_rho": float(np.abs(spear.values[iu]).max()),
        "n_p05": int((pairs["p"] < ALPHA).sum()),
        "n_p05_bonf": int((pairs["p_bonferroni"] < ALPHA).sum()),
        "expected_chance": ALPHA * m,
        "rule_of_thumb": float(1.96 / np.sqrt(len(df))),
    }


def skill_share(skill_matrix):
    return (skill_matrix.mean().sort_values(ascending=False) * 100)


def skill_vs_title(df, skill_matrix):
    rows = []
    for s in skill_matrix.columns:
        ct = pd.crosstab(df["job_title"], skill_matrix[s])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        rows.append({"skill": s, "chi2": chi2, "dof": dof, "p": p})
    t = pd.DataFrame(rows)
    m = len(t)
    t["p_bonferroni"] = (t["p"] * m).clip(upper=1)
    return t.sort_values("p").reset_index(drop=True), m


# ================================================================ akses data
@st.cache_resource(show_spinner=False)
def get_engine():
    args = SimpleNamespace(
        host=os.environ.get("DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "root"),
        database=os.environ.get("DB_NAME", "ai_jobs_hiring_trend"),
    )
    return make_engine(args)


@st.cache_data(show_spinner="Membaca data dari MySQL ...")
def load_from_mysql():
    """Hanya SELECT. Hasil di-cache; tombol 'Muat ulang' di sidebar mengosongkannya."""
    engine = get_engine()
    with engine.connect() as conn:
        info = {k: scalar(conn, q) for k, q in INFO_QUERIES.items()}
        df = fetch_df(conn, FEATURE_QUERY)
        skills_long = fetch_df(conn, SKILL_QUERY)
    return df, skills_long, {k: str(v) for k, v in info.items()}


@st.cache_data(show_spinner=False)
def read_csv_fig(name):
    path = FIG_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path)


# ---- Proyek 2 (CRUD): engine ke database terpisah dan nilai acuan dari DB penelitian
@st.cache_resource(show_spinner=False)
def get_engine_crud():
    """Engine ke ai_jobs_crud (tempat satu-satunya yang boleh ditulis oleh tab 6)."""
    args = SimpleNamespace(
        host=os.environ.get("DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "root"),
        database=os.environ.get("CRUD_DB_NAME", "ai_jobs_crud"),
    )
    return make_engine(args)


@st.cache_data(show_spinner=False)
def load_referensi():
    """Nilai sah untuk validasi. Hanya SELECT pada database penelitian."""
    return muat_referensi(get_engine())


# ================================================================ tampilan
def fmt_p(p):
    return "< 0,0001" if p < 0.0001 else ("%.4f" % p).replace(".", ",")


def id_num(x, nd=4):
    """Angka berformat desimal koma (gaya Indonesia)."""
    return ("%.*f" % (nd, x)).replace(".", ",")


def source_note(text):
    st.caption("Sumber: " + text)


def tab_ringkasan(df, skill_matrix, q, info):
    st.subheader("Ringkasan data dan kualitas data")
    st.write("Halaman ini memuat data langsung dari basis data MySQL (hasil JOIN enam tabel acuan "
             "dan tabel skill), bukan dari berkas CSV. Tujuannya agar pembaca dapat memeriksa "
             "bahwa data yang dipakai model utuh dan konsisten.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris karyawan (employees)", f"{q['n_rows']:,}".replace(",", "."))
    c2.metric("Pasangan karyawan-skill", f"{int(info['n_pairs']):,}".replace(",", "."))
    c3.metric("Skill unik", q["n_skill_unik"])
    c4.metric("Sel kosong (NULL/NaN)", q["n_na"])
    source_note(f"MySQL {info['version']}, tabel employees dan employee_skills "
                f"(COUNT langsung: employees = {info['n_employees']}, "
                f"employee_skills = {info['n_pairs']}).")
    if int(info["n_employees"]) != q["n_rows"]:
        st.warning("Jumlah baris hasil JOIN berbeda dari COUNT tabel employees. Periksa data.")

    st.markdown("**Pemeriksaan dasar**")
    chk = pd.DataFrame([
        ["employee_id unik", "Ya" if q["id_unik"] else "TIDAK"],
        ["Karyawan tanpa skill", q["n_no_skill"]],
        ["Jumlah skill per karyawan", f"{q['skill_min']} sampai {q['skill_max']}"],
        ["Baris fitur duplikat (tanpa ID, termasuk skill)", q["n_dup_fitur"]],
    ], columns=["Pemeriksaan", "Hasil"])
    st.dataframe(chk, hide_index=True)
    source_note("dihitung pada saat dashboard memuat data dari MySQL.")

    st.markdown("**Sebaran target (`Hiring_Trend_2026`)**")
    tab, maj_acc, maj_cls, chi2, p = target_summary(df)
    left, right = st.columns([1, 1])
    with left:
        show = tab.copy()
        show["persen"] = show["persen"].map(lambda v: id_num(v, 2) + " %")
        st.dataframe(show)
    with right:
        st.bar_chart(tab["jumlah"])
    if len(maj_cls) > 1:
        cls_txt = ("kelas terbanyak (" + " dan ".join(maj_cls) + ", jumlahnya sama, sehingga "
                   "pemilihan satu kelas oleh baseline hanya soal urutan)")
    else:
        cls_txt = f"kelas mayoritas (**{maj_cls[0]}**)"
    st.write(f"Menebak {cls_txt} saja sudah memberi akurasi "
             f"**{id_num(maj_acc * 100, 2)} %**. Inilah acuan baseline: model baru bermakna bila "
             f"jelas di atas angka ini. Uji chi-square terhadap sebaran seragam: "
             f"p = {fmt_p(p)} (tidak ada bukti sebaran kelas menyimpang dari seragam).")
    source_note("dihitung dari kolom hiring_trend hasil JOIN (MySQL).")

    st.markdown("**Rentang nilai kolom numerik**")
    rng = numeric_range_table(df)
    st.dataframe(rng.round(3))
    st.info("Skala skor (mis. 0-1 atau 1-5) hanya kesimpulan dari rentang nilai di atas, bukan "
            "keterangan dari penyedia dataset. Satuan `job_growth_2030` tidak diketahui. "
            "Kolom `education_rank` dan `company_size_rank` adalah urutan kategori dari tabel acuan.")
    source_note("dihitung dari hasil JOIN (MySQL).")


def tab_eda(df, skill_matrix):
    st.subheader("Eksplorasi data (EDA)")
    st.write("EDA di sini menguji dua dugaan awal: korelasi antar variabel hampir nol, dan "
             "sebaran kategori merata. Hasil yang mendukung dugaan itu konsisten dengan data "
             "yang dibangkitkan acak (dugaan sintetis), tetapi **belum membuktikannya**.")

    # ---- 1. kategori
    st.markdown("### 1. Sebaran kategori")
    cat = category_uniformity(df)
    n_dev = int((cat["p_seragam"] < ALPHA).sum())
    st.write(f"Dari {len(cat)} kolom kategori, **{n_dev}** menyimpang dari sebaran seragam "
             f"pada p < {id_num(ALPHA, 2)}. Bila semua kolom sebenarnya seragam, sekitar "
             f"{id_num(ALPHA * len(cat), 1)} kolom akan tampak menyimpang hanya karena kebetulan.")
    show = cat.copy()
    for c in ["porsi_seragam", "porsi_min", "porsi_maks"]:
        show[c] = (show[c] * 100).round(2)
    show = show.rename(columns={"porsi_seragam": "porsi_seragam_%", "porsi_min": "porsi_min_%",
                                "porsi_maks": "porsi_maks_%"})
    show["p_seragam"] = show["p_seragam"].round(4)
    st.dataframe(show)
    pick = st.selectbox("Lihat sebaran satu kolom:", CAT_COLS, key="eda_cat_pick")
    st.bar_chart(df[pick].value_counts())
    source_note("uji chi-square terhadap sebaran seragam, dihitung dari hasil JOIN (MySQL).")

    # ---- 2. korelasi
    st.markdown("### 2. Korelasi antar variabel numerik")
    cs = correlation_summary(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rata-rata |r| Pearson", id_num(cs["mean_abs_r"]))
    c2.metric("Maks |r| Pearson", id_num(cs["max_abs_r"]))
    c3.metric("Maks |rho| Spearman", id_num(cs["max_abs_rho"]))
    st.write(f"Ada {len(NUM_ALL)} variabel numerik, jadi {cs['m']} pasangan. Pasangan terkuat: "
             f"`{cs['max_pair'][0]}` dengan `{cs['max_pair'][1]}`. "
             f"Pasangan dengan p < {id_num(ALPHA, 2)} tanpa koreksi: **{cs['n_p05']}** "
             f"(harapan karena kebetulan sekitar {id_num(cs['expected_chance'], 1)}); "
             f"setelah koreksi Bonferroni: **{cs['n_p05_bonf']}**. "
             f"Patokan kasar 1,96/akar(n) = {id_num(cs['rule_of_thumb'])}: korelasi di bawah ini "
             f"praktis tidak bisa dibedakan dari nol pada ukuran data ini.")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(cs["pear"].values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NUM_ALL)))
    ax.set_xticklabels(NUM_ALL, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(NUM_ALL)))
    ax.set_yticklabels(NUM_ALL, fontsize=8)
    for i in range(len(NUM_ALL)):
        for j in range(len(NUM_ALL)):
            ax.text(j, i, "%.2f" % cs["pear"].values[i, j], ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Korelasi Pearson")
    ax.set_title("Korelasi Pearson (skala tetap -1 sampai 1)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("5 pasangan |r| terbesar"):
        st.dataframe(cs["pairs"].head(5)[["var_1", "var_2", "pearson_r", "p", "p_bonferroni"]]
                     .round(4), hide_index=True)
    source_note("korelasi Pearson/Spearman dan uji pearsonr dihitung dari hasil JOIN (MySQL); "
                "koreksi Bonferroni = p dikali jumlah pasangan.")

    # ---- 3. fitur vs target (dari berkas notebook)
    st.markdown("### 3. Hubungan tiap fitur dengan target")
    assoc = read_csv_fig("asosiasi_fitur_target.csv")
    if assoc is None:
        st.warning("Berkas figures/asosiasi_fitur_target.csv tidak ditemukan.")
    else:
        m = len(assoc)
        st.write(f"Dari {m} uji (satu per fitur): p < {id_num(ALPHA, 2)} tanpa koreksi pada "
                 f"**{int((assoc['p'] < ALPHA).sum())}** uji (harapan karena kebetulan sekitar "
                 f"{id_num(ALPHA * m, 1)}); setelah Bonferroni pada "
                 f"**{int((assoc['p_bonferroni'] < ALPHA).sum())}** uji. "
                 f"Ukuran efek terbesar: {id_num(assoc['efek'].max())} "
                 f"({assoc.loc[assoc['efek'].idxmax(), 'fitur']}).")
        st.dataframe(assoc.head(12)[["fitur", "uji", "p", "p_bonferroni", "efek", "dipakai_di"]]
                     .round(4), hide_index=True)
        st.caption("Menampilkan 12 fitur dengan p terkecil.")
        st.info("\"Tidak ada bukti hubungan\" tidak sama dengan \"terbukti tidak ada hubungan\", "
                "dan uji satu per satu tidak menangkap interaksi antar fitur.")
    source_note("berkas figures/asosiasi_fitur_target.csv (hasil notebook Tahap 3; "
                "Kruskal-Wallis untuk numerik, chi-square untuk kategori dan skill).")

    # ---- 4. skill
    st.markdown("### 4. Skill (multi-hot) dan kaitannya dengan judul pekerjaan")
    share = skill_share(skill_matrix)
    st.write(f"Porsi karyawan yang memiliki tiap skill berkisar {id_num(share.min(), 1)} % "
             f"sampai {id_num(share.max(), 1)} %.")
    st.bar_chart(share)
    per_emp = skill_matrix.sum(axis=1).value_counts().sort_index()
    st.write("Jumlah karyawan menurut banyaknya skill:")
    st.dataframe(per_emp.rename("jumlah karyawan").to_frame().T)
    sk, m_sk = skill_vs_title(df, skill_matrix)
    st.write(f"Uji keterkaitan tiap skill dengan judul pekerjaan ({m_sk} uji chi-square): "
             f"p < {id_num(ALPHA, 2)} tanpa koreksi pada **{int((sk['p'] < ALPHA).sum())}** skill "
             f"(harapan karena kebetulan sekitar {id_num(ALPHA * m_sk, 1)}); setelah Bonferroni "
             f"**{int((sk['p_bonferroni'] < ALPHA).sum())}**.")
    with st.expander("Tabel uji skill vs judul pekerjaan"):
        st.dataframe(sk.round(4), hide_index=True)
    source_note("dihitung dari hasil JOIN dan tabel employee_skills (MySQL).")


# ================================================================ Bagian 2: hasil model
# Semua angka dibaca dari berkas figures/ (hasil notebook Tahap 3). Dashboard tidak melatih model.
@st.cache_data(show_spinner=False)
def read_json_fig(name):
    path = FIG_DIR / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def chance_level():
    """Peluang tebakan acak untuk kelas seimbang: 1 dibagi jumlah kelas (definisi, bukan hasil)."""
    return 1 / len(CLASS_ORDER)


def comparison_table(comp):
    return comp.rename(columns={comp.columns[0]: "model"}).set_index("model")


def ci_covers_chance(t):
    ch = chance_level()
    return (t["acc_ci95_low"] <= ch) & (ch <= t["acc_ci95_high"])


def confusion_stats(cm):
    cm = np.asarray(cm, dtype=float)
    guess = cm.sum(axis=0)
    return pd.DataFrame({"sebenarnya": cm.sum(axis=1).astype(int),
                         "tebakan": guess.astype(int),
                         "tebakan_%": guess / guess.sum() * 100,
                         "recall": np.diag(cm) / cm.sum(axis=1)}, index=CLASS_ORDER)


def fold_table(comp_json):
    a = np.array(comp_json["f1_fold_A"], dtype=float)
    b = np.array(comp_json["f1_fold_B"], dtype=float)
    t = pd.DataFrame({"lipatan": np.arange(1, len(a) + 1), "F1_A": a, "F1_B": b, "B-A": b - a})
    return t, float((b - a).mean()), float((b - a).std(ddof=1))


def test_rows(res):
    rows = []
    for sc in ["A", "B"]:
        p = res[sc]["binom_p_vs_third"]
        rows.append({"uji": f"Skenario {sc} vs tebakan acak (binomial)", "p": p,
                     "kesimpulan": "tidak signifikan" if p >= ALPHA else "signifikan"})
    c = res["comparison"]
    p = c["mcnemar_p"]
    rows.append({"uji": (f"A vs B pada baris uji yang sama (McNemar eksak; "
                         f"A benar-B salah = {c['mcnemar_b_Abenar_Bsalah']}, "
                         f"A salah-B benar = {c['mcnemar_c_Asalah_Bbenar']})"),
                 "p": p, "kesimpulan": "tidak signifikan" if p >= ALPHA else "signifikan"})
    return pd.DataFrame(rows)


def permutation_summary(pi):
    pi = pi.rename(columns={pi.columns[0]: "fitur"})
    n = len(pi)
    k = int(pi["melebihi_2sd"].sum())
    return pi, n, k, n * float(stats.norm.sf(2))


def probe_summary(mdi, scenario):
    sub = (mdi[(mdi["skenario"] == scenario) & (mdi["model"] == "dengan_probe_acak")]
           .sort_values("mdi", ascending=False).reset_index(drop=True))
    if "probe_acak" not in set(sub["fitur"]):
        return None
    sub["peringkat"] = np.arange(1, len(sub) + 1)
    pr = sub[sub["fitur"] == "probe_acak"].iloc[0]
    return sub, int(pr["peringkat"]), len(sub), float(pr["mdi"])


def plot_accuracy_ci(t):
    names = list(t.index)
    acc, lo, hi = t["accuracy"].values, t["acc_ci95_low"].values, t["acc_ci95_high"].values
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.errorbar(range(len(names)), acc, yerr=[acc - lo, hi - acc], fmt="o", capsize=6)
    ax.axhline(chance_level(), linestyle="--", linewidth=1,
               label=f"tebakan acak (1/{len(CLASS_ORDER)})")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Akurasi data uji (interval 95 % Wilson)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_cm(cm, title):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_yticks(range(len(CLASS_ORDER)))
    ax.set_yticklabels(CLASS_ORDER)
    ax.set_xlabel("Tebakan")
    ax.set_ylabel("Sebenarnya")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color=_cm_text_color(cm[i, j], cm.min(), cm.max()))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _cm_text_color(v, lo, hi):
    """Putih hanya bila sel gelap menurut skala warna (bukan menurut nilai mutlak)."""
    frac = (v - lo) / (hi - lo) if hi > lo else 0.0
    return "white" if frac > 0.5 else "black"


def plot_perm(pi, title, topn=10):
    top = pi.head(topn).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.barh(top["fitur"], top["turun_akurasi"], xerr=top["sd"], capsize=3)
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_xlabel("Rata-rata penurunan akurasi saat diacak (+/- sd)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_mdi_probe(sub, title, topn=12):
    top = sub.head(topn).iloc[::-1]
    colors = ["#E4572E" if f == "probe_acak" else "#4C78A8" for f in top["fitur"]]
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.barh(top["fitur"], top["mdi"] * 100, color=colors)
    ax.set_xlabel("MDI (%), merah = fitur acak murni")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def tab_hasil(res, comp_raw):
    st.subheader("Hasil model: baseline vs Skenario A vs Skenario B")
    if res is None or comp_raw is None:
        st.warning("Berkas hasil tidak ditemukan di folder figures/ (ringkasan_tahap3.json dan "
                   "perbandingan_A_B.csv). Jalankan notebook Tahap 3 sampai sel 23.")
        return
    n_test = res["A"]["n_test"]
    st.write(f"**Skenario A** memakai karakteristik pekerjaan saja; **Skenario B** menambahkan tiga "
             f"indikator proyeksi (`job_growth_2030`, `future_demand_score`, "
             f"`ai_replacement_risk`). Keduanya dievaluasi satu kali pada {n_test} baris data uji "
             f"yang sama.")
    t = comparison_table(comp_raw)
    covers = ci_covers_chance(t)
    ch = chance_level()
    if bool(covers.all()):
        st.info(f"Pada semua model, interval kepercayaan 95 % akurasi mencakup tebakan acak "
                f"({id_num(ch)}). Artinya tidak ada model yang terbukti berbeda dari tebakan acak.")
    else:
        out = ", ".join(t.index[~covers])
        st.warning(f"Interval akurasi tidak mencakup {id_num(ch)} pada: {out}. Lihat tabel.")
    spread = float(t["accuracy"].max() - t["accuracy"].min())
    narrow = float((t["acc_ci95_high"] - t["acc_ci95_low"]).min())
    st.write(f"Rentang akurasi antar keempat model: {id_num(spread)}; lebar interval 95 % "
             f"terkecil: {id_num(narrow)}. Selisih antar model yang lebih kecil daripada lebar "
             f"interval tidak dapat diklaim sebagai perbedaan.")
    st.markdown("**Metrik pada data uji**")
    st.dataframe(t.round(4))
    st.caption("Presisi, recall, dan F1 adalah rata-rata makro (tiap kelas berbobot sama). F1 "
               "Dummy most_frequent rendah karena ia hanya menebak satu kelas; pembanding F1 yang "
               "adil adalah Dummy stratified atau tebakan acak, bukan Dummy most_frequent.")
    source_note("berkas figures/perbandingan_A_B.csv (notebook Tahap 3, sel 19).")
    show_fig(plot_accuracy_ci(t))

    st.markdown("**Uji statistik**")
    st.dataframe(test_rows(res).assign(p=lambda d: d["p"].round(4)), hide_index=True)
    source_note("berkas figures/ringkasan_tahap3.json (binom_p_vs_third dan comparison). "
                "Ambang p memakai konvensi 0,05; belum dikoreksi untuk beberapa uji.")

    st.markdown("**Confusion matrix (data uji)**")
    c1, c2 = st.columns(2)
    for col, sc in zip([c1, c2], ["A", "B"]):
        with col:
            show_fig(plot_cm(res[sc]["confusion_matrix"], f"Skenario {sc}"))
            st.dataframe(confusion_stats(res[sc]["confusion_matrix"]).round(3))
    st.caption("Bila model tidak menemukan pola, tebakannya menyebar ke semua kelas dan recall tiap "
               "kelas mendekati porsi tebakan kelas itu (kolom tebakan_%, dalam persen; recall dalam "
               "pecahan 0 sampai 1).")
    source_note("berkas figures/ringkasan_tahap3.json (confusion_matrix); tabel dihitung dari matriks itu.")

    st.markdown("**F1 makro per lipatan CV (kombinasi terbaik tiap skenario, lipatan sama)**")
    ft, mean_d, sd_d = fold_table(res["comparison"])
    st.dataframe(ft.round(4), hide_index=True)
    st.write(f"Rata-rata selisih B - A: {id_num(mean_d)}; simpangan baku selisih: {id_num(sd_d)}. "
             f"Deskriptif saja: lipatan CV saling bergantung sehingga tidak dibuat uji hipotesis.")
    source_note("berkas figures/ringkasan_tahap3.json (comparison.f1_fold_A dan f1_fold_B).")

    sens = res.get("sensitivity")
    st.markdown("**Analisis sensitivitas (pasca-hoc)**")
    if sens is None:
        st.warning("Bagian sensitivity tidak ada di ringkasan_tahap3.json.")
    else:
        st.write(f"Analisis ini **ditambahkan setelah** melihat hasil McNemar, sehingga bersifat "
                 f"eksploratori. Pengaturan model sama untuk A dan B ({sens['params']}), "
                 f"{sens['folds']} lipatan pada seluruh data.")
        st.dataframe(pd.DataFrame(
            {"akurasi_rata2": [sens["A_accuracy_mean"], sens["B_accuracy_mean"]],
             "F1_makro_rata2": [sens["A_f1_mean"], sens["B_f1_mean"]]},
            index=["Skenario A", "Skenario B"]).round(4))
        st.write(f"p selisih B - A (uji-t terkoreksi Nadeau-Bengio): akurasi "
                 f"{fmt_p(sens['diff_acc_p'])}; F1 makro {fmt_p(sens['diff_f1_p'])}.")
    source_note("berkas figures/ringkasan_tahap3.json (sensitivity; notebook Tahap 3, sel 21).")

    with st.expander("Pengaturan terbaik hasil tuning dan skor CV (bukan performa model)"):
        st.write("Skor CV terbaik berasal dari memilih yang terbaik di antara banyak kombinasi, "
                 "sehingga cenderung optimistis. Performa model dilaporkan dari data uji di atas.")
        def _fmt(v):
            if v is None:
                return "tanpa batas"
            return str(int(v)) if float(v).is_integer() else str(v)
        st.dataframe(pd.DataFrame({
            sc: {**{k: _fmt(v) for k, v in res[sc]["best_params"].items()},
                 "cv_f1_macro_terbaik": "%.4f" % res[sc]["cv_f1_macro_best"]}
            for sc in ["A", "B"]}))


def tab_importance(pi_A, pi_B, mdi):
    st.subheader("Feature importance")
    st.write("Dua cara dipakai karena satu cara saja menyesatkan. Tab ini **tidak** menyajikan "
             "daftar \"fitur paling berpengaruh\" karena kontrol fitur acak menunjukkan peringkat "
             "semacam itu tidak bermakna pada data ini.")

    st.markdown("### 1. Permutation importance (data uji)")
    st.write("Satu kolom diacak, lalu dilihat seberapa turun akurasi. Nilai di sekitar nol berarti "
             "fitur itu tidak dipakai model secara berguna.")
    if pi_A is None or pi_B is None:
        st.warning("Berkas permutation_importance_A.csv / _B.csv tidak ditemukan.")
    else:
        c1, c2 = st.columns(2)
        for col, sc, pi in zip([c1, c2], ["A", "B"], [pi_A, pi_B]):
            pi, n, k, exp = permutation_summary(pi)
            with col:
                show_fig(plot_perm(pi, f"Skenario {sc}: 10 penurunan terbesar"))
                st.write(f"Fitur yang penurunannya melebihi 2 simpangan baku: **{k} dari {n}** "
                         f"(harapan karena kebetulan sekitar {id_num(exp, 1)}).")
                if k:
                    st.dataframe(pi[pi["melebihi_2sd"]][["fitur", "turun_akurasi", "sd"]].round(4),
                                 hide_index=True)
        st.caption("Bila hanya satu atau dua fitur melewati ambang pada puluhan fitur, itu sebanding "
                   "dengan yang diharapkan dari kebetulan; perlakukan sebagai pengamatan "
                   "eksploratori, bukan temuan.")
    source_note("berkas figures/permutation_importance_A.csv dan _B.csv (notebook Tahap 3, sel 22).")

    st.markdown("### 2. MDI dengan kontrol fitur acak")
    st.write("MDI (mean decrease in impurity) adalah importance bawaan Random Forest dan bias "
             "terhadap fitur kontinu. Karena itu ditambahkan satu kolom angka acak murni "
             "(`probe_acak`): bila fitur asli tidak lebih penting daripadanya, peringkat MDI hanyalah "
             "artefak.")
    if mdi is None:
        st.warning("Berkas mdi_importance.csv tidak ditemukan.")
        return
    c1, c2 = st.columns(2)
    for col, sc in zip([c1, c2], ["A", "B"]):
        ps = probe_summary(mdi, sc)
        with col:
            if ps is None:
                st.warning(f"Tidak ada baris probe untuk Skenario {sc}.")
                continue
            sub, rank, n, val = ps
            show_fig(plot_mdi_probe(sub, f"Skenario {sc}: MDI dengan fitur acak"))
            st.write(f"`probe_acak`: MDI {id_num(val * 100, 2)} %, peringkat **{rank} dari {n}** fitur.")
            if sc == "B":
                ind = sub[sub["fitur"].isin(NUM_B_EXTRA)][["fitur", "mdi", "peringkat"]].copy()
                ind["mdi"] = (ind["mdi"] * 100).round(2)
                ind = ind.rename(columns={"mdi": "mdi_%"})
                st.write("Tiga indikator proyeksi pada model yang sama:")
                st.dataframe(ind, hide_index=True)
    source_note("berkas figures/mdi_importance.csv (baris model = dengan_probe_acak; MDI "
                "dijumlahkan per fitur asal, one-hot digabung).")


def tab_metode(res, info, env, tuning):
    st.subheader("Metode dan keterbatasan")
    st.markdown("### Alur singkat")
    n_total = int(info["n_employees"])
    n_test = res["A"]["n_test"] if res else None
    lines = [
        "Data dibaca dari MySQL (JOIN enam tabel acuan); skill dipecah menjadi kolom multi-hot "
        "dari tabel penghubung many-to-many.",
        "`employee_id`, `performance_score`, `job_satisfaction`, kolom `*_id`, dan kolom rank "
        "tidak dipakai sebagai fitur.",
        "Encoding (one-hot untuk nominal, ordinal dengan urutan eksplisit) berada di dalam "
        "Pipeline sehingga hanya belajar dari data latih.",
        "Random Forest tanpa scaling (pohon tidak terpengaruh skala fitur); baseline "
        "DummyClassifier.",
    ]
    if n_test is not None:
        lines.insert(2, f"Pembagian berstrata: {n_total - n_test} baris latih dan {n_test} baris uji "
                        f"(dihitung dari jumlah baris di MySQL dan n_test pada berkas hasil).")
    if tuning is not None:
        folds = [c for c in tuning.columns if c.startswith("split") and c.endswith("_test_f1_macro")]
        lines.append(f"Tuning terbatas: {len(tuning)} kombinasi hiperparameter x {len(folds)} lipatan "
                     f"CV berstrata, kriteria F1 makro, pada data latih saja.")
    for ln in lines:
        st.markdown("- " + ln)
    source_note("MySQL dan berkas figures/ (ringkasan_tahap3.json, tuning_skenario_A.csv bila ada).")

    if env:
        st.markdown("### Lingkungan perangkat lunak")
        st.dataframe(pd.DataFrame({"versi": {k: str(v) for k, v in env.items()}}))
        source_note("berkas figures/lingkungan.json atau lingkungan.json di folder aplikasi.")

    st.markdown("### Keterbatasan")
    for ln in [
        "Dataset **diduga** sintetis (korelasi mendekati nol, kategori hampir seragam, skill tidak "
        "terkait judul pekerjaan). Ini dugaan dari pola data, bukan pernyataan penyedia dataset.",
        "\"Tidak ada bukti hubungan\" bukan \"terbukti tidak ada hubungan\"; uji satu per satu tidak "
        "menangkap interaksi antar fitur.",
        "Evaluasi utama memakai satu data uji; selisih kecil pada satu pembagian dapat berasal dari "
        "derau. Karena itu ditampilkan interval kepercayaan.",
        "Analisis sensitivitas ditambahkan setelah melihat hasil McNemar, jadi bersifat "
        "eksploratori (pasca-hoc).",
        "Satuan `job_growth_2030` tidak diketahui; skala skor hanya disimpulkan dari rentang nilai.",
        "Tidak ada validasi pada data eksternal.",
        "Dashboard ini bukan alat prediksi perekrutan dan tidak boleh dipakai untuk keputusan "
        "perekrutan.",
    ]:
        st.markdown("- " + ln)


# ================================================================ halaman utama
def main():
    st.set_page_config(page_title="Tren Perekrutan: Dashboard Hasil Riset", layout="wide")
    st.title("Klasifikasi Tren Perekrutan dengan Random Forest")
    st.caption("Dashboard transparansi hasil penelitian. Ini bukan alat prediksi perekrutan: "
               "tab 1-5 hanya menampilkan data dan hasil evaluasi apa adanya. Tab 6 (Proyek 2) "
               "mengelola observasi baru di database terpisah, dan tab 7 melatih ulang model dengan "
               "observasi itu untuk menunjukkan perubahan performa; keduanya tidak mengubah hasil artikel.")

    with st.sidebar:
        st.header("Pengaturan")
        if st.button("Muat ulang data dari MySQL"):
            st.cache_data.clear()
            st.rerun()
        st.caption("Kata sandi MySQL dibaca dari variabel lingkungan DB_PASSWORD "
                   "(kosong untuk root Laragon bawaan).")

    try:
        df_raw, skills_long, info = load_from_mysql()
    except Exception as e:  # noqa: BLE001 - tampilkan pesan yang bisa ditindaklanjuti
        st.error("Gagal membaca data dari MySQL.")
        hint = connection_hint(e)
        if hint:
            st.info(hint)
        with st.expander("Detail galat"):
            st.code(str(e))
        st.stop()

    df, skill_matrix, n_no_skill = prepare_frames(df_raw, skills_long)
    q = quality_summary(df, skill_matrix, n_no_skill)

    res = read_json_fig("ringkasan_tahap3.json")
    comp_raw = read_csv_fig("perbandingan_A_B.csv")
    pi_A = read_csv_fig("permutation_importance_A.csv")
    pi_B = read_csv_fig("permutation_importance_B.csv")
    mdi = read_csv_fig("mdi_importance.csv")
    tuning = read_csv_fig("tuning_skenario_A.csv")
    env = read_json_fig("lingkungan.json")
    if env is None and (Path(__file__).resolve().parent / "lingkungan.json").exists():
        with open(Path(__file__).resolve().parent / "lingkungan.json", encoding="utf-8") as f:
            env = json.load(f)

    t1, t2, t3, t4, t5, t6, t7 = st.tabs(["Ringkasan dan kualitas data", "EDA", "Hasil model",
                                          "Feature importance", "Metode dan keterbatasan",
                                          "Kelola observasi baru", "Pelatihan ulang"])
    with t1:
        tab_ringkasan(df, skill_matrix, q, info)
    with t2:
        tab_eda(df, skill_matrix)
    with t3:
        tab_hasil(res, comp_raw)
    with t4:
        tab_importance(pi_A, pi_B, mdi)
    with t5:
        tab_metode(res, info, env, tuning)
    with t6:
        tab_kelola_observasi(get_engine_crud, load_referensi)
    with t7:
        tab_latih_ulang(get_engine, get_engine_crud, FIG_DIR)


if __name__ == "__main__":
    main()
