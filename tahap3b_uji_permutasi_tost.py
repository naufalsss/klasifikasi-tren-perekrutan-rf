# -*- coding: utf-8 -*-
"""
Tahap 3B (tambahan): uji permutasi label, uji ekuivalensi TOST, dan analisis daya uji.

Tujuan: memperkuat kesimpulan "tidak ditemukan sinyal yang terdeteksi" dengan tiga
pertanyaan yang BERBEDA dari uji binomial di Tahap 3:
  1) Uji permutasi label: apakah akurasi data uji model asli lebih tinggi daripada
     akurasi model yang dilatih pada label yang sengaja diacak (tanpa hubungan fitur-target)?
  2) TOST (two one-sided tests): apakah akurasi dapat dinyatakan SETARA dengan tebakan acak 1/3
     dalam margin +/- DELTA yang ditetapkan SEBELUM skrip dijalankan?
  3) Analisis daya: selisih akurasi terkecil dari 1/3 yang masih dapat dideteksi dengan
     n uji = 600 (daya 80%, alfa 0,05).

Aturan: skrip ini hanya MEMBACA MySQL, memakai data, split, fitur, encoding, dan
hiperparameter terbaik yang SAMA dengan Tahap 3 (random_state = 42), dan tidak mengubah
apa pun di Tahap 3. Semua angka untuk artikel diambil dari keluaran yang Anda jalankan.

Cara pakai (satu folder dengan common.py dan folder figures/ dari Tahap 3):
    python tahap3b_uji_permutasi_tost.py              # penuh: 200 permutasi per skenario
    python tahap3b_uji_permutasi_tost.py --n-perm 20  # uji coba cepat (JANGAN dilaporkan)
Password MySQL dari variabel lingkungan DB_PASSWORD (sama seperti Tahap 2).
"""
import argparse
import json
import os
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.getcwd())
from common import make_engine, fetch_df, scalar   # noqa: E402  (sama dengan notebook Tahap 3)

import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------- parameter (tetapkan di sini, SEBELUM menjalankan)
RANDOM_STATE = 42
SEED_PERMUTASI = 20261118      # benih pengacakan label; ditetapkan sebelum melihat hasil
P0 = 1 / 3                      # akurasi tebakan acak (3 kelas seimbang)
DELTA_UTAMA = 0.05              # margin ekuivalensi utama: +/- 5 poin persentase (ditetapkan sebelumnya)
DELTA_SENSITIVITAS = [0.03, 0.05, 0.07]   # hanya untuk menunjukkan kepekaan terhadap pilihan margin
ALFA = 0.05
DAYA_TARGET = 0.80
FIG_DIR = "figures"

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

TARGET = "hiring_trend"
NOMINAL_COLS = ["job_title", "industry", "country"]
ORDINAL_COLS = ["education_level", "company_size", "remote_work_possibility",
                "automation_level", "ai_tool_usage", "upskilling_needed"]
ORDINAL_ORDER = {
    "education_level": ["High School", "Bachelor", "Master", "PhD"],
    "company_size": ["Startup", "Medium", "Enterprise"],
    "remote_work_possibility": ["No", "Hybrid", "Yes"],
    "automation_level": ["Low", "Medium", "High"],
    "ai_tool_usage": ["Low", "Moderate", "High"],
    "upskilling_needed": ["No", "Yes"],
}
NUM_A = ["years_experience", "average_salary_usd", "work_hours_per_week"]
NUM_B_EXTRA = ["job_growth_2030", "future_demand_score", "ai_replacement_risk"]
CAT_COLS = NOMINAL_COLS + ORDINAL_COLS
SCENARIO_NUM = {"A": NUM_A, "B": NUM_A + NUM_B_EXTRA}


# ----------------------------------------------------------------- data (sama dengan Tahap 3)
def load_data():
    args = SimpleNamespace(
        host=os.environ.get("DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "root"),
        database=os.environ.get("DB_NAME", "ai_jobs_hiring_trend"),
    )
    engine = make_engine(args)
    with engine.connect() as conn:
        n_emp = int(scalar(conn, "SELECT COUNT(*) FROM employees"))
        n_pairs = int(scalar(conn, "SELECT COUNT(*) FROM employee_skills"))
        df = fetch_df(conn, FEATURE_QUERY)
        skills_long = fetch_df(conn, SKILL_QUERY)

    for c in ["years_experience", "average_salary_usd", "work_hours_per_week",
              "job_growth_2030", "education_rank", "company_size_rank"]:
        df[c] = df[c].astype(int)
    for c in ["future_demand_score", "ai_replacement_risk", "performance_score", "job_satisfaction"]:
        df[c] = df[c].astype(float)
    for c in CAT_COLS + [TARGET]:
        df[c] = df[c].astype(str)
    df = df.set_index("employee_id")
    for c, order in ORDINAL_ORDER.items():
        assert set(df[c].unique()) == set(order), f"Kategori {c} tidak cocok"

    skill_matrix = pd.crosstab(skills_long["employee_id"], skills_long["skill_name"]).clip(upper=1)
    skill_matrix = skill_matrix.reindex(df.index)
    assert int(skill_matrix.isna().any(axis=1).sum()) == 0, "Ada karyawan tanpa baris skill"
    skill_matrix = skill_matrix.astype(int)
    assert len(df) == n_emp, "Jumlah baris df != tabel employees"
    assert int(skill_matrix.values.sum()) == n_pairs, "Jumlah angka 1 multi-hot != pasangan di MySQL"
    return df, skill_matrix


def make_X(df, skill_matrix, scenario):
    cols = NOMINAL_COLS + ORDINAL_COLS + SCENARIO_NUM[scenario]
    X = df[cols].copy()
    for c in NOMINAL_COLS + ORDINAL_COLS:
        X[c] = X[c].astype(object)
    X = X.join(skill_matrix.add_prefix("skill_"))
    X.columns = pd.Index(list(X.columns), dtype=object)
    return X


def build_pipeline(scenario, skill_feats, n_jobs, **rf_params):
    pre = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
         ("ordinal", OrdinalEncoder(categories=[ORDINAL_ORDER[c] for c in ORDINAL_COLS]), ORDINAL_COLS),
         ("num", "passthrough", SCENARIO_NUM[scenario]),
         ("skills", "passthrough", skill_feats)],
        remainder="drop", verbose_feature_names_out=False)
    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=n_jobs, **rf_params)
    return Pipeline([("prep", pre), ("rf", rf)])


def load_best_params(scenario):
    """Hiperparameter terbaik dari Tahap 3 (figures/hasil_skenario_X.json), bukan ditebak ulang."""
    path = os.path.join(FIG_DIR, f"hasil_skenario_{scenario}.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    p = {k.replace("rf__", ""): v for k, v in d["best_params"].items()}
    return p, float(d["test"]["accuracy"]), float(d["test"]["f1_macro"])


# ----------------------------------------------------------------- 1) uji permutasi label
def uji_permutasi(scenario, Xtr, Xte, y_train, y_test, skill_feats, params, acc_ref, f1_ref, n_perm, n_jobs):
    model = build_pipeline(scenario, skill_feats, n_jobs, **params).fit(Xtr, y_train)
    pred = model.predict(Xte)
    acc_obs = float(accuracy_score(y_test, pred))
    f1_obs = float(f1_score(y_test, pred, average="macro", zero_division=0))
    cocok = abs(acc_obs - acc_ref) < 1e-6 and abs(f1_obs - f1_ref) < 1e-6
    print(f"  [Skenario {scenario}] akurasi uji ulang {acc_obs:.4f} | F1 makro {f1_obs:.4f} | "
          f"Tahap 3: {acc_ref:.4f} / {f1_ref:.4f} -> {'COCOK (reproduksi OK)' if cocok else 'BEDA, periksa lingkungan/data!'}")

    rng = np.random.default_rng(SEED_PERMUTASI + (0 if scenario == "A" else 1))
    accs, f1s = np.empty(n_perm), np.empty(n_perm)
    t0 = time.time()
    for b in range(n_perm):
        y_perm = rng.permutation(y_train.values)             # putus hubungan fitur-target
        m = build_pipeline(scenario, skill_feats, n_jobs, **params).fit(Xtr, y_perm)
        pr = m.predict(Xte)                                  # uji pada label ASLI data uji
        accs[b] = accuracy_score(y_test, pr)
        f1s[b] = f1_score(y_test, pr, average="macro", zero_division=0)
        if b == 2:
            est = (time.time() - t0) / 3 * n_perm / 60
            print(f"    perkiraan waktu Skenario {scenario}: ~{est:.1f} menit")
    p_acc = (1 + int((accs >= acc_obs - 1e-12).sum())) / (1 + n_perm)
    p_f1 = (1 + int((f1s >= f1_obs - 1e-12).sum())) / (1 + n_perm)
    pd.DataFrame({"akurasi_null": accs, "f1_makro_null": f1s}).to_csv(
        os.path.join(FIG_DIR, f"permutasi_null_{scenario}.csv"), index=False)
    return {"akurasi_obs": acc_obs, "f1_makro_obs": f1_obs, "reproduksi_cocok": bool(cocok),
            "n_perm": int(n_perm), "p_akurasi": float(p_acc), "p_f1_makro": float(p_f1),
            "null_akurasi_mean": float(accs.mean()), "null_akurasi_sd": float(accs.std(ddof=1)),
            "null_akurasi_q025": float(np.quantile(accs, 0.025)),
            "null_akurasi_q975": float(np.quantile(accs, 0.975)),
            "null_akurasi_maks": float(accs.max()), "params": params}, accs


# ----------------------------------------------------------------- 2) TOST ekuivalensi (binomial eksak)
def tost_binomial(k, n, p0, delta, alfa=ALFA):
    lo, hi = p0 - delta, p0 + delta
    p_bawah = stats.binomtest(k, n, lo, alternative="greater").pvalue   # H0: p <= batas bawah
    p_atas = stats.binomtest(k, n, hi, alternative="less").pvalue       # H0: p >= batas atas
    ci90 = stats.binomtest(k, n).proportion_ci(confidence_level=1 - 2 * alfa, method="wilson")
    p_tost = max(p_bawah, p_atas)
    return {"delta": delta, "batas": [lo, hi], "p_bawah": float(p_bawah), "p_atas": float(p_atas),
            "p_tost": float(p_tost), "ekuivalen": bool(p_tost < alfa),
            "ci90_wilson": [float(ci90.low), float(ci90.high)]}


# ----------------------------------------------------------------- 3) daya uji (binomial eksak)
def daya_uji(n, p0, alfa=ALFA, target=DAYA_TARGET):
    ks = np.arange(n + 1)
    pv = np.array([stats.binomtest(int(k), n, p0).pvalue for k in ks])
    tolak = pv <= alfa
    k_kritis = int(ks[tolak & (ks / n > p0)].min())
    mde = None
    for p1 in np.arange(p0 + 0.0005, 0.80, 0.0005):
        if stats.binom.pmf(ks, n, p1)[tolak].sum() >= target:
            mde = float(p1)
            break
    return {"n": int(n), "alfa": alfa, "daya_target": target,
            "akurasi_kritis_atas": k_kritis / n, "k_kritis_atas": k_kritis,
            "akurasi_terkecil_terdeteksi": mde, "selisih_terkecil_dari_1_per_3": None if mde is None else mde - p0}


def gambar_permutasi(hasil, null_by_sc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, sc in zip(axes, ["A", "B"]):
        ax.hist(null_by_sc[sc], bins=20, color="0.75", edgecolor="0.4")
        ax.axvline(hasil[sc]["akurasi_obs"], color="black", lw=1.6, label="Model asli")
        ax.axvline(P0, color="0.3", ls="--", lw=1, label="Tebakan acak 1/3")
        ax.set_title(f"Skenario {sc}  (p = {hasil[sc]['p_akurasi']:.3f})", fontsize=9)
        ax.set_xlabel("Akurasi data uji", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Jumlah permutasi", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "uji_permutasi_label.png")
    fig.savefig(path, dpi=300)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200, help="jumlah permutasi per skenario (default 200)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="inti CPU untuk Random Forest (default semua)")
    a = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    print("scikit-learn", sklearn.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)
    if a.n_perm < 200:
        print("PERINGATAN: n-perm < 200 hanya untuk uji coba; jangan laporkan hasilnya di artikel.")

    df, skill_matrix = load_data()
    skill_feats = ["skill_" + s for s in skill_matrix.columns]
    y = df[TARGET].astype(object)
    pos_train, pos_test = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    y_train, y_test = y.iloc[pos_train], y.iloc[pos_test]
    n_test = len(y_test)
    print(f"Data latih {len(y_train)} | data uji {n_test}")

    hasil, null_by_sc = {}, {}
    print("\n=== 1) Uji permutasi label (%d permutasi per skenario) ===" % a.n_perm)
    for sc in ["A", "B"]:
        X = make_X(df, skill_matrix, sc)
        params, acc_ref, f1_ref = load_best_params(sc)
        h, accs = uji_permutasi(sc, X.iloc[pos_train], X.iloc[pos_test], y_train, y_test,
                                skill_feats, params, acc_ref, f1_ref, a.n_perm, a.n_jobs)
        hasil[sc] = h
        null_by_sc[sc] = accs
        print(f"  Skenario {sc}: sebaran akurasi null rata-rata {h['null_akurasi_mean']:.4f} "
              f"(sd {h['null_akurasi_sd']:.4f}; 95% {h['null_akurasi_q025']:.4f}-{h['null_akurasi_q975']:.4f}; "
              f"maks {h['null_akurasi_maks']:.4f})")
        print(f"             p permutasi akurasi = {h['p_akurasi']:.4f} | p permutasi F1 makro = {h['p_f1_makro']:.4f} "
              f"(p terkecil yang mungkin = {1 / (1 + a.n_perm):.4f})")

    print("\n=== 2) TOST ekuivalensi akurasi terhadap 1/3 (binomial eksak, alfa = %.2f) ===" % ALFA)
    print("Margin utama +/-%.2f ditetapkan sebelum skrip dijalankan; margin lain hanya untuk kepekaan." % DELTA_UTAMA)
    tost = {}
    for sc in ["A", "B"]:
        k = int(round(hasil[sc]["akurasi_obs"] * n_test))
        tost[sc] = [tost_binomial(k, n_test, P0, d) for d in DELTA_SENSITIVITAS]
        for t in tost[sc]:
            tanda = "  <-- UTAMA" if abs(t["delta"] - DELTA_UTAMA) < 1e-12 else ""
            print(f"  Skenario {sc} margin +/-{t['delta']:.2f} [{t['batas'][0]:.4f}; {t['batas'][1]:.4f}]: "
                  f"p TOST = {t['p_tost']:.4f} -> {'EKUIVALEN' if t['ekuivalen'] else 'tidak terbukti ekuivalen'} "
                  f"| CI 90% Wilson [{t['ci90_wilson'][0]:.4f}; {t['ci90_wilson'][1]:.4f}]{tanda}")

    print("\n=== 3) Analisis daya uji (uji binomial eksak dua sisi, n uji = %d) ===" % n_test)
    daya = daya_uji(n_test, P0)
    print(f"  Akurasi minimum agar uji menolak 1/3 (sisi atas): {daya['akurasi_kritis_atas']:.4f} "
          f"({daya['k_kritis_atas']} dari {n_test})")
    print(f"  Akurasi sebenarnya terkecil yang terdeteksi dengan daya {DAYA_TARGET:.0%}: "
          f"{daya['akurasi_terkecil_terdeteksi']:.4f} "
          f"(selisih {daya['selisih_terkecil_dari_1_per_3']:.4f} dari 1/3)")

    path_fig = gambar_permutasi(hasil, null_by_sc)
    out = {"catatan": "Dijalankan oleh pengguna; angka resmi artikel berasal dari berkas ini.",
           "n_perm": a.n_perm, "seed_permutasi": SEED_PERMUTASI, "random_state": RANDOM_STATE,
           "delta_utama": DELTA_UTAMA, "alfa": ALFA, "n_uji": int(n_test),
           "versi": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
           "permutasi": hasil, "tost": tost, "daya": daya, "gambar": path_fig}
    with open(os.path.join(FIG_DIR, "hasil_uji_permutasi_tost.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nTersimpan: figures/hasil_uji_permutasi_tost.json, figures/permutasi_null_A.csv, "
          "figures/permutasi_null_B.csv,", path_fig)


if __name__ == "__main__":
    main()
