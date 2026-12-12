# -*- coding: utf-8 -*-
"""
latih_ulang.py - pelatihan ulang Random Forest dengan observasi dari modul CRUD
(Proyek 2, P3 / L3). Pilihan dosen: HANYA menunjukkan perubahan performa.

Cara kerja satu kali pelatihan ulang:
  1) Baca data penelitian dari MySQL dengan query, fitur, dan pembagian data yang
     SAMA PERSIS dengan notebook resmi tahap3_pipeline_rf_v3.ipynb (random_state 42).
  2) Latih ulang model resmi pada 2.400 data latih dan cocokkan skornya dengan
     figures/hasil_skenario_X.json. Bila tidak cocok, proses DIHENTIKAN (tidak ada
     yang disimpan), karena perbandingan apa pun setelahnya tidak bisa dipercaya.
  3) Ambil observasi CRUD (hanya sumber data_nyata dan/atau simulasi; uji_manual
     tidak pernah ikut), keluarkan observasi yang fiturnya identik dengan baris data
     uji (mencegah kebocoran), lalu TAMBAHKAN ke data latih saja.
  4) Latih model baru dengan hiperparameter resmi, uji pada 600 data uji resmi yang
     sama, lalu bandingkan: akurasi, F1 makro, interval Wilson 95%, uji binomial vs
     1/3, dan uji McNemar eksak model baru vs model resmi.
     Kontrol keacakan: model resmi juga dilatih dengan 10 benih acak lain (43-52); rentang
     kontrol mencakup benih resmi 42 dan 10 benih lain. Random Forest
     itu acak, sehingga data latih yang berbeda sedikit saja sudah menghasilkan pohon dan
     prediksi yang berbeda. Perubahan akurasi model baru baru layak diperhatikan bila
     berada di luar rentang akurasi kontrol ini.
  5) Catat hasilnya di tabel riwayat_pelatihan (database ai_jobs_crud).

Yang TIDAK dilakukan: mengubah berkas figures/, menulis ke database penelitian,
memakai prediksi model sebagai label, atau memprediksi data baru.
Tidak mengimpor Streamlit, sehingga bisa dipakai dari CLI, dashboard, dan pytest.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sqlalchemy import text

# ------------------------------------------------------------------ konstanta (salinan notebook resmi)
RANDOM_STATE = 42
P0 = 1 / 3
TOLERANSI_REPRODUKSI = 1e-9
# Kontrol keacakan: model resmi dilatih ulang dengan benih lain (43, 44, ...) untuk melihat
# seberapa besar akurasi berubah HANYA karena keacakan Random Forest, tanpa data baru.
N_KONTROL_BENIH = 10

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
KELAS = ("Growing", "Stable", "Declining")
INT_COLS = ["years_experience", "average_salary_usd", "work_hours_per_week", "job_growth_2030"]
FLOAT_COLS = ["future_demand_score", "ai_replacement_risk"]

# Sumber observasi CRUD yang BOLEH ikut dilatih. uji_manual sengaja tidak ada.
SUMBER_BOLEH = ("data_nyata", "simulasi")

_KOLOM_OBS = (["observasi_id"] + CAT_COLS + INT_COLS + FLOAT_COLS + ["hiring_trend_2026"])


class LatihUlangError(Exception):
    """Kesalahan yang aman ditampilkan ke pengguna; tidak ada yang tersimpan."""


class ReproduksiGagal(LatihUlangError):
    """Model resmi yang dilatih ulang tidak menghasilkan skor yang sama dengan notebook."""


# ------------------------------------------------------------------ 1) data penelitian
def bentuk_data_penelitian(df_raw, skills_long, n_emp=None, n_pairs=None):
    """Ubah hasil dua query menjadi (df, skill_matrix) persis seperti sel 7-8 notebook."""
    df = df_raw.copy()
    for c in ["years_experience", "average_salary_usd", "work_hours_per_week",
              "job_growth_2030", "education_rank", "company_size_rank"]:
        df[c] = df[c].astype(int)
    for c in ["future_demand_score", "ai_replacement_risk", "performance_score", "job_satisfaction"]:
        df[c] = df[c].astype(float)
    for c in CAT_COLS + [TARGET]:
        df[c] = df[c].astype(str)
    df = df.set_index("employee_id")
    for c, order in ORDINAL_ORDER.items():
        if set(df[c].unique()) != set(order):
            raise LatihUlangError(f"Kategori {c} di database penelitian tidak sesuai urutan resmi.")

    skill_matrix = pd.crosstab(skills_long["employee_id"], skills_long["skill_name"]).clip(upper=1)
    skill_matrix = skill_matrix.reindex(df.index)
    if int(skill_matrix.isna().any(axis=1).sum()) != 0:
        raise LatihUlangError("Ada karyawan tanpa baris skill di database penelitian.")
    skill_matrix = skill_matrix.astype(int)
    if n_emp is not None and len(df) != n_emp:
        raise LatihUlangError("Jumlah baris data penelitian tidak sama dengan tabel employees.")
    if n_pairs is not None and int(skill_matrix.values.sum()) != n_pairs:
        raise LatihUlangError("Jumlah angka 1 multi-hot tidak sama dengan pasangan di MySQL.")
    return df, skill_matrix


def muat_data_penelitian(engine_penelitian):
    """HANYA SELECT pada database penelitian."""
    with engine_penelitian.connect() as conn:
        n_emp = int(conn.execute(text("SELECT COUNT(*) FROM employees")).scalar())
        n_pairs = int(conn.execute(text("SELECT COUNT(*) FROM employee_skills")).scalar())
        df_raw = _ke_df(conn.execute(text(FEATURE_QUERY)))
        skills_long = _ke_df(conn.execute(text(SKILL_QUERY)))
    return bentuk_data_penelitian(df_raw, skills_long, n_emp, n_pairs)


def _ke_df(res):
    cols = list(res.keys())
    return pd.DataFrame([tuple(r) for r in res.fetchall()], columns=cols)


# ------------------------------------------------------------------ 2) observasi CRUD
def periksa_sumber(sumber):
    """Daftar sumber harus tidak kosong dan hanya berisi data_nyata/simulasi."""
    sumber = list(dict.fromkeys(sumber or []))
    if not sumber:
        raise LatihUlangError("Pilih minimal satu sumber observasi (data_nyata atau simulasi).")
    salah = [s for s in sumber if s not in SUMBER_BOLEH]
    if salah:
        raise LatihUlangError("Sumber tidak boleh dipakai untuk pelatihan: " + ", ".join(map(str, salah))
                              + ". Observasi uji_manual tidak pernah ikut dilatih.")
    return sumber


def muat_observasi_crud(engine_crud, sumber):
    """HANYA SELECT pada ai_jobs_crud. Placeholder dibuat dari daftar yang sudah divalidasi."""
    sumber = periksa_sumber(sumber)
    ph = ", ".join(f":s{i}" for i in range(len(sumber)))
    par = {f"s{i}": s for i, s in enumerate(sumber)}
    sql_obs = (f"SELECT {', '.join(_KOLOM_OBS)} FROM observasi_baru "
               f"WHERE sumber IN ({ph}) ORDER BY observasi_id")
    sql_sk = ("SELECT os.observasi_id, os.skill_name FROM observasi_skills os "
              "JOIN observasi_baru o ON o.observasi_id = os.observasi_id "
              f"WHERE o.sumber IN ({ph}) ORDER BY os.observasi_id, os.skill_name")
    with engine_crud.connect() as conn:
        obs = _ke_df(conn.execute(text(sql_obs), par))
        sk = _ke_df(conn.execute(text(sql_sk), par))
    if obs.empty:
        obs = pd.DataFrame(columns=_KOLOM_OBS)
    if sk.empty:
        sk = pd.DataFrame(columns=["observasi_id", "skill_name"])
    return obs, sk


def bentuk_tambahan(obs, skills_long, skill_cols):
    """Samakan bentuk observasi CRUD dengan (df, skill_matrix) penelitian.

    Kolom skill mengikuti urutan skill_cols penelitian; skill di luar daftar itu ditolak.
    """
    df = obs.copy().rename(columns={"hiring_trend_2026": TARGET})
    if df.empty:
        kosong = pd.DataFrame(columns=CAT_COLS + INT_COLS + FLOAT_COLS + [TARGET])
        return kosong, pd.DataFrame(columns=list(skill_cols), dtype=int)
    for c in INT_COLS:
        df[c] = df[c].astype(int)
    for c in FLOAT_COLS:
        df[c] = df[c].astype(float)          # DECIMAL dari MySQL -> float, sama seperti penelitian
    for c in CAT_COLS + [TARGET]:
        df[c] = df[c].astype(str)
    df.index = pd.Index([f"CRUD-{int(i)}" for i in df.pop("observasi_id")], dtype=object)
    for c, order in ORDINAL_ORDER.items():
        salah = sorted(set(df[c]) - set(order))
        if salah:
            raise LatihUlangError(f"Nilai {c} tidak dikenal pada observasi CRUD: {salah}")
    salah = sorted(set(df[TARGET]) - set(KELAS))
    if salah:
        raise LatihUlangError(f"Label tren tidak dikenal pada observasi CRUD: {salah}")

    sk = skills_long.copy()
    asing = sorted(set(sk["skill_name"].astype(str)) - set(skill_cols))
    if asing:
        raise LatihUlangError(f"Skill di luar 18 skill penelitian: {asing}")
    sk["idx"] = [f"CRUD-{int(i)}" for i in sk["observasi_id"]]
    mat = pd.DataFrame(0, index=df.index, columns=list(skill_cols), dtype=int)
    for idx, nama in zip(sk["idx"], sk["skill_name"].astype(str)):
        if idx in mat.index:
            mat.loc[idx, nama] = 1
    return df, mat


# ------------------------------------------------------------------ 3) fitur, model, pembagian
def make_X(df, skill_matrix, scenario):
    cols = NOMINAL_COLS + ORDINAL_COLS + SCENARIO_NUM[scenario]
    X = df[cols].copy()
    for c in NOMINAL_COLS + ORDINAL_COLS:
        X[c] = X[c].astype(object)
    X = X.join(skill_matrix.add_prefix("skill_"))
    X.columns = pd.Index(list(X.columns), dtype=object)
    return X


def build_pipeline(scenario, skill_feats, n_jobs=1, random_state=RANDOM_STATE, **rf_params):
    pre = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
         ("ordinal", OrdinalEncoder(categories=[ORDINAL_ORDER[c] for c in ORDINAL_COLS]), ORDINAL_COLS),
         ("num", "passthrough", SCENARIO_NUM[scenario]),
         ("skills", "passthrough", skill_feats)],
        remainder="drop", verbose_feature_names_out=False)
    rf = RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=n_jobs, **rf_params)
    return Pipeline([("prep", pre), ("rf", rf)])


def bagi_resmi(y):
    """Pembagian 80:20 berstrata yang sama dengan notebook (berdasarkan posisi baris)."""
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def muat_acuan(fig_dir, scenario):
    """Hiperparameter dan skor resmi dari figures/hasil_skenario_X.json (hanya dibaca)."""
    path = f"{fig_dir}/hasil_skenario_{scenario}.json"
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    params = {k.replace("rf__", ""): v for k, v in d["best_params"].items()}
    return params, float(d["test"]["accuracy"]), float(d["test"]["f1_macro"])


def _kunci_baris(X):
    """Teks per baris untuk mendeteksi baris identik (angka desimal dibulatkan 2 digit)."""
    Z = X.copy()
    for c in Z.columns:
        if c in FLOAT_COLS:
            Z[c] = Z[c].astype(float).round(2)
    return ["|".join(map(str, r)) for r in Z.itertuples(index=False, name=None)]


def _ringkas(y_true, pred):
    n = len(y_true)
    k = int((np.asarray(pred) == np.asarray(y_true)).sum())
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return {
        "akurasi": k / n,
        "f1_makro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "benar": k,
        "ci95": (float(ci.low), float(ci.high)),
        "p_binomial": float(stats.binomtest(k, n, p=P0).pvalue),
    }


def latih_dan_bandingkan(df, skill_matrix, df_new, skill_new, scenario, params,
                         acc_ref, f1_ref, n_jobs=1, n_kontrol=N_KONTROL_BENIH):
    """Inti pelatihan ulang (tanpa database). Mengembalikan dict hasil."""
    if scenario not in SCENARIO_NUM:
        raise LatihUlangError("Skenario harus A atau B.")
    skill_feats = ["skill_" + s for s in skill_matrix.columns]
    X = make_X(df, skill_matrix, scenario)
    y = df[TARGET].astype(object)
    pos_train, pos_test = bagi_resmi(y)
    Xtr, Xte = X.iloc[pos_train], X.iloc[pos_test]
    ytr, yte = y.iloc[pos_train], y.iloc[pos_test]

    # (a) model resmi: harus identik dengan notebook
    resmi = build_pipeline(scenario, skill_feats, n_jobs, **params).fit(Xtr, ytr)
    pred_resmi = resmi.predict(Xte)
    r_resmi = _ringkas(yte.values, pred_resmi)
    if (abs(r_resmi["akurasi"] - acc_ref) > TOLERANSI_REPRODUKSI
            or abs(r_resmi["f1_makro"] - f1_ref) > TOLERANSI_REPRODUKSI):
        raise ReproduksiGagal(
            f"Skenario {scenario}: model resmi menghasilkan akurasi {r_resmi['akurasi']:.4f} dan "
            f"F1 {r_resmi['f1_makro']:.4f}, sedangkan figures/ mencatat {acc_ref:.4f} dan {f1_ref:.4f}. "
            "Periksa versi pustaka dan data; pelatihan ulang dihentikan dan tidak ada yang disimpan.")

    # (b) observasi tambahan: buang yang identik dengan baris data uji
    if len(df_new):
        X_new = make_X(df_new, skill_new, scenario)
        y_new = df_new[TARGET].astype(object)
        kunci_uji = set(_kunci_baris(Xte))
        bocor = np.array([k in kunci_uji for k in _kunci_baris(X_new)])
        X_new, y_new = X_new[~bocor], y_new[~bocor]
        n_keluar = int(bocor.sum())
    else:
        X_new = Xtr.iloc[0:0]
        y_new = ytr.iloc[0:0]
        n_keluar = 0

    # (c) model baru: data latih resmi + tambahan; data uji TIDAK berubah
    if len(X_new):
        Xtr2 = pd.concat([Xtr, X_new], axis=0, ignore_index=True)
        ytr2 = pd.concat([ytr, y_new], axis=0, ignore_index=True).astype(object)
        baru = build_pipeline(scenario, skill_feats, n_jobs, **params).fit(Xtr2, ytr2)
        pred_baru = baru.predict(Xte)
    else:
        pred_baru = pred_resmi.copy()         # tanpa tambahan, model baru = model resmi
    r_baru = _ringkas(yte.values, pred_baru)

    # (d) kontrol keacakan: data latih resmi, benih berbeda, data uji sama
    acc_kontrol = []
    for i in range(1, n_kontrol + 1):
        m = build_pipeline(scenario, skill_feats, n_jobs, random_state=RANDOM_STATE + i, **params)
        acc_kontrol.append(float(accuracy_score(yte, m.fit(Xtr, ytr).predict(Xte))))

    benar_resmi = pred_resmi == yte.values
    benar_baru = pred_baru == yte.values
    b = int((benar_resmi & ~benar_baru).sum())
    c = int((~benar_resmi & benar_baru).sum())
    p_mc = float(stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0

    sebaran = {k: int((y_new == k).sum()) for k in KELAS}
    sidik_df = X_new.copy()
    sidik_df[TARGET] = list(y_new)
    sidik = hashlib.sha256(sidik_df.to_csv(index=False).encode("utf-8")).hexdigest()
    id_dipakai = [int(str(i).replace("CRUD-", "")) for i in
                  (df_new.index[~bocor] if len(df_new) else [])]

    return {
        "skenario": scenario,
        "n_latih_resmi": int(len(Xtr)),
        "n_tambahan": int(len(X_new)),
        "n_dikeluarkan": n_keluar,
        "n_uji": int(len(Xte)),
        "sebaran_tambahan": sebaran,
        "resmi": r_resmi,
        "baru": r_baru,
        "mcnemar": {"b": b, "c": c, "p": p_mc},
        "kontrol_benih": {"n": n_kontrol, "akurasi": acc_kontrol,
                          # rentang mencakup model resmi (benih 42) dan semua benih kontrol
                          "min": min(acc_kontrol + [r_resmi["akurasi"]]) if acc_kontrol else None,
                          "maks": max(acc_kontrol + [r_resmi["akurasi"]]) if acc_kontrol else None},
        "hiperparameter": params,
        "id_observasi": id_dipakai,
        "sha256_tambahan": sidik,
        "versi_sklearn": sklearn.__version__,
    }


# ------------------------------------------------------------------ 4) riwayat
_SQL_RIWAYAT = """
INSERT INTO riwayat_pelatihan (
  skenario, sumber_dipakai, n_latih_resmi, n_tambahan, n_dikeluarkan, n_uji, sebaran_tambahan,
  akurasi_resmi, f1_makro_resmi, akurasi_baru, f1_makro_baru, ci95_bawah_baru, ci95_atas_baru,
  p_binomial_baru, mcnemar_b, mcnemar_c, p_mcnemar, kontrol_n_benih, kontrol_akurasi_min,
  kontrol_akurasi_maks, hiperparameter, id_observasi, sha256_tambahan, versi_sklearn
) VALUES (
  :skenario, :sumber_dipakai, :n_latih_resmi, :n_tambahan, :n_dikeluarkan, :n_uji, :sebaran_tambahan,
  :akurasi_resmi, :f1_makro_resmi, :akurasi_baru, :f1_makro_baru, :ci95_bawah_baru, :ci95_atas_baru,
  :p_binomial_baru, :mcnemar_b, :mcnemar_c, :p_mcnemar, :kontrol_n_benih, :kontrol_akurasi_min,
  :kontrol_akurasi_maks, :hiperparameter, :id_observasi, :sha256_tambahan, :versi_sklearn
)
"""


def baris_riwayat(hasil, sumber):
    """Ubah dict hasil menjadi parameter INSERT (angka dibulatkan 4 digit untuk DECIMAL(6,4))."""
    r4 = lambda v: round(float(v), 4)  # noqa: E731
    return {
        "skenario": hasil["skenario"],
        "sumber_dipakai": ",".join(sumber),
        "n_latih_resmi": hasil["n_latih_resmi"],
        "n_tambahan": hasil["n_tambahan"],
        "n_dikeluarkan": hasil["n_dikeluarkan"],
        "n_uji": hasil["n_uji"],
        "sebaran_tambahan": json.dumps(hasil["sebaran_tambahan"]),
        "akurasi_resmi": r4(hasil["resmi"]["akurasi"]),
        "f1_makro_resmi": r4(hasil["resmi"]["f1_makro"]),
        "akurasi_baru": r4(hasil["baru"]["akurasi"]),
        "f1_makro_baru": r4(hasil["baru"]["f1_makro"]),
        "ci95_bawah_baru": r4(hasil["baru"]["ci95"][0]),
        "ci95_atas_baru": r4(hasil["baru"]["ci95"][1]),
        "p_binomial_baru": float(hasil["baru"]["p_binomial"]),
        "mcnemar_b": hasil["mcnemar"]["b"],
        "mcnemar_c": hasil["mcnemar"]["c"],
        "p_mcnemar": float(hasil["mcnemar"]["p"]),
        "kontrol_n_benih": int(hasil["kontrol_benih"]["n"]),
        "kontrol_akurasi_min": None if hasil["kontrol_benih"]["min"] is None else r4(hasil["kontrol_benih"]["min"]),
        "kontrol_akurasi_maks": None if hasil["kontrol_benih"]["maks"] is None else r4(hasil["kontrol_benih"]["maks"]),
        "hiperparameter": json.dumps(hasil["hiperparameter"]),
        "id_observasi": json.dumps(hasil["id_observasi"]),
        "sha256_tambahan": hasil["sha256_tambahan"],
        "versi_sklearn": hasil["versi_sklearn"],
    }


def simpan_riwayat(engine_crud, hasil, sumber):
    """Satu transaksi; mengembalikan riwayat_id."""
    with engine_crud.begin() as conn:
        res = conn.execute(text(_SQL_RIWAYAT), baris_riwayat(hasil, sumber))
        return int(res.lastrowid)


def daftar_riwayat(engine_crud, batas=100):
    sql = ("SELECT riwayat_id, dibuat_pada, skenario, sumber_dipakai, n_tambahan, n_dikeluarkan, "
           "akurasi_resmi, akurasi_baru, ci95_bawah_baru, ci95_atas_baru, f1_makro_resmi, "
           "f1_makro_baru, p_binomial_baru, mcnemar_b, mcnemar_c, p_mcnemar, kontrol_akurasi_min, kontrol_akurasi_maks "
           "FROM riwayat_pelatihan ORDER BY riwayat_id DESC LIMIT :batas")
    with engine_crud.connect() as conn:
        return _ke_df(conn.execute(text(sql), {"batas": int(batas)}))


# ------------------------------------------------------------------ 4b) ringkasan untuk antarmuka
def hitung_per_sumber(engine_crud):
    """Jumlah observasi CRUD per sumber (hanya SELECT). Sumber tanpa baris tetap muncul (0)."""
    jumlah = {"uji_manual": 0, "simulasi": 0, "data_nyata": 0}
    with engine_crud.connect() as conn:
        for sumber, n in conn.execute(text(
                "SELECT sumber, COUNT(*) FROM observasi_baru GROUP BY sumber")).fetchall():
            jumlah[str(sumber)] = int(n)
    return jumlah


def ringkas_pilihan(engine_crud, sumber):
    """Jumlah observasi dan sebaran kelas untuk sumber terpilih (hanya SELECT)."""
    sumber = periksa_sumber(sumber)
    ph = ", ".join(f":s{i}" for i in range(len(sumber)))
    par = {f"s{i}": s for i, s in enumerate(sumber)}
    sebaran = {k: 0 for k in KELAS}
    with engine_crud.connect() as conn:
        for kelas, n in conn.execute(text(
                f"SELECT hiring_trend_2026, COUNT(*) FROM observasi_baru "
                f"WHERE sumber IN ({ph}) GROUP BY hiring_trend_2026"), par).fetchall():
            sebaran[str(kelas)] = int(n)
    return {"n": sum(sebaran.values()), "sebaran": sebaran}


def kesimpulan(h):
    """Kalimat kesimpulan (daftar teks) dari hasil latih_dan_bandingkan. Satu sumber untuk CLI dan dashboard."""
    b, m, kb = h["baru"], h["mcnemar"], h["kontrol_benih"]
    out = []
    di_luar = None
    if kb["n"] and h["n_tambahan"] > 0:
        di_luar = not (kb["min"] <= b["akurasi"] <= kb["maks"])
    if h["n_tambahan"] == 0:
        out.append("Tidak ada observasi tambahan; model baru sama dengan model resmi.")
    elif m["p"] >= 0.05:
        out.append("Prediksi model baru TIDAK terbukti berbeda dari model resmi.")
    elif di_luar is False:
        out.append("McNemar menyatakan prediksi berbeda, TETAPI akurasi model baru masih di dalam "
                   "rentang kontrol keacakan. Perubahan sebesar ini juga muncul tanpa data baru, "
                   "jadi TIDAK dapat dikaitkan dengan observasi tambahan.")
    elif di_luar is True:
        out.append("Prediksi model baru berbeda dari model resmi dan akurasinya di luar rentang "
                   "kontrol keacakan. Periksa kualitas dan asal observasi tambahan sebelum menafsirkan.")
    else:
        out.append("Prediksi model baru berbeda dari model resmi, tetapi kontrol keacakan tidak dijalankan "
                   "sehingga tidak bisa dipastikan penyebabnya.")
    mencakup = b["ci95"][0] <= P0 <= b["ci95"][1]
    out.append("Interval Wilson 95% model baru " + ("mencakup" if mencakup else "TIDAK mencakup")
               + " tebakan acak 1/3.")
    return out


# ------------------------------------------------------------------ 5) satu kali jalan
def jalankan(engine_penelitian, engine_crud, scenario, sumber, fig_dir="figures",
             tanpa_tambahan=False, simpan=True, n_jobs=1, n_kontrol=N_KONTROL_BENIH):
    """Pelatihan ulang lengkap. tanpa_tambahan=True = uji kewarasan (tidak disimpan)."""
    sumber = periksa_sumber(sumber)
    params, acc_ref, f1_ref = muat_acuan(fig_dir, scenario)
    df, skill_matrix = muat_data_penelitian(engine_penelitian)
    if tanpa_tambahan:
        obs = pd.DataFrame(columns=_KOLOM_OBS)
        sk = pd.DataFrame(columns=["observasi_id", "skill_name"])
    else:
        obs, sk = muat_observasi_crud(engine_crud, sumber)
    df_new, skill_new = bentuk_tambahan(obs, sk, list(skill_matrix.columns))
    hasil = latih_dan_bandingkan(df, skill_matrix, df_new, skill_new, scenario,
                                 params, acc_ref, f1_ref, n_jobs=n_jobs, n_kontrol=n_kontrol)
    hasil["riwayat_id"] = None
    if simpan and not tanpa_tambahan:
        hasil["riwayat_id"] = simpan_riwayat(engine_crud, hasil, sumber)
    return hasil
