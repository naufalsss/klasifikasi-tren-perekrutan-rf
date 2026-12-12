# -*- coding: utf-8 -*-
"""
Uji modul pelatihan ulang observasi/latih_ulang.py (Proyek 2, P3 / L5).

Dua kelompok:
  - Uji tanpa database (test_l..): memakai data penelitian BUATAN (240 baris acak) di memori.
    Angka di sini hanya untuk menguji logika kode; bukan data dan bukan hasil penelitian.
  - Uji dengan MySQL (test_m.._mysql): memakai database uji ai_jobs_crud_test (fixture `engine`
    dari conftest.py) ditambah tabel riwayat_pelatihan yang dibuat dari schema_riwayat_pelatihan.sql.
    Database penelitian tidak disentuh: pembacaan data penelitian diganti data buatan lewat monkeypatch.
Jumlah pohon RF tetap 300 (sama dengan penelitian), tetapi data kecil dan n_kontrol=2 agar cepat.
"""
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from observasi import latih_ulang as L
from tests.helpers import REF, pecah_sql, rekaman

SKEMA_RIWAYAT = Path(__file__).resolve().parent.parent / "schema_riwayat_pelatihan.sql"
SKILL_SET = ["AWS", "Azure", "Docker", "Excel", "Python", "SQL"]
PARAMS = {"max_depth": 4, "max_features": 0.5, "min_samples_leaf": 5}
N = 240


# ================================================================ data buatan
def mentah(n=N, seed=0):
    """Dua tabel hasil query yang bentuknya sama dengan FEATURE_QUERY dan SKILL_QUERY."""
    rs = np.random.RandomState(seed)
    ed = rs.choice(L.ORDINAL_ORDER["education_level"], n)
    cs = rs.choice(L.ORDINAL_ORDER["company_size"], n)
    df = pd.DataFrame({
        "employee_id": [f"T-{i:04d}" for i in range(n)],
        "job_title": rs.choice(["Data Scientist", "Nurse", "Teacher"], n),
        "industry": rs.choice(["Tech", "Health"], n),
        "country": rs.choice(["Indonesia", "USA", "India"], n),
        "education_level": ed,
        "education_rank": [L.ORDINAL_ORDER["education_level"].index(x) + 1 for x in ed],
        "company_size": cs,
        "company_size_rank": [L.ORDINAL_ORDER["company_size"].index(x) + 1 for x in cs],
        "years_experience": rs.randint(0, 25, n),
        "average_salary_usd": rs.randint(30000, 220000, n),
        "work_hours_per_week": rs.randint(30, 61, n),
        "remote_work_possibility": rs.choice(L.ORDINAL_ORDER["remote_work_possibility"], n),
        "automation_level": rs.choice(L.ORDINAL_ORDER["automation_level"], n),
        "ai_tool_usage": rs.choice(L.ORDINAL_ORDER["ai_tool_usage"], n),
        "upskilling_needed": rs.choice(L.ORDINAL_ORDER["upskilling_needed"], n),
        "job_growth_2030": rs.randint(-10, 46, n),
        "future_demand_score": np.round(rs.uniform(0.2, 0.99, n), 2),
        "ai_replacement_risk": np.round(rs.uniform(0.05, 0.95, n), 2),
        "performance_score": np.round(rs.uniform(2, 5, n), 2),
        "job_satisfaction": np.round(rs.uniform(1, 5, n), 2),
        "hiring_trend": [L.KELAS[i % 3] for i in range(n)],
    })
    pasang = []
    for eid in df["employee_id"]:
        for s in rs.choice(SKILL_SET, rs.randint(1, 4), replace=False):
            pasang.append((eid, str(s)))
    return df, pd.DataFrame(pasang, columns=["employee_id", "skill_name"])


@pytest.fixture(scope="module")
def data():
    df_raw, skills_long = mentah()
    df, sm = L.bentuk_data_penelitian(df_raw, skills_long, len(df_raw), len(skills_long))
    return {"df": df, "sm": sm, "df_raw": df_raw, "skills_long": skills_long}


def acuan(df, sm, skenario):
    """Akurasi dan F1 'resmi' dihitung terpisah dari fungsi yang diuji (dari komponennya)."""
    feats = ["skill_" + s for s in sm.columns]
    X = L.make_X(df, sm, skenario)
    y = df[L.TARGET].astype(object)
    ptr, pte = L.bagi_resmi(y)
    m = L.build_pipeline(skenario, feats, 1, **PARAMS).fit(X.iloc[ptr], y.iloc[ptr])
    pred = m.predict(X.iloc[pte])
    return (float(accuracy_score(y.iloc[pte], pred)),
            float(f1_score(y.iloc[pte], pred, average="macro", zero_division=0)))


@pytest.fixture(scope="module")
def ref_ab(data):
    return {s: acuan(data["df"], data["sm"], s) for s in "AB"}


def obs(i, **ubah):
    d = dict(observasi_id=i, job_title="Data Scientist", industry="Tech", country="Indonesia",
             education_level="Bachelor", company_size="Medium", remote_work_possibility="Hybrid",
             automation_level="Medium", ai_tool_usage="Moderate", upskilling_needed="Yes",
             years_experience=5, average_salary_usd=60000, work_hours_per_week=40,
             job_growth_2030=10, future_demand_score=Decimal("0.50"),
             ai_replacement_risk=Decimal("0.50"), hiring_trend_2026="Growing")
    d.update(ubah)
    return d


def obs_frame(baris):
    return pd.DataFrame(baris, columns=L._KOLOM_OBS)


def skills_frame(pasang):
    return pd.DataFrame(pasang, columns=["observasi_id", "skill_name"])


def tambahan(sm, n=6, awal=1, label=None):
    baris = [obs(awal + i, hiring_trend_2026=label or L.KELAS[i % 3], years_experience=3 + i)
             for i in range(n)]
    pasang = [(awal + i, s) for i in range(n) for s in ("Python", "SQL")]
    return L.bentuk_tambahan(obs_frame(baris), skills_frame(pasang), list(sm.columns))


def bandingkan(data, ref_ab, df_new, sk_new, skenario="A", n_kontrol=2, **ubah):
    acc, f1 = ref_ab[skenario]
    return L.latih_dan_bandingkan(data["df"], data["sm"], df_new, sk_new, skenario, PARAMS,
                                  ubah.get("acc", acc), ubah.get("f1", f1), n_kontrol=n_kontrol)


# ================================================================ sumber observasi
def test_l01_periksa_sumber_menerima_dan_membuang_duplikat():
    assert L.periksa_sumber(["data_nyata"]) == ["data_nyata"]
    assert L.periksa_sumber(["simulasi", "data_nyata", "simulasi"]) == ["simulasi", "data_nyata"]


@pytest.mark.parametrize("sumber", [[], None, ["uji_manual"], ["data_nyata", "uji_manual"], ["lain"]])
def test_l02_periksa_sumber_menolak(sumber):
    with pytest.raises(L.LatihUlangError):
        L.periksa_sumber(sumber)


def test_l02b_uji_manual_tidak_pernah_boleh():
    assert "uji_manual" not in L.SUMBER_BOLEH
    assert set(L.SUMBER_BOLEH) == {"data_nyata", "simulasi"}


# ================================================================ data penelitian
def test_l03_bentuk_data_penelitian_berhasil(data):
    df, sm = data["df"], data["sm"]
    assert len(df) == N and df.index.is_unique and df.index.equals(sm.index)
    assert int(sm.values.sum()) == len(data["skills_long"])
    assert list(sm.columns) == SKILL_SET
    assert str(df["years_experience"].dtype).startswith("int")


def test_l04_kategori_ordinal_tidak_cocok_ditolak(data):
    mentah_rusak = data["df_raw"].copy()
    mentah_rusak.loc[mentah_rusak["education_level"] == "PhD", "education_level"] = "Bachelor"
    with pytest.raises(L.LatihUlangError, match="education_level"):
        L.bentuk_data_penelitian(mentah_rusak, data["skills_long"])


def test_l05_karyawan_tanpa_skill_ditolak(data):
    tanpa = data["skills_long"][data["skills_long"]["employee_id"] != "T-0000"]
    with pytest.raises(L.LatihUlangError, match="tanpa baris skill"):
        L.bentuk_data_penelitian(data["df_raw"], tanpa)


def test_l06_hitungan_tidak_cocok_ditolak(data):
    sl = data["skills_long"]
    with pytest.raises(L.LatihUlangError, match="baris data penelitian"):
        L.bentuk_data_penelitian(data["df_raw"], sl, n_emp=N + 1, n_pairs=len(sl))
    with pytest.raises(L.LatihUlangError, match="multi-hot"):
        L.bentuk_data_penelitian(data["df_raw"], sl, n_emp=N, n_pairs=len(sl) + 1)


# ================================================================ observasi CRUD -> bentuk fitur
def test_l07_bentuk_tambahan_kosong(data):
    df_new, mat = L.bentuk_tambahan(obs_frame([]), skills_frame([]), list(data["sm"].columns))
    assert len(df_new) == 0 and mat.shape == (0, len(SKILL_SET))


def test_l08_bentuk_tambahan_normal(data):
    df_new, mat = tambahan(data["sm"], n=3)
    assert list(df_new.index) == ["CRUD-1", "CRUD-2", "CRUD-3"]
    assert df_new["future_demand_score"].dtype == float          # Decimal MySQL -> float
    assert list(mat.columns) == SKILL_SET
    assert mat.loc["CRUD-1", "Python"] == 1 and mat.loc["CRUD-1", "SQL"] == 1
    assert int(mat.values.sum()) == 6 and mat.loc["CRUD-1", "AWS"] == 0
    assert list(df_new[L.TARGET]) == ["Growing", "Stable", "Declining"]


def test_l09_nilai_tak_dikenal_ditolak(data):
    cols = list(data["sm"].columns)
    sk = skills_frame([(1, "Python")])
    with pytest.raises(L.LatihUlangError, match="education_level"):
        L.bentuk_tambahan(obs_frame([obs(1, education_level="Diploma")]), sk, cols)
    with pytest.raises(L.LatihUlangError, match="Label tren"):
        L.bentuk_tambahan(obs_frame([obs(1, hiring_trend_2026="Bogus")]), sk, cols)
    with pytest.raises(L.LatihUlangError, match="Cobol"):
        L.bentuk_tambahan(obs_frame([obs(1)]), skills_frame([(1, "Cobol")]), cols)


def test_l10_skill_milik_observasi_lain_diabaikan(data):
    cols = list(data["sm"].columns)
    _, mat = L.bentuk_tambahan(obs_frame([obs(1)]), skills_frame([(1, "Python"), (999, "SQL")]), cols)
    assert int(mat.values.sum()) == 1 and mat.loc["CRUD-1", "Python"] == 1


# ================================================================ fitur dan pembagian data
def test_l11_pembagian_resmi_berstrata_dan_terpisah(data):
    y = data["df"][L.TARGET].astype(object)
    ptr, pte = L.bagi_resmi(y)
    assert len(ptr) == 192 and len(pte) == 48
    assert set(ptr).isdisjoint(pte)
    assert set(y.iloc[pte].value_counts()) == {16}               # tiga kelas seimbang
    ptr2, pte2 = L.bagi_resmi(y)
    assert (ptr == ptr2).all() and (pte == pte2).all()           # deterministik


def test_l12_make_X_tidak_memuat_kolom_terlarang(data):
    A = L.make_X(data["df"], data["sm"], "A")
    B = L.make_X(data["df"], data["sm"], "B")
    assert A.shape[1] == 9 + 3 + len(SKILL_SET) and B.shape[1] == A.shape[1] + 3
    assert set(B.columns) - set(A.columns) == set(L.NUM_B_EXTRA)
    for terlarang in ("performance_score", "job_satisfaction", "hiring_trend",
                      "education_rank", "company_size_rank"):
        assert terlarang not in B.columns


def test_l13_muat_acuan_membaca_json(tmp_path):
    (tmp_path / "hasil_skenario_A.json").write_text(json.dumps({
        "best_params": {"rf__max_depth": None, "rf__max_features": 0.5, "rf__min_samples_leaf": 1},
        "test": {"accuracy": 0.3, "f1_macro": 0.29}}), encoding="utf-8")
    params, acc, f1 = L.muat_acuan(str(tmp_path), "A")
    assert params == {"max_depth": None, "max_features": 0.5, "min_samples_leaf": 1}
    assert (acc, f1) == (0.3, 0.29)


# ================================================================ inti pelatihan ulang
def test_l14_tanpa_tambahan_model_baru_sama_dengan_resmi(data, ref_ab):
    df_new, sk_new = L.bentuk_tambahan(obs_frame([]), skills_frame([]), list(data["sm"].columns))
    h = bandingkan(data, ref_ab, df_new, sk_new)
    assert h["n_tambahan"] == 0 and h["n_dikeluarkan"] == 0
    assert h["n_latih_resmi"] == 192 and h["n_uji"] == 48
    assert h["resmi"]["akurasi"] == pytest.approx(ref_ab["A"][0], abs=1e-12)
    assert h["baru"]["akurasi"] == h["resmi"]["akurasi"]
    assert h["mcnemar"] == {"b": 0, "c": 0, "p": 1.0}
    assert h["kontrol_benih"]["n"] == 2 and len(h["kontrol_benih"]["akurasi"]) == 2
    assert h["id_observasi"] == [] and h["sebaran_tambahan"] == {k: 0 for k in L.KELAS}


def test_l15_reproduksi_gagal_dihentikan(data, ref_ab):
    df_new, sk_new = tambahan(data["sm"])
    acc, f1 = ref_ab["A"]
    with pytest.raises(L.ReproduksiGagal, match="Skenario A"):
        bandingkan(data, ref_ab, df_new, sk_new, acc=acc + 0.1)
    with pytest.raises(L.ReproduksiGagal):
        bandingkan(data, ref_ab, df_new, sk_new, f1=f1 + 0.1)


def test_l16_skenario_salah_ditolak(data, ref_ab):
    df_new, sk_new = tambahan(data["sm"])
    with pytest.raises(L.LatihUlangError, match="A atau B"):
        L.latih_dan_bandingkan(data["df"], data["sm"], df_new, sk_new, "C", PARAMS, 0.3, 0.3)


def test_l17_dengan_tambahan_data_uji_dan_model_resmi_tidak_berubah(data, ref_ab):
    df_new, sk_new = tambahan(data["sm"], n=6)
    h = bandingkan(data, ref_ab, df_new, sk_new)
    assert h["n_tambahan"] == 6 and h["n_uji"] == 48 and h["n_latih_resmi"] == 192
    assert h["resmi"]["akurasi"] == pytest.approx(ref_ab["A"][0], abs=1e-12)   # model resmi tidak terpengaruh
    assert h["sebaran_tambahan"] == {"Growing": 2, "Stable": 2, "Declining": 2}
    assert h["id_observasi"] == [1, 2, 3, 4, 5, 6]
    assert re.fullmatch(r"[0-9a-f]{64}", h["sha256_tambahan"])
    m = h["mcnemar"]
    assert 0 <= m["p"] <= 1 and m["b"] + m["c"] <= 48
    kb = h["kontrol_benih"]
    assert kb["min"] <= h["resmi"]["akurasi"] <= kb["maks"]    # rentang mencakup benih resmi
    lo, hi = h["baru"]["ci95"]
    assert lo <= h["baru"]["akurasi"] <= hi


def test_l18_deterministik_dan_sidik_berubah_bila_data_berubah(data, ref_ab):
    a = bandingkan(data, ref_ab, *tambahan(data["sm"], n=6))
    b = bandingkan(data, ref_ab, *tambahan(data["sm"], n=6))
    c = bandingkan(data, ref_ab, *tambahan(data["sm"], n=6, label="Declining"))
    assert a["baru"]["akurasi"] == b["baru"]["akurasi"] and a["sha256_tambahan"] == b["sha256_tambahan"]
    assert c["sha256_tambahan"] != a["sha256_tambahan"]


def _baris_uji_bocor(data, nomor=90):
    """Satu observasi yang fiturnya identik dengan baris data uji resmi."""
    df, sm = data["df"], data["sm"]
    _, pte = L.bagi_resmi(df[L.TARGET].astype(object))
    cols = L.CAT_COLS + L.INT_COLS + L.FLOAT_COLS + [L.TARGET]
    d = df.iloc[[pte[0]]][cols].copy()
    d.index = pd.Index([f"CRUD-{nomor}"], dtype=object)
    s = sm.iloc[[pte[0]]].copy()
    s.index = d.index
    return d, s


def test_l19_observasi_identik_dengan_data_uji_dikeluarkan(data, ref_ab):
    d_leak, s_leak = _baris_uji_bocor(data)
    d2, s2 = tambahan(data["sm"], n=2)
    h = bandingkan(data, ref_ab, pd.concat([d2, d_leak]), pd.concat([s2, s_leak]))
    assert h["n_dikeluarkan"] == 1 and h["n_tambahan"] == 2
    assert h["id_observasi"] == [1, 2]                           # nomor 90 tidak ikut


def test_l20_semua_observasi_bocor_model_baru_sama_dengan_resmi(data, ref_ab):
    d_leak, s_leak = _baris_uji_bocor(data)
    h = bandingkan(data, ref_ab, d_leak, s_leak)
    assert h["n_dikeluarkan"] == 1 and h["n_tambahan"] == 0
    assert h["baru"]["akurasi"] == h["resmi"]["akurasi"] and h["mcnemar"]["p"] == 1.0


def test_l21_tanpa_kontrol_benih(data, ref_ab):
    h = bandingkan(data, ref_ab, *tambahan(data["sm"]), n_kontrol=0)
    assert h["kontrol_benih"] == {"n": 0, "akurasi": [], "min": None, "maks": None}


def test_l22_skenario_b_berjalan(data, ref_ab):
    h = bandingkan(data, ref_ab, *tambahan(data["sm"]), skenario="B")
    assert h["skenario"] == "B" and h["resmi"]["akurasi"] == pytest.approx(ref_ab["B"][0], abs=1e-12)


# ================================================================ kesimpulan
def hasil_palsu(**ubah):
    h = {
        "skenario": "A", "n_latih_resmi": 2400, "n_tambahan": 10, "n_dikeluarkan": 0, "n_uji": 600,
        "sebaran_tambahan": {"Growing": 4, "Stable": 3, "Declining": 3},
        "resmi": {"akurasi": 0.3167, "f1_makro": 0.3108, "ci95": (0.2807, 0.3550), "p_binomial": 0.41},
        "baru": {"akurasi": 0.3200, "f1_makro": 0.3145, "ci95": (0.2839, 0.3584), "p_binomial": 0.52},
        "mcnemar": {"b": 29, "c": 31, "p": 0.8974},
        "kontrol_benih": {"n": 10, "akurasi": [], "min": 0.3167, "maks": 0.3550},
        "hiperparameter": {"max_depth": 8}, "id_observasi": [1, 2], "sha256_tambahan": "0" * 64,
        "versi_sklearn": "1.9.1", "riwayat_id": None,
    }
    for k, v in ubah.items():
        h[k] = v
    return h


@pytest.mark.parametrize("ubah,harus_ada", [
    ({"n_tambahan": 0}, "Tidak ada observasi tambahan"),
    ({}, "TIDAK terbukti berbeda"),
    ({"mcnemar": {"b": 5, "c": 30, "p": 0.001}}, "masih di dalam rentang kontrol keacakan"),
    ({"mcnemar": {"b": 5, "c": 30, "p": 0.001},
      "baru": {"akurasi": 0.40, "f1_makro": 0.4, "ci95": (0.36, 0.44), "p_binomial": 0.01}},
     "di luar rentang kontrol keacakan"),
    ({"mcnemar": {"b": 5, "c": 30, "p": 0.001},
      "kontrol_benih": {"n": 0, "akurasi": [], "min": None, "maks": None}},
     "kontrol keacakan tidak dijalankan"),
])
def test_l23_kesimpulan_cabang_utama(ubah, harus_ada):
    teks = " ".join(L.kesimpulan(hasil_palsu(**ubah)))
    assert harus_ada in teks


def test_l24_kesimpulan_interval_terhadap_tebakan_acak():
    mencakup = " ".join(L.kesimpulan(hasil_palsu()))
    assert "mencakup tebakan acak 1/3" in mencakup and "TIDAK mencakup" not in mencakup
    luar = hasil_palsu(baru={"akurasi": 0.42, "f1_makro": 0.4, "ci95": (0.38, 0.46), "p_binomial": 0.001})
    assert "TIDAK mencakup tebakan acak 1/3" in " ".join(L.kesimpulan(luar))


# ================================================================ baris riwayat
def test_l25_baris_riwayat_cocok_dengan_pernyataan_insert(data, ref_ab):
    h = bandingkan(data, ref_ab, *tambahan(data["sm"]))
    baris = L.baris_riwayat(h, ["data_nyata", "simulasi"])
    kunci_sql = set(re.findall(r":(\w+)", L._SQL_RIWAYAT))
    assert set(baris) == kunci_sql                                # tidak ada parameter yang kurang/lebih
    assert baris["sumber_dipakai"] == "data_nyata,simulasi"
    assert baris["akurasi_baru"] == round(h["baru"]["akurasi"], 4)
    assert json.loads(baris["sebaran_tambahan"]) == h["sebaran_tambahan"]
    assert json.loads(baris["id_observasi"]) == h["id_observasi"]
    assert baris["kontrol_n_benih"] == 2 and baris["kontrol_akurasi_min"] is not None


def test_l26_baris_riwayat_tanpa_kontrol(data, ref_ab):
    h = bandingkan(data, ref_ab, *tambahan(data["sm"]), n_kontrol=0)
    baris = L.baris_riwayat(h, ["simulasi"])
    assert baris["kontrol_n_benih"] == 0
    assert baris["kontrol_akurasi_min"] is None and baris["kontrol_akurasi_maks"] is None


def test_l27_skema_riwayat_memuat_semua_kolom_yang_diisi():
    teks = SKEMA_RIWAYAT.read_text(encoding="utf-8")
    kolom_insert = set(re.findall(r":(\w+)", L._SQL_RIWAYAT))
    for k in kolom_insert:
        assert re.search(rf"\b{k}\b", teks), f"kolom {k} tidak ada di schema_riwayat_pelatihan.sql"
    assert "ai_jobs_hiring_trend" not in teks.replace("database penelitian", "")  # tidak menyentuh DB penelitian


# ================================================================ pembacaan data penelitian (engine palsu)
class _HasilPalsu:
    def __init__(self, kolom=None, baris=None, nilai=None):
        self._kolom, self._baris, self._nilai = kolom, baris, nilai

    def keys(self):
        return self._kolom

    def fetchall(self):
        return self._baris

    def scalar(self):
        return self._nilai


class _EnginePalsu:
    """Meniru engine database penelitian dan mencatat setiap pernyataan SQL yang dikirim."""

    def __init__(self, df_raw, skills_long):
        self.catatan, self._df, self._sk = [], df_raw, skills_long

    def connect(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql):
        teks = str(sql)
        self.catatan.append(teks)
        if "COUNT(*) FROM employees" in teks:
            return _HasilPalsu(nilai=len(self._df))
        if "COUNT(*) FROM employee_skills" in teks:
            return _HasilPalsu(nilai=len(self._sk))
        if "FROM employee_skills es" in teks:
            return _HasilPalsu(list(self._sk.columns), list(self._sk.itertuples(index=False, name=None)))
        return _HasilPalsu(list(self._df.columns), list(self._df.itertuples(index=False, name=None)))


def test_l29_muat_data_penelitian_hanya_select_dan_hasilnya_benar(data):
    eng = _EnginePalsu(data["df_raw"], data["skills_long"])
    df, sm = L.muat_data_penelitian(eng)
    assert df.equals(data["df"]) and sm.equals(data["sm"])
    assert len(eng.catatan) == 4                                  # dua hitungan + dua query data
    for pernyataan in eng.catatan:
        assert pernyataan.strip().upper().startswith("SELECT")
        for terlarang in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE"):
            assert terlarang not in pernyataan.upper()


# ================================================================ pembantu CLI
def test_l28_cetak_cli_memuat_bagian_utama(capsys):
    cli = pytest.importorskip("latih_ulang_cli")
    cli.cetak(hasil_palsu(riwayat_id=3))
    keluar = capsys.readouterr().out
    for bagian in ("Pelatihan ulang Skenario A", "REPRODUKSI COCOK", "McNemar baru vs resmi",
                   "Kontrol keacakan RF", "Kesimpulan (alfa 0,05):", "BUKAN hasil artikel",
                   "riwayat_id = 3"):
        assert bagian in keluar
    assert "0,3167" in keluar and "0,3200" in keluar            # format koma desimal


# ================================================================ dengan MySQL (database uji)
@pytest.fixture(scope="session")
def engine_latih(engine_uji):
    """Database uji + tabel riwayat_pelatihan (dari schema_riwayat_pelatihan.sql)."""
    from sqlalchemy import text
    teks = SKEMA_RIWAYAT.read_text(encoding="utf-8")
    bagian = teks[teks.index("CREATE TABLE IF NOT EXISTS riwayat_pelatihan"):teks.index("-- Cek (manual)")]
    with engine_uji.begin() as conn:
        aktif = conn.execute(text("SELECT DATABASE()")).scalar()
        assert aktif and aktif.endswith("_test"), "tabel riwayat hanya boleh dibuat di database uji"
        conn.exec_driver_sql("DROP TABLE IF EXISTS riwayat_pelatihan")
        for p in pecah_sql(bagian):
            conn.exec_driver_sql(p)
    return engine_uji


@pytest.fixture
def engine_l(engine_latih, engine):
    """Tiga tabel (observasi_baru, observasi_skills, riwayat_pelatihan) dalam keadaan kosong."""
    from sqlalchemy import text
    with engine_latih.begin() as conn:
        conn.execute(text("DELETE FROM riwayat_pelatihan"))
    return engine_latih


def n_riwayat(eng):
    from sqlalchemy import text
    with eng.connect() as conn:
        return conn.execute(text("SELECT COUNT(*) FROM riwayat_pelatihan")).scalar()


def tambah(eng, sumber, tren, skills=("Python", "SQL"), **ubah):
    from observasi.repo import tambah_observasi
    return tambah_observasi(eng, rekaman(sumber=sumber, hiring_trend_2026=tren, **ubah), list(skills), REF)


def test_m01_hitung_per_sumber_mysql(engine_l):
    assert L.hitung_per_sumber(engine_l) == {"uji_manual": 0, "simulasi": 0, "data_nyata": 0}
    tambah(engine_l, "simulasi", "Growing")
    tambah(engine_l, "simulasi", "Stable")
    tambah(engine_l, "uji_manual", "Declining")
    assert L.hitung_per_sumber(engine_l) == {"uji_manual": 1, "simulasi": 2, "data_nyata": 0}


def test_m02_ringkas_pilihan_mysql(engine_l):
    assert L.ringkas_pilihan(engine_l, ["simulasi"]) == {"n": 0, "sebaran": {k: 0 for k in L.KELAS}}
    tambah(engine_l, "simulasi", "Growing")
    tambah(engine_l, "simulasi", "Growing")
    tambah(engine_l, "data_nyata", "Stable")
    tambah(engine_l, "uji_manual", "Declining")
    r = L.ringkas_pilihan(engine_l, ["simulasi", "data_nyata"])
    assert r == {"n": 3, "sebaran": {"Growing": 2, "Stable": 1, "Declining": 0}}
    with pytest.raises(L.LatihUlangError):
        L.ringkas_pilihan(engine_l, ["uji_manual"])


def test_m03_muat_observasi_crud_hanya_sumber_terpilih_mysql(engine_l):
    a = tambah(engine_l, "simulasi", "Growing", skills=("Python",))
    tambah(engine_l, "uji_manual", "Stable")
    b = tambah(engine_l, "data_nyata", "Declining", skills=("SQL", "AWS"))
    obs_df, sk = L.muat_observasi_crud(engine_l, ["simulasi", "data_nyata"])
    assert list(obs_df["observasi_id"]) == [a, b]
    assert sorted(sk["skill_name"]) == ["AWS", "Python", "SQL"]
    hanya_nyata, _ = L.muat_observasi_crud(engine_l, ["data_nyata"])
    assert list(hanya_nyata["observasi_id"]) == [b]
    df_new, _ = L.bentuk_tambahan(obs_df, sk, SKILL_SET)         # Decimal MySQL -> float tanpa galat
    assert df_new["ai_replacement_risk"].dtype == float


def test_m03b_muat_observasi_crud_kosong_mysql(engine_l):
    obs_df, sk = L.muat_observasi_crud(engine_l, ["simulasi"])
    assert obs_df.empty and list(obs_df.columns) == L._KOLOM_OBS
    assert sk.empty and list(sk.columns) == ["observasi_id", "skill_name"]


def test_m04_simpan_dan_daftar_riwayat_mysql(engine_l, data, ref_ab):
    h = bandingkan(data, ref_ab, *tambahan(data["sm"]))
    rid = L.simpan_riwayat(engine_l, h, ["simulasi"])
    assert isinstance(rid, int) and n_riwayat(engine_l) == 1
    r = L.daftar_riwayat(engine_l)
    assert list(r["riwayat_id"]) == [rid] and r.loc[0, "skenario"] == "A"
    assert r.loc[0, "sumber_dipakai"] == "simulasi" and int(r.loc[0, "n_tambahan"]) == 6
    assert float(r.loc[0, "akurasi_baru"]) == pytest.approx(round(h["baru"]["akurasi"], 4))
    # kontrol keacakan nol disimpan sebagai NULL
    h0 = bandingkan(data, ref_ab, *tambahan(data["sm"]), n_kontrol=0)
    L.simpan_riwayat(engine_l, h0, ["simulasi"])
    r2 = L.daftar_riwayat(engine_l, batas=1)
    assert len(r2) == 1 and pd.isna(r2.loc[0, "kontrol_akurasi_min"])


def test_m05_simpan_riwayat_dibatalkan_bila_melanggar_aturan_mysql(engine_l, data, ref_ab):
    from sqlalchemy.exc import SQLAlchemyError
    h = bandingkan(data, ref_ab, *tambahan(data["sm"]))
    h["skenario"] = "Z"                                          # melanggar CHECK ck_rw_skenario
    with pytest.raises(SQLAlchemyError):
        L.simpan_riwayat(engine_l, h, ["simulasi"])
    assert n_riwayat(engine_l) == 0


@pytest.fixture
def pasang_data_buatan(monkeypatch, data, ref_ab):
    """Ganti pembacaan database penelitian dan figures/ dengan data buatan (tanpa menyentuh keduanya)."""
    monkeypatch.setattr(L, "muat_data_penelitian", lambda engine: (data["df"], data["sm"]))
    monkeypatch.setattr(L, "muat_acuan", lambda fig_dir, sk: (PARAMS, *ref_ab[sk]))


def test_m06_jalankan_memakai_hanya_sumber_terpilih_dan_menyimpan_mysql(engine_l, pasang_data_buatan):
    ids = [tambah(engine_l, "simulasi", L.KELAS[i % 3]) for i in range(3)]
    tambah(engine_l, "uji_manual", "Growing")
    tambah(engine_l, "uji_manual", "Stable")
    h = L.jalankan(None, engine_l, "A", ["simulasi"], n_kontrol=2)
    assert h["n_tambahan"] == 3 and h["id_observasi"] == ids     # uji_manual tidak ikut
    assert isinstance(h["riwayat_id"], int) and n_riwayat(engine_l) == 1
    r = L.daftar_riwayat(engine_l)
    assert r.loc[0, "sumber_dipakai"] == "simulasi" and int(r.loc[0, "n_tambahan"]) == 3


def test_m07_uji_kewarasan_dan_simpan_false_tidak_mencatat_mysql(engine_l, pasang_data_buatan):
    tambah(engine_l, "simulasi", "Growing")
    h = L.jalankan(None, engine_l, "A", ["simulasi"], tanpa_tambahan=True, n_kontrol=2)
    assert h["n_tambahan"] == 0 and h["riwayat_id"] is None and n_riwayat(engine_l) == 0
    h2 = L.jalankan(None, engine_l, "A", ["simulasi"], simpan=False, n_kontrol=2)
    assert h2["n_tambahan"] == 1 and h2["riwayat_id"] is None and n_riwayat(engine_l) == 0


def test_m08_reproduksi_gagal_tidak_menyimpan_apa_pun_mysql(engine_l, monkeypatch, data):
    monkeypatch.setattr(L, "muat_data_penelitian", lambda engine: (data["df"], data["sm"]))
    monkeypatch.setattr(L, "muat_acuan", lambda fig_dir, sk: (PARAMS, 0.9, 0.9))
    tambah(engine_l, "simulasi", "Growing")
    with pytest.raises(L.ReproduksiGagal):
        L.jalankan(None, engine_l, "A", ["simulasi"], n_kontrol=2)
    assert n_riwayat(engine_l) == 0


def test_m09_sumber_uji_manual_ditolak_sebelum_membaca_apa_pun_mysql(engine_l, monkeypatch):
    def tidak_boleh(*a, **k):
        raise AssertionError("database penelitian tidak boleh dibaca")
    monkeypatch.setattr(L, "muat_data_penelitian", tidak_boleh)
    monkeypatch.setattr(L, "muat_acuan", tidak_boleh)
    with pytest.raises(L.LatihUlangError):
        L.jalankan(None, engine_l, "A", ["uji_manual"])
    assert n_riwayat(engine_l) == 0


def test_m10_data_penelitian_dan_observasi_tidak_berubah_mysql(engine_l, pasang_data_buatan, data):
    from tests.helpers import hitung
    tambah(engine_l, "simulasi", "Growing")
    tambah(engine_l, "simulasi", "Stable")
    df0, sm0 = data["df"].copy(), data["sm"].copy()
    ref0 = (hitung(engine_l, "observasi_baru"), hitung(engine_l, "observasi_skills"))
    L.jalankan(None, engine_l, "A", ["simulasi"], n_kontrol=2)
    assert data["df"].equals(df0) and data["sm"].equals(sm0)
    assert (hitung(engine_l, "observasi_baru"), hitung(engine_l, "observasi_skills")) == ref0
