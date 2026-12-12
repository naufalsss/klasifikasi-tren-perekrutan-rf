# -*- coding: utf-8 -*-
"""Unit test validasi.py (Proyek 2, P2d). Murni Python, tanpa database.
Skenario terkait: 2 (di luar rentang), 3 (kategori tidak dikenal), 4 (skill), 13 (teks aneh)."""
import pytest

from observasi.validasi import (CATATAN_MAKS, KOLOM_DATA, Referensi, ValidationError,
                                validasi_id, validasi_observasi)
from tests.helpers import REF, rekaman

SKILLS = ["Python", "SQL"]


_BAWAAN = object()


def galat(data, skills=_BAWAAN):
    with pytest.raises(ValidationError) as ei:
        validasi_observasi(data, SKILLS if skills is _BAWAAN else skills, REF)
    return ei.value.errors


# ------------------------------------------------------------ jalur normal
def test_data_valid_dikembalikan_bersih():
    bersih, skills = validasi_observasi(rekaman(), SKILLS, REF)
    assert set(bersih) == set(KOLOM_DATA)
    assert bersih["ai_replacement_risk"] == "0.50"       # desimal berbentuk teks
    assert bersih["years_experience"] == 5
    assert skills == ["Python", "SQL"]


def test_spasi_dibuang_skill_ganda_digabung_catatan_kosong_jadi_none():
    bersih, skills = validasi_observasi(
        rekaman(job_title="  Nurse  ", catatan="   "), [" SQL ", "SQL", "", "Python"], REF)
    assert bersih["job_title"] == "Nurse"
    assert bersih["catatan"] is None
    assert skills == ["SQL", "Python"]


def test_skills_boleh_berupa_himpunan():
    _, skills = validasi_observasi(rekaman(), {"Python"}, REF)
    assert skills == ["Python"]


@pytest.mark.parametrize("kolom,nilai", [
    ("years_experience", 0), ("years_experience", 60),
    ("work_hours_per_week", 1), ("work_hours_per_week", 168),
    ("average_salary_usd", 1), ("job_growth_2030", -32768), ("job_growth_2030", 32767),
    ("ai_replacement_risk", "0"), ("ai_replacement_risk", 1),
    ("performance_score", 1), ("performance_score", "5.00"),
])
def test_nilai_batas_diterima(kolom, nilai):
    validasi_observasi(rekaman(**{kolom: nilai}), SKILLS, REF)


def test_bilangan_bulat_dari_teks_dan_float_bulat():
    bersih, _ = validasi_observasi(rekaman(years_experience="12", work_hours_per_week=40.0),
                                   SKILLS, REF)
    assert bersih["years_experience"] == 12 and bersih["work_hours_per_week"] == 40


def test_desimal_float_diubah_ke_dua_angka():
    bersih, _ = validasi_observasi(rekaman(future_demand_score=0.5), SKILLS, REF)
    assert bersih["future_demand_score"] == "0.50"


# ------------------------------------------------------------ skenario 2: rentang
@pytest.mark.parametrize("kolom,nilai", [
    ("average_salary_usd", -5), ("average_salary_usd", 0),
    ("work_hours_per_week", 0), ("work_hours_per_week", 169),
    ("years_experience", -1), ("years_experience", 61),
    ("job_growth_2030", 32768),
    ("ai_replacement_risk", "1.01"), ("future_demand_score", "-0.01"),
    ("performance_score", "0.99"), ("job_satisfaction", "5.01"),
])
def test_di_luar_rentang_ditolak(kolom, nilai):
    assert kolom in galat(rekaman(**{kolom: nilai}))


@pytest.mark.parametrize("nilai", [True, False, 1.5, float("nan"), float("inf"),
                                   "1_0", "abc", "1.5", [5], None, ""])
def test_bukan_bilangan_bulat_ditolak(nilai):
    assert "years_experience" in galat(rekaman(years_experience=nilai))


@pytest.mark.parametrize("nilai", ["0.555", "abc", True, float("nan"), float("inf"),
                                   "nan", "Infinity", "1e50", [0.5], None, ""])
def test_desimal_tidak_valid_ditolak(nilai):
    assert "ai_replacement_risk" in galat(rekaman(ai_replacement_risk=nilai))


def test_semua_kesalahan_dikumpulkan_sekaligus():
    e = galat(rekaman(average_salary_usd=-5, work_hours_per_week=500, job_title="Tidak Ada"),
              skills=[])
    assert {"average_salary_usd", "work_hours_per_week", "job_title", "skills"} <= set(e)


# ------------------------------------------------------------ skenario 3: kategori
@pytest.mark.parametrize("kolom,nilai", [
    ("job_title", "Astronaut"), ("industry", "X"), ("country", "Atlantis"),
    ("education_level", "S9"), ("company_size", "Raksasa"),
    ("hiring_trend_2026", "Booming"), ("sumber", "asal_lain"),
    ("remote_work_possibility", "Maybe"), ("automation_level", "Extreme"),
    ("ai_tool_usage", "None"), ("upskilling_needed", "Mungkin"),
])
def test_kategori_tidak_dikenal_ditolak(kolom, nilai):
    assert kolom in galat(rekaman(**{kolom: nilai}))


def test_kategori_bukan_teks_atau_kosong_ditolak():
    assert "job_title" in galat(rekaman(job_title=123))
    assert "industry" in galat(rekaman(industry="  "))
    assert galat(rekaman(country=None))["country"] == "wajib diisi"


def test_kolom_hilang_ditolak():
    d = rekaman()
    del d["job_title"]
    assert galat(d)["job_title"] == "wajib diisi"


def test_kolom_tidak_dikenal_ditolak():
    assert galat(rekaman(kolom_siluman=1))["kolom_siluman"] == "kolom tidak dikenal"


@pytest.mark.parametrize("data", [None, [], "teks", 5])
def test_data_bukan_kamus_ditolak(data):
    with pytest.raises(ValidationError) as ei:
        validasi_observasi(data, SKILLS, REF)
    assert "data" in ei.value.errors


# ------------------------------------------------------------ skenario 4: skill
@pytest.mark.parametrize("skills", [[], ["", "  "], "Python", b"Python", None, 5,
                                    [1], ["Python", None], ["TidakAda"]])
def test_skills_tidak_valid_ditolak(skills):
    assert "skills" in galat(rekaman(), skills=skills)


def test_pesan_skill_tidak_dikenal_menyebut_nama():
    assert "TidakAda" in galat(rekaman(), skills=["Python", "TidakAda"])["skills"]


# ------------------------------------------------------------ catatan
def test_catatan_batas_panjang():
    validasi_observasi(rekaman(catatan="x" * CATATAN_MAKS), SKILLS, REF)
    assert "catatan" in galat(rekaman(catatan="x" * (CATATAN_MAKS + 1)))


def test_catatan_boleh_none_tetapi_tidak_boleh_bukan_teks():
    bersih, _ = validasi_observasi(rekaman(catatan=None), SKILLS, REF)
    assert bersih["catatan"] is None
    assert "catatan" in galat(rekaman(catatan=123))


def test_catatan_aneh_dibiarkan_sebagai_data():
    teks = "'); DROP TABLE observasi_baru; --"
    bersih, _ = validasi_observasi(rekaman(catatan=teks), SKILLS, REF)
    assert bersih["catatan"] == teks


# ------------------------------------------------------------ pembantu
def test_validation_error_menyimpan_pesan_per_kolom():
    e = ValidationError({"a": "salah", "b": "kurang"})
    assert e.errors == {"a": "salah", "b": "kurang"}
    assert "a: salah" in str(e) and isinstance(e, ValueError)


def test_referensi_kunci_tidak_ada_mengembalikan_himpunan_kosong():
    assert Referensi({"x": frozenset({"1"})}).sah("y") == frozenset()


@pytest.mark.parametrize("nilai,hasil", [(5, 5), ("7", 7), (3.0, 3)])
def test_validasi_id_diterima(nilai, hasil):
    assert validasi_id(nilai) == hasil


@pytest.mark.parametrize("nilai", [0, -1, True, "abc", 1.5, None, "", [1]])
def test_validasi_id_ditolak(nilai):
    with pytest.raises(ValidationError) as ei:
        validasi_id(nilai)
    assert "observasi_id" in ei.value.errors


def test_kategori_dengan_daftar_acuan_besar_atau_kosong_pesan_umum():
    """Daftar acuan > 6 nilai (seperti job_title asli) atau kosong memakai pesan umum."""
    besar = Referensi({**REF.nilai, "job_title": frozenset(f"J{i}" for i in range(10))})
    with pytest.raises(ValidationError) as ei:
        validasi_observasi(rekaman(job_title="Tidak Ada"), SKILLS, besar)
    assert ei.value.errors["job_title"] == "tidak ada di daftar nilai sah"
    kosong = Referensi({**REF.nilai, "job_title": frozenset()})
    with pytest.raises(ValidationError) as ei:
        validasi_observasi(rekaman(), SKILLS, kosong)
    assert ei.value.errors["job_title"] == "tidak ada di daftar nilai sah"
