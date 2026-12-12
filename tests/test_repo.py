# -*- coding: utf-8 -*-
"""
Unit test repo.py (Proyek 2, P2d). 14 skenario rancangan P2a diberi awalan s01..s14.

Uji yang memakai fixture `engine` berjalan di MySQL uji (ai_jobs_crud_test).
Uji dengan engine palsu atau engine mati tidak membutuhkan database.
"""
import re
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from observasi import repo
from observasi.repo import (DataTidakDitemukan, KonfirmasiDiperlukan, RepoError,
                            ambil_observasi, daftar_observasi, hapus_observasi,
                            tambah_observasi, ubah_observasi)
from observasi.validasi import ValidationError
from tests.helpers import REF, TABEL_CRUD, hitung, rekaman

SKILL3 = ["Python", "SQL", "AWS"]


# ================================================================ s01 CREATE valid
def test_s01_tambah_valid_dengan_tiga_skill(engine, ref):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
    assert isinstance(oid, int) and oid > 0
    b = ambil_observasi(engine, oid)
    assert b["skills"] == ["AWS", "Python", "SQL"]
    assert b["job_title"] == "Data Scientist" and b["years_experience"] == 5
    assert str(b["ai_replacement_risk"]) == "0.50"
    assert b["dibuat_pada"] is not None and b["diubah_pada"] is None
    assert hitung(engine, "observasi_baru") == 1 and hitung(engine, "observasi_skills") == 3


# ================================================================ s02 rentang
@pytest.mark.parametrize("ubah", [{"average_salary_usd": -5}, {"work_hours_per_week": 169}])
def test_s02_nilai_di_luar_rentang_ditolak_tanpa_baris(engine, ref, ubah):
    with pytest.raises(ValidationError):
        tambah_observasi(engine, rekaman(**ubah), SKILL3, ref)
    assert hitung(engine, "observasi_baru") == 0


def test_s02b_database_menolak_sendiri_bila_validasi_dilewati(engine):
    """Lapisan kedua: CHECK constraint MySQL menolak gaji negatif walau validator dilewati."""
    d = rekaman(average_salary_usd=-5)
    kolom = ", ".join(d)
    nilai = ", ".join(":" + k for k in d)
    with pytest.raises(SQLAlchemyError):
        with engine.begin() as conn:
            conn.execute(text(f"INSERT INTO observasi_baru ({kolom}) VALUES ({nilai})"), d)
    assert hitung(engine, "observasi_baru") == 0


# ================================================================ s03 kategori
def test_s03_kategori_tidak_dikenal_ditolak(engine, ref):
    with pytest.raises(ValidationError) as ei:
        tambah_observasi(engine, rekaman(job_title="Astronaut"), SKILL3, ref)
    assert "job_title" in ei.value.errors
    assert hitung(engine, "observasi_baru") == 0


# ================================================================ s04 skill
@pytest.mark.parametrize("skills", [[], ["TidakAda"]])
def test_s04_skill_kosong_atau_tidak_dikenal_ditolak(engine, ref, skills):
    with pytest.raises(ValidationError) as ei:
        tambah_observasi(engine, rekaman(), skills, ref)
    assert "skills" in ei.value.errors
    assert hitung(engine, "observasi_baru") == 0


# ================================================================ s05 daftar + filter
def _tiga_baris(engine, ref):
    a = tambah_observasi(engine, rekaman(sumber="uji_manual", hiring_trend_2026="Growing"),
                         ["Python"], ref)
    b = tambah_observasi(engine, rekaman(sumber="simulasi", hiring_trend_2026="Stable"),
                         ["SQL"], ref)
    c = tambah_observasi(engine, rekaman(sumber="uji_manual", hiring_trend_2026="Declining"),
                         ["AWS"], ref)
    return a, b, c


def test_s05_daftar_dan_filter(engine, ref):
    a, b, c = _tiga_baris(engine, ref)
    ids = lambda baris: [r["observasi_id"] for r in baris]  # noqa: E731
    semua = daftar_observasi(engine)
    assert ids(semua) == [a, b, c] and "skills" not in semua[0]
    assert ids(daftar_observasi(engine, sumber="uji_manual")) == [a, c]
    assert ids(daftar_observasi(engine, hiring_trend="Stable")) == [b]
    assert ids(daftar_observasi(engine, sumber="uji_manual", hiring_trend="Declining")) == [c]
    assert ids(daftar_observasi(engine, batas=2)) == [a, b]


def test_s05b_daftar_kosong(engine):
    assert daftar_observasi(engine) == []


@pytest.mark.parametrize("kwargs,kunci", [
    ({"sumber": "asal_lain"}, "sumber"),
    ({"hiring_trend": "Booming"}, "hiring_trend"),
    ({"batas": 0}, "batas"), ({"batas": True}, "batas"),
    ({"batas": "5"}, "batas"), ({"batas": 10001}, "batas"),
])
def test_s05c_filter_tidak_valid_ditolak(engine, kwargs, kunci):
    with pytest.raises(ValidationError) as ei:
        daftar_observasi(engine, **kwargs)
    assert kunci in ei.value.errors


# ================================================================ s06 baca ID tidak ada
def test_s06_baca_id_tidak_ada_mengembalikan_none(engine):
    assert ambil_observasi(engine, 999999) is None


@pytest.mark.parametrize("oid", [0, -1, "abc", None, True])
def test_s06b_id_tidak_valid_ditolak(engine, oid):
    with pytest.raises(ValidationError):
        ambil_observasi(engine, oid)


# ================================================================ s07 ubah valid
def test_s07_ubah_valid_mengganti_nilai_dan_skill(engine, ref):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
    awal = ambil_observasi(engine, oid)
    hasil = ubah_observasi(engine, oid, rekaman(years_experience=9, job_growth_2030=-4),
                           ["SQL"], ref)
    b = ambil_observasi(engine, oid)
    assert hasil is True
    assert b["years_experience"] == 9 and b["job_growth_2030"] == -4
    assert b["skills"] == ["SQL"]
    assert b["diubah_pada"] is not None and b["dibuat_pada"] == awal["dibuat_pada"]
    assert hitung(engine, "observasi_skills") == 1


def test_s07b_ubah_dengan_data_tidak_valid_ditolak_dan_data_lama_utuh(engine, ref):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
    with pytest.raises(ValidationError):
        ubah_observasi(engine, oid, rekaman(years_experience=99), SKILL3, ref)
    assert ambil_observasi(engine, oid)["years_experience"] == 5


# ================================================================ s08 ubah ID tidak ada
def test_s08_ubah_id_tidak_ada(engine, ref):
    with pytest.raises(DataTidakDitemukan):
        ubah_observasi(engine, 999999, rekaman(), SKILL3, ref)
    assert hitung(engine, "observasi_baru") == 0


# ================================================================ s09 hapus dengan konfirmasi
def test_s09_hapus_dengan_konfirmasi_menghapus_baris_dan_skill(engine, ref):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
    lain = tambah_observasi(engine, rekaman(), ["Excel"], ref)
    assert hapus_observasi(engine, oid, konfirmasi=True) is True
    assert ambil_observasi(engine, oid) is None
    assert ambil_observasi(engine, lain)["skills"] == ["Excel"]    # baris lain tidak ikut
    assert hitung(engine, "observasi_skills") == 1


def test_s09b_hapus_id_tidak_ada(engine):
    with pytest.raises(DataTidakDitemukan):
        hapus_observasi(engine, 999999, konfirmasi=True)


# ================================================================ s10 hapus tanpa konfirmasi
@pytest.mark.parametrize("konf", [None, False, "True", 1, "ya"])
def test_s10_hapus_tanpa_konfirmasi_sejati_ditolak(engine, ref, konf):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
    with pytest.raises(KonfirmasiDiperlukan):
        hapus_observasi(engine, oid, konfirmasi=konf)
    assert ambil_observasi(engine, oid) is not None


def test_s10b_hapus_tanpa_argumen_konfirmasi_ditolak(engine, ref):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
    with pytest.raises(KonfirmasiDiperlukan):
        hapus_observasi(engine, oid)
    assert hitung(engine, "observasi_baru") == 1


# ================================================================ s11 rollback
GALAT_DB = [
    (OperationalError("stmt", {}, Exception("x")), "tidak dapat dijangkau"),
    (IntegrityError("stmt", {}, Exception("x")), "constraint"),
    (SQLAlchemyError("x"), "Operasi database gagal"),
]


@pytest.mark.parametrize("exc,pesan", GALAT_DB)
def test_s11_tambah_gagal_di_tengah_dibatalkan_seluruhnya(engine, ref, monkeypatch, exc, pesan):
    def gagal(conn, observasi_id, skills):
        raise exc
    monkeypatch.setattr(repo, "_simpan_skills", gagal)
    with pytest.raises(RepoError) as ei:
        tambah_observasi(engine, rekaman(), SKILL3, ref)
    assert pesan in str(ei.value)
    assert ei.value.__cause__ is exc
    assert hitung(engine, "observasi_baru") == 0           # INSERT induk ikut dibatalkan
    assert hitung(engine, "observasi_skills") == 0


def test_s11b_ubah_gagal_di_tengah_data_lama_tetap_utuh(engine, ref, monkeypatch):
    oid = tambah_observasi(engine, rekaman(), SKILL3, ref)

    def gagal(conn, observasi_id, skills):
        raise SQLAlchemyError("gagal di tengah")
    monkeypatch.setattr(repo, "_simpan_skills", gagal)
    with pytest.raises(RepoError):
        ubah_observasi(engine, oid, rekaman(years_experience=9), ["SQL"], ref)
    b = ambil_observasi(engine, oid)
    assert b["years_experience"] == 5 and b["skills"] == ["AWS", "Python", "SQL"]
    assert b["diubah_pada"] is None


def test_s11c_id_baru_tidak_diperoleh_ditolak():
    """Cabang pengaman: lastrowid kosong. Memakai engine palsu (tanpa database)."""
    class Hasil:
        lastrowid = None

    class Koneksi:
        def execute(self, *a, **k):
            return Hasil()

    class Konteks:
        def __enter__(self):
            return Koneksi()

        def __exit__(self, *a):
            return False

    class EnginePalsu:
        def begin(self):
            return Konteks()

    with pytest.raises(RepoError) as ei:
        tambah_observasi(EnginePalsu(), rekaman(), ["Python"], REF)
    assert "ID baru" in str(ei.value)


@pytest.mark.parametrize("exc,pesan", GALAT_DB)
def test_s11d_pembungkus_galat(exc, pesan):
    e = repo._bungkus(exc)
    assert isinstance(e, RepoError) and pesan in str(e)


# ================================================================ s12 koneksi gagal
@pytest.fixture
def engine_mati():
    eng = create_engine(
        URL.create("mysql+pymysql", username="root", host="127.0.0.1", port=1,
                   database="ai_jobs_crud_test"),
        connect_args={"connect_timeout": 2})
    yield eng
    eng.dispose()


@pytest.mark.parametrize("panggil", [
    lambda e: daftar_observasi(e),
    lambda e: ambil_observasi(e, 1),
    lambda e: tambah_observasi(e, rekaman(), ["Python"], REF),
    lambda e: ubah_observasi(e, 1, rekaman(), ["Python"], REF),
    lambda e: hapus_observasi(e, 1, konfirmasi=True),
], ids=["daftar", "ambil", "tambah", "ubah", "hapus"])
def test_s12_koneksi_gagal_menghasilkan_repoerror_berpesan_jelas(engine_mati, panggil):
    with pytest.raises(RepoError) as ei:
        panggil(engine_mati)
    assert "tidak dapat dijangkau" in str(ei.value)
    assert isinstance(ei.value.__cause__, OperationalError)


# ================================================================ s13 injeksi SQL
@pytest.mark.parametrize("teks", [
    "'); DROP TABLE observasi_baru; --",
    "Robert'); DELETE FROM observasi_skills; --",
    "\" OR 1=1 --",
    "ünïcödé 日本語 %s :nama",
])
def test_s13_teks_mirip_injeksi_disimpan_apa_adanya(engine, ref, teks):
    oid = tambah_observasi(engine, rekaman(catatan=teks), SKILL3, ref)
    assert ambil_observasi(engine, oid)["catatan"] == teks
    assert hitung(engine, "observasi_baru") == 1            # tabel masih ada, isi tidak rusak
    assert hitung(engine, "observasi_skills") == 3


def test_s13b_filter_berisi_injeksi_ditolak_sebelum_menyentuh_database(engine):
    with pytest.raises(ValidationError):
        daftar_observasi(engine, sumber="x' OR '1'='1")


# ================================================================ s14 guard tabel penelitian
def test_s14_sql_tulis_pada_kode_hanya_menyebut_tabel_crud():
    """Pemeriksaan statis: setiap INSERT/UPDATE/DELETE di repo.py hanya ke tabel CRUD."""
    sumber = Path(repo.__file__).read_text(encoding="utf-8")
    tabel = set(re.findall(r"(?:INSERT INTO|DELETE FROM|UPDATE)[ ]+(\w+)", sumber))
    assert tabel == TABEL_CRUD


def test_s14b_sql_yang_benar_benar_dijalankan_hanya_menulis_ke_tabel_crud(engine, ref):
    """Pemeriksaan dinamis: rekam semua SQL satu siklus CRUD lengkap lalu periksa."""
    terekam = []

    def catat(conn, cursor, statement, parameters, context, executemany):
        terekam.append(statement)

    event.listen(engine, "before_cursor_execute", catat)
    try:
        oid = tambah_observasi(engine, rekaman(), SKILL3, ref)
        ambil_observasi(engine, oid)
        daftar_observasi(engine)
        ubah_observasi(engine, oid, rekaman(years_experience=9), ["SQL"], ref)
        hapus_observasi(engine, oid, konfirmasi=True)
    finally:
        event.remove(engine, "before_cursor_execute", catat)

    kata_kerja = set()
    for s in terekam:
        m = re.match(r"\s*(INSERT|UPDATE|DELETE|REPLACE|DROP|TRUNCATE|ALTER|CREATE)\b", s, re.I)
        if not m:
            continue
        kata_kerja.add(m.group(1).upper())
        nama = re.search(r"(?:INSERT INTO|UPDATE|DELETE FROM)\s+`?(\w+)`?", s, re.I).group(1)
        assert nama in TABEL_CRUD, s
    assert {"INSERT", "UPDATE", "DELETE"} <= kata_kerja     # siklus benar-benar menulis
    assert not kata_kerja & {"DROP", "TRUNCATE", "ALTER", "CREATE", "REPLACE"}
