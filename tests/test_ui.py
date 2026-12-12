# -*- coding: utf-8 -*-
"""
Uji antarmuka tab 6 (observasi/ui.py) memakai streamlit.testing.v1.AppTest (Proyek 2, P2e).

AppTest menjalankan tampilan Streamlit tanpa browser. Data memakai database uji
(ai_jobs_crud_test) lewat fixture `engine`. Kegagalan lapisan data dipicu dengan
monkeypatch pada nama yang diimpor ui.py. Tujuan utama: menguji LOGIKA tampilan
(pesan, alur konfirmasi, penanganan galat), bukan tampilan visual.
"""
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from observasi import ui  # noqa: E402
from observasi.repo import (DataTidakDitemukan, RepoError, ambil_observasi,  # noqa: E402
                            tambah_observasi)
from observasi.validasi import Referensi, ValidationError  # noqa: E402
from tests import ui_harness  # noqa: E402
from tests.helpers import REF, hitung, rekaman  # noqa: E402

HARNESS = str(Path(__file__).resolve().parent / "app_uji_ui.py")
SKILL3 = ["Python", "SQL", "AWS"]


# ---------------------------------------------------------------- pembantu
def buat_app(engine, acuan=None):
    ui_harness.ENGINE = engine
    if acuan is not None:
        ui_harness.AMBIL_REF = acuan
    at = AppTest.from_file(HARNESS, default_timeout=30)
    at.run()
    return at


@pytest.fixture
def app(engine):
    at = buat_app(engine)
    assert not at.exception
    yield at
    ui_harness.reset()


@pytest.fixture(autouse=True)
def _bersihkan_harness():
    yield
    ui_harness.reset()


def menu(at, nama):
    at.radio(key="obs_menu").set_value(nama)
    at.run()
    assert not at.exception
    return at


def tombol(at, label):
    return next(b for b in at.button if b.label == label)


def teks(elemen):
    return " | ".join(str(e.value) for e in elemen)


def galat_repo(sebab=None, pesan="Operasi database gagal."):
    e = RepoError(pesan)
    e.__cause__ = sebab
    return e


def pasang_gagal(monkeypatch, nama, exc):
    def gagal(*a, **k):
        raise exc
    monkeypatch.setattr(ui, nama, gagal)


# ---------------------------------------------------------------- Daftar
def test_u01_daftar_kosong(app):
    assert "Belum ada observasi" in teks(app.info)
    assert "bukan data penelitian" in teks(app.info)        # spanduk peringatan selalu tampil


def test_u05_daftar_berisi_filter_dan_detail(engine, app):
    a = tambah_observasi(engine, rekaman(sumber="uji_manual", hiring_trend_2026="Growing"),
                         ["Python"], REF)
    b = tambah_observasi(engine, rekaman(sumber="simulasi", hiring_trend_2026="Stable"),
                         ["SQL", "AWS"], REF)
    app.run()
    assert "Jumlah baris: **2**" in teks(app.markdown)
    assert len(app.dataframe) == 2                           # tabel daftar + tabel detail
    app.selectbox(key="obs_detail_id").set_value(b)
    app.run()
    assert not app.exception
    detail = app.dataframe[-1].value
    assert "AWS, SQL" in str(detail.loc["skills", "nilai"])
    app.selectbox(key="obs_f_sumber").set_value("simulasi")
    app.run()
    assert "Jumlah baris: **1**" in teks(app.markdown)
    app.selectbox(key="obs_f_tren").set_value("Growing")     # simulasi + Growing: kosong
    app.run()
    assert "Jumlah baris: **0**" in teks(app.markdown)
    assert a != b


@pytest.mark.parametrize("exc", [galat_repo(), ValidationError({"batas": "salah"})])
def test_u06_daftar_gagal_dimuat_menampilkan_galat(app, monkeypatch, exc):
    pasang_gagal(monkeypatch, "daftar_observasi", exc)
    app.run()
    assert not app.exception
    assert len(app.error) >= 1


def test_u07_detail_tidak_ditemukan_atau_galat(engine, app, monkeypatch):
    tambah_observasi(engine, rekaman(), SKILL3, REF)
    app.run()
    monkeypatch.setattr(ui, "ambil_observasi", lambda *a, **k: None)
    app.run()
    assert "tidak ditemukan" in teks(app.warning)
    pasang_gagal(monkeypatch, "ambil_observasi", galat_repo())
    app.run()
    assert len(app.error) >= 1 and not app.exception


# ---------------------------------------------------------------- Tambah
def test_u02_tambah_berhasil(engine, app):
    menu(app, "Tambah")
    app.multiselect(key="tambah_skills").set_value(["Python", "SQL"])
    tombol(app, "Simpan observasi").click()
    app.run()
    assert not app.exception
    assert "tersimpan dengan ID" in teks(app.success)
    assert hitung(engine, "observasi_baru") == 1
    assert hitung(engine, "observasi_skills") == 2


def test_u03_tambah_tanpa_skill_ditolak(engine, app):
    menu(app, "Tambah")
    tombol(app, "Simpan observasi").click()
    app.run()
    assert "belum valid" in teks(app.error)
    assert "skills" in teks(app.markdown)
    assert hitung(engine, "observasi_baru") == 0


@pytest.mark.parametrize("sebab,petunjuk,ada_detail", [
    (Exception("Can't connect to MySQL server (2003)"), "Laragon", True),
    (Exception("Access denied for user 'root' (1045)"), "DB_PASSWORD", True),
    (Exception("Unknown database 'ai_jobs_crud' (1049)"), "schema_crud.sql", True),
    (Exception("Table 'x' doesn't exist (1146)"), "Tabel CRUD belum ada", True),
    (Exception("kesalahan lain"), None, True),
    (None, None, False),
])
def test_u04_tambah_gagal_di_repo_menampilkan_petunjuk(app, monkeypatch, sebab, petunjuk,
                                                      ada_detail):
    pasang_gagal(monkeypatch, "tambah_observasi", galat_repo(sebab))
    menu(app, "Tambah")
    app.multiselect(key="tambah_skills").set_value(["Python"])
    tombol(app, "Simpan observasi").click()
    app.run()
    assert not app.exception
    assert "Operasi database gagal." in teks(app.error)
    if petunjuk:
        assert petunjuk in teks(app.info)
    else:
        assert len(app.info) == 1                            # hanya spanduk
    assert (len(app.expander) == 1) is ada_detail


# ---------------------------------------------------------------- Ubah
def test_u08_ubah_kosong(app):
    menu(app, "Ubah")
    assert "Belum ada observasi." in teks(app.info)


def test_u09_ubah_berhasil_dan_pesan_tampil_sekali(engine, app):
    oid = tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Ubah")
    app.number_input(key=f"ubah{oid}_years_experience").set_value(9)
    app.multiselect(key=f"ubah{oid}_skills").set_value(["SQL"])
    tombol(app, "Simpan perubahan").click()
    app.run()
    assert not app.exception
    assert f"ID {oid} berhasil diubah" in teks(app.success)
    b = ambil_observasi(engine, oid)
    assert b["years_experience"] == 9 and b["skills"] == ["SQL"] and b["diubah_pada"] is not None
    app.run()                                                # jalankan ulang: pesan sudah hilang
    assert "berhasil diubah" not in teks(app.success)


def test_u10_ubah_tanpa_skill_ditolak_dan_data_utuh(engine, app):
    oid = tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Ubah")
    app.multiselect(key=f"ubah{oid}_skills").set_value([])
    tombol(app, "Simpan perubahan").click()
    app.run()
    assert "belum valid" in teks(app.error)
    assert ambil_observasi(engine, oid)["skills"] == ["AWS", "Python", "SQL"]


def test_u11_ubah_baris_hilang_atau_galat_baca(engine, app, monkeypatch):
    tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Ubah")
    monkeypatch.setattr(ui, "ambil_observasi", lambda *a, **k: None)
    app.run()
    assert "tidak ditemukan" in teks(app.warning)
    pasang_gagal(monkeypatch, "ambil_observasi", galat_repo())
    app.run()
    assert len(app.error) >= 1 and not app.exception


def test_u12_ubah_gagal_saat_simpan_data_sudah_dihapus(engine, app, monkeypatch):
    tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Ubah")
    pasang_gagal(monkeypatch, "ubah_observasi", DataTidakDitemukan("Observasi dengan ID 1 tidak ada."))
    tombol(app, "Simpan perubahan").click()
    app.run()
    assert "tidak ada" in teks(app.warning)


def test_u20_formulir_ubah_tahan_data_lama_di_luar_acuan(engine, app):
    luas = Referensi({**REF.nilai,
                      "country": REF.sah("country") | {"Atlantis"},
                      "skill": REF.sah("skill") | {"Lama"}})
    oid = tambah_observasi(engine, rekaman(country="Atlantis", catatan=None),
                           ["Lama", "Python"], luas)
    menu(app, "Ubah")                                         # acuan app tidak memuat Atlantis/Lama
    assert not app.exception
    assert app.multiselect(key=f"ubah{oid}_skills").value == ["Python"]


# ---------------------------------------------------------------- Hapus
def test_u15_hapus_kosong(app):
    menu(app, "Hapus")
    assert "Belum ada observasi." in teks(app.info)


def test_u13_hapus_tanpa_centang_hanya_peringatan(engine, app):
    oid = tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Hapus")
    assert "permanen" in teks(app.warning)
    tombol(app, "Hapus").click()
    app.run()
    assert "konfirmasi belum diberikan" in teks(app.warning)
    assert ambil_observasi(engine, oid) is not None
    assert hitung(engine, "observasi_skills") == 3


def test_u14_hapus_dengan_centang_berhasil(engine, app):
    oid = tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Hapus")
    app.checkbox(key=f"obs_yakin_{oid}").check()
    tombol(app, "Hapus").click()
    app.run()
    assert not app.exception
    assert f"ID {oid} berhasil dihapus" in teks(app.success)
    assert ambil_observasi(engine, oid) is None
    assert hitung(engine, "observasi_skills") == 0


def test_u16_hapus_gagal_di_repo(engine, app, monkeypatch):
    oid = tambah_observasi(engine, rekaman(), SKILL3, REF)
    menu(app, "Hapus")
    pasang_gagal(monkeypatch, "hapus_observasi", galat_repo())
    app.checkbox(key=f"obs_yakin_{oid}").check()
    tombol(app, "Hapus").click()
    app.run()
    assert len(app.error) >= 1
    assert ambil_observasi(engine, oid) is not None


def test_u21_pilih_id_gagal_dimuat(app, monkeypatch):
    pasang_gagal(monkeypatch, "daftar_observasi", galat_repo())
    menu(app, "Hapus")
    assert len(app.error) >= 1


# ---------------------------------------------------------------- acuan & pembantu
@pytest.mark.parametrize("pesan,petunjuk", [
    ("Can't connect to MySQL server (2003)", "Laragon"),
    ("kesalahan lain", None),
])
def test_u17_acuan_gagal_dimuat(engine, pesan, petunjuk):
    def rusak():
        raise RuntimeError(pesan)
    at = buat_app(engine, acuan=rusak)
    assert not at.exception
    assert "Gagal membaca nilai acuan" in teks(at.error)
    if petunjuk:
        assert petunjuk in teks(at.info)
    else:
        assert len(at.info) == 1
    assert len(at.expander) == 1
    assert len(at.radio) == 0                                 # menu tidak ditampilkan


@pytest.mark.parametrize("pesan,fragmen", [
    ("Can't connect to MySQL server", "Laragon"), ("Connection refused", "Laragon"),
    ("error 2003", "Laragon"), ("Access denied for user", "DB_PASSWORD"),
    ("error 1045", "DB_PASSWORD"), ("Unknown database 'x'", "schema_crud.sql"),
    ("error 1049", "schema_crud.sql"), ("Table 'x' doesn't exist", "Tabel CRUD"),
    ("error 1146", "Tabel CRUD"),
])
def test_u18_petunjuk_semua_cabang(pesan, fragmen):
    assert fragmen in ui._petunjuk(Exception(pesan))


def test_u18b_petunjuk_tidak_dikenal_kosong():
    assert ui._petunjuk(Exception("apa saja")) == ""


def test_u19_idx_nilai_ada_dan_tidak_ada():
    assert ui._idx(["a", "b", "c"], "c") == 2
    assert ui._idx(["a", "b", "c"], "z") == 0
    assert ui._idx(["a", "b", "c"], None) == 0


def test_u22_petunjuk_tidak_menyarankan_skema_penelitian():
    for pesan in ("Unknown database", "doesn't exist", "Can't connect", "Access denied"):
        assert "schema_ai_jobs" not in ui._petunjuk(Exception(pesan))
