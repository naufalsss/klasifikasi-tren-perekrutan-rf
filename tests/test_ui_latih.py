# -*- coding: utf-8 -*-
"""
Uji antarmuka tab 7 (observasi/ui_latih.py) memakai streamlit.testing.v1.AppTest (Proyek 2, P3 / L5).

Pola sama dengan test_ui.py: database uji lewat fixture `engine_l`, kegagalan dipicu dengan
monkeypatch pada nama yang diimpor ui_latih.py. Pelatihan sungguhan DIGANTI hasil palsu
(`jalankan` di-monkeypatch) supaya uji tampilan cepat; pelatihan sungguhan diuji di
test_latih_ulang.py. Yang diuji di sini adalah logika tampilan: pesan, tombol, penanganan galat.
"""
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from observasi import latih_ulang as L  # noqa: E402
from observasi import ui_latih  # noqa: E402
from tests import ui_harness  # noqa: E402
from tests.test_latih_ulang import engine_l, engine_latih, hasil_palsu, tambah  # noqa: E402,F401

HARNESS = str(Path(__file__).resolve().parent / "app_uji_latih.py")
HASIL = "_hasil_latih_ulang"


# ---------------------------------------------------------------- pembantu
def buat_app(engine):
    ui_harness.ENGINE = engine
    at = AppTest.from_file(HARNESS, default_timeout=60)
    at.run()
    return at


@pytest.fixture
def app(engine_l):
    at = buat_app(engine_l)
    assert not at.exception
    yield at
    ui_harness.reset()


@pytest.fixture(autouse=True)
def _bersihkan_harness():
    yield
    ui_harness.reset()


def teks(elemen):
    return " | ".join(str(e.value) for e in elemen)


def tombol_latih(at):
    return next(b for b in at.button if b.label == "Latih ulang")


def nonaktif(b):
    return bool(getattr(b, "disabled", None) if hasattr(b, "disabled") else b.proto.disabled)


def pilih_sumber(at, sumber):
    at.multiselect(key="lu_sumber").set_value(sumber)
    at.run()
    assert not at.exception


def pasang_jalankan(monkeypatch, hasil=None, galat=None):
    """Ganti `jalankan`; kembalikan daftar yang merekam argumen pemanggilan."""
    panggilan = []

    def palsu(eng_pen, eng_crud, skenario, sumber, fig_dir="figures", simpan=True, **k):
        panggilan.append({"skenario": skenario, "sumber": list(sumber), "simpan": simpan,
                          "fig_dir": fig_dir})
        if galat is not None:
            raise galat
        return hasil
    monkeypatch.setattr(ui_latih, "jalankan", palsu)
    return panggilan


def klik(at):
    tombol_latih(at).click()
    at.run()
    assert not at.exception


# ---------------------------------------------------------------- keadaan awal
def test_t01_awal_kosong_tombol_nonaktif(app):
    assert [m.value for m in app.metric] == ["0", "0", "0"]
    assert "bukan hasil artikel" in teks(app.info)
    assert "Tidak ada observasi pada sumber terpilih" in teks(app.warning)
    assert nonaktif(tombol_latih(app))
    assert "Belum ada pelatihan ulang yang dicatat" in teks(app.caption)


def test_t02_hitungan_sumber_dan_ringkasan_pilihan(engine_l, app):
    tambah(engine_l, "simulasi", "Growing")
    tambah(engine_l, "simulasi", "Growing")
    tambah(engine_l, "simulasi", "Stable")
    tambah(engine_l, "uji_manual", "Declining")
    app.run()
    assert [m.value for m in app.metric] == ["0", "3", "1"]      # data_nyata, simulasi, uji_manual
    pilih_sumber(app, ["simulasi"])
    assert "Terpilih: 3 observasi (Growing 2, Stable 1, Declining 0)." in teks(app.caption)
    assert "hanya untuk demonstrasi" in teks(app.warning)
    assert "patokan kasar" in teks(app.warning)                  # 3 baris jauh di bawah 5%
    assert not nonaktif(tombol_latih(app))


def test_t03_tanpa_sumber_dipilih(engine_l, app):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, [])
    assert "Pilih minimal satu sumber" in teks(app.warning)
    assert nonaktif(tombol_latih(app))


def test_t04_peringatan_patokan_hilang_bila_tambahan_cukup_banyak(engine_l, app, monkeypatch):
    monkeypatch.setattr(ui_latih, "ringkas_pilihan",
                        lambda eng, sumber: {"n": 200, "sebaran": {"Growing": 70, "Stable": 70, "Declining": 60}})
    tambah(engine_l, "simulasi", "Growing")
    app.run()
    pilih_sumber(app, ["simulasi"])
    assert "patokan kasar" not in teks(app.warning)              # 200/2400 = 8,3% >= 5%


# ---------------------------------------------------------------- klik tombol
def test_t05_klik_menampilkan_hasil_dan_meneruskan_pengaturan(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    panggilan = pasang_jalankan(monkeypatch, hasil_palsu(riwayat_id=7))
    klik(app)
    assert panggilan == [{"skenario": "A", "sumber": ["simulasi"], "simpan": True, "fig_dir": "figures"}]
    assert "Hasil pelatihan ulang Skenario A" in teks(app.markdown)
    assert "McNemar, model baru vs resmi" in teks(app.markdown)
    assert "Kontrol keacakan:" in teks(app.markdown)
    assert "TIDAK terbukti berbeda" in teks(app.markdown)         # kesimpulan
    assert "riwayat_id = 7" in teks(app.success)
    assert "BUKAN hasil artikel" in teks(app.caption)
    assert HASIL in app.session_state and app.session_state[HASIL]["riwayat_id"] == 7


def test_t06_skenario_b_dan_tanpa_catat_diteruskan(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Stable")
    pilih_sumber(app, ["simulasi"])
    app.radio(key="lu_skenario").set_value("B")
    app.checkbox(key="lu_catat").set_value(False)
    app.run()
    panggilan = pasang_jalankan(monkeypatch, hasil_palsu(skenario="B"))
    klik(app)
    assert panggilan[0]["skenario"] == "B" and panggilan[0]["simpan"] is False
    assert "Hasil pelatihan ulang Skenario B" in teks(app.markdown)
    assert "Tercatat di riwayat" not in teks(app.success)


def test_t07_observasi_dikeluarkan_dan_tanpa_kontrol(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    kontrol_nol = {"n": 0, "akurasi": [], "min": None, "maks": None}
    pasang_jalankan(monkeypatch, hasil_palsu(n_dikeluarkan=2, kontrol_benih=kontrol_nol))
    klik(app)
    assert "2 observasi dikeluarkan" in teks(app.warning)
    assert "Kontrol keacakan:" not in teks(app.markdown)


# ---------------------------------------------------------------- galat saat melatih
def test_t08_reproduksi_gagal(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    pasang_jalankan(monkeypatch, galat=L.ReproduksiGagal("skor tidak cocok 0,1 vs 0,2"))
    klik(app)
    assert "Reproduksi model resmi gagal" in teks(app.error)
    assert "skor tidak cocok" in teks(app.code)
    assert HASIL not in app.session_state or app.session_state[HASIL] is None


def test_t09_galat_latih_ulang_biasa(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    pasang_jalankan(monkeypatch, galat=L.LatihUlangError("Skill di luar 18 skill penelitian: ['Cobol']"))
    klik(app)
    assert "Cobol" in teks(app.warning)
    assert len(app.error) == 0


def test_t10_galat_tak_terduga_menampilkan_petunjuk(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    pasang_jalankan(monkeypatch, galat=RuntimeError("(2003) Can't connect to MySQL server"))
    klik(app)
    assert "Pelatihan ulang gagal. Tidak ada yang disimpan." in teks(app.error)
    assert "Laragon" in teks(app.info)
    assert len(app.expander) >= 1


def test_t10b_galat_tak_terduga_tanpa_petunjuk(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    pasang_jalankan(monkeypatch, galat=RuntimeError("kesalahan lain yang tidak dikenal"))
    klik(app)
    assert "Pelatihan ulang gagal. Tidak ada yang disimpan." in teks(app.error)
    assert len(app.info) == 1                                    # hanya spanduk; tidak ada petunjuk
    assert len(app.expander) >= 1                                # detail galat tetap tersedia


def test_t11_hasil_lama_dihapus_saat_gagal(engine_l, app, monkeypatch):
    tambah(engine_l, "simulasi", "Growing")
    pilih_sumber(app, ["simulasi"])
    pasang_jalankan(monkeypatch, hasil_palsu())
    klik(app)
    assert "Hasil pelatihan ulang Skenario A" in teks(app.markdown)
    pasang_jalankan(monkeypatch, galat=L.LatihUlangError("gagal"))
    klik(app)
    assert "Hasil pelatihan ulang Skenario A" not in teks(app.markdown)


# ---------------------------------------------------------------- galat membaca database
def test_t12_koneksi_crud_gagal():
    class Rusak:
        def connect(self):
            raise RuntimeError("(2003) Can't connect to MySQL server")
    at = buat_app(Rusak())
    assert not at.exception
    assert "Gagal membaca observasi CRUD" in teks(at.error)
    assert "Laragon" in teks(at.info)
    assert len(at.button) == 0                                   # tab berhenti di sini


def test_t13_ringkasan_pilihan_gagal(engine_l, app, monkeypatch):
    def gagal(*a, **k):
        raise RuntimeError("(1146) Table 'x' doesn't exist")
    monkeypatch.setattr(ui_latih, "ringkas_pilihan", gagal)
    app.run()
    assert not app.exception
    assert "Gagal meringkas observasi terpilih" in teks(app.error)


# ---------------------------------------------------------------- riwayat
def test_t14_riwayat_tampil_dan_kontrol_kosong_bertanda_strip(engine_l, app):
    h = hasil_palsu(n_tambahan=4)
    L.simpan_riwayat(engine_l, h, ["simulasi"])
    h0 = hasil_palsu(kontrol_benih={"n": 0, "akurasi": [], "min": None, "maks": None})
    L.simpan_riwayat(engine_l, h0, ["data_nyata"])
    app.run()
    assert not app.exception
    tabel = app.dataframe[-1].value
    assert len(tabel) == 2
    assert list(tabel["Sumber"]) == ["data_nyata", "simulasi"]   # terbaru di atas
    assert list(tabel["Rentang kontrol"]) == ["-", "0,3167 sampai 0,3550"]
    assert "Belum ada pelatihan ulang" not in teks(app.caption)


def test_t15_riwayat_gagal_dibaca(app, monkeypatch):
    def gagal(*a, **k):
        raise RuntimeError("(1146) Table 'ai_jobs_crud_test.riwayat_pelatihan' doesn't exist")
    monkeypatch.setattr(ui_latih, "daftar_riwayat", gagal)
    app.run()
    assert "Gagal membaca riwayat pelatihan" in teks(app.error)
    assert "schema_riwayat_pelatihan.sql" in teks(app.info)


# ---------------------------------------------------------------- fungsi pembantu (tanpa AppTest)
@pytest.mark.parametrize("pesan,harus_ada", [
    ("Can't connect to MySQL server (2003)", "Laragon"),
    ("Access denied for user 'root' (1045)", "DB_PASSWORD"),
    ("Unknown database 'ai_jobs_crud' (1049)", "schema_riwayat_pelatihan.sql"),
    ("Table 'a.riwayat_pelatihan' doesn't exist (1146)", "Tabel riwayat belum ada"),
    ("Table 'a.observasi_baru' doesn't exist (1146)", "Tabel belum ada"),
    ("[Errno 2] No such file or directory: 'figures/hasil_skenario_A.json'", "Jalankan notebook Tahap 3"),
    ("kesalahan lain", ""),
])
def test_t16_petunjuk_galat(pesan, harus_ada):
    hasil = ui_latih._petunjuk(Exception(pesan))
    assert (harus_ada in hasil) if harus_ada else hasil == ""


@pytest.mark.parametrize("kontrol", [True, False])
def test_t17_gambar_perbandingan(kontrol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ubah = {} if kontrol else {"kontrol_benih": {"n": 0, "akurasi": [], "min": None, "maks": None}}
    fig = ui_latih.gambar_perbandingan(hasil_palsu(**ubah))
    try:
        ax = fig.axes[0]
        assert len(ax.patches) >= 2                              # dua batang (+ pita kontrol bila ada)
        assert ax.get_ylim() == (0, 0.5)
        assert len(ax.get_legend().get_texts()) == (2 if kontrol else 1)   # pita kontrol + garis 1/3
    finally:
        plt.close(fig)


def test_t18_tabel_perbandingan_format_koma():
    t = ui_latih.tabel_perbandingan(hasil_palsu())
    assert list(t.columns) == ["Model resmi", "Model baru"] and len(t) == 4
    assert t.loc["Akurasi", "Model baru"] == "0,3200"
    assert t.loc["Interval Wilson 95% akurasi", "Model resmi"] == "[0,2807; 0,3550]"
    assert isinstance(t, pd.DataFrame)
