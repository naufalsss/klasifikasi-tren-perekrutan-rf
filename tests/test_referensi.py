# -*- coding: utf-8 -*-
"""Unit test referensi.py dengan engine PALSU (tanpa database).
Yang diuji: nilai acuan terbaca, tabel kosong ditolak, dan hanya SELECT yang dijalankan."""
import pytest

from observasi.referensi import KUERI_REFERENSI, muat_referensi
from observasi.validasi import KOLOM_REFERENSI, Referensi


class _Hasil:
    def __init__(self, baris):
        self._baris = baris

    def fetchall(self):
        return self._baris


class _Koneksi:
    def __init__(self, data, catatan):
        self._data, self._catatan = data, catatan

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, stmt):
        sql = str(stmt)
        self._catatan.append(sql)
        return _Hasil(self._data[sql])


class _Engine:
    def __init__(self, data):
        self.data, self.catatan = data, []

    def connect(self):
        return _Koneksi(self.data, self.catatan)


def _data(**kosong):
    """Isi setiap kueri acuan dengan 2 baris, kecuali kunci yang diminta kosong."""
    return {sql: ([] if kunci in kosong else [("A",), ("B",)])
            for kunci, sql in KUERI_REFERENSI.items()}


def test_semua_kueri_acuan_hanya_select_tanpa_titik_koma():
    for sql in KUERI_REFERENSI.values():
        assert sql.startswith("SELECT ") and ";" not in sql


def test_kunci_acuan_lengkap():
    assert set(KUERI_REFERENSI) == set(KOLOM_REFERENSI) | {"skill"}


def test_muat_referensi_berhasil_dan_nilai_dijadikan_teks():
    data = _data()
    data[KUERI_REFERENSI["skill"]] = [(1,), (2,)]          # angka -> "1", "2"
    eng = _Engine(data)
    ref = muat_referensi(eng)
    assert isinstance(ref, Referensi) and len(ref.nilai) == 7
    assert ref.sah("skill") == frozenset({"1", "2"})
    assert ref.sah("job_title") == frozenset({"A", "B"})
    assert len(eng.catatan) == 7 and all(s.startswith("SELECT ") for s in eng.catatan)


def test_tabel_acuan_kosong_ditolak_dan_disebut_namanya():
    with pytest.raises(RuntimeError) as ei:
        muat_referensi(_Engine(_data(skill=True)))
    assert "skill" in str(ei.value)


def test_beberapa_tabel_kosong_disebut_semua():
    with pytest.raises(RuntimeError) as ei:
        muat_referensi(_Engine(_data(job_title=True, country=True)))
    assert "job_title" in str(ei.value) and "country" in str(ei.value)
