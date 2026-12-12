# -*- coding: utf-8 -*-
"""Unit test pengaman infrastruktur uji (tanpa database): nama database uji dan
pembacaan schema_crud.sql. Terkait skenario 14 (tidak menyentuh data penelitian)."""
import re

import pytest

from tests.helpers import (SKEMA, TABEL_CRUD, bagian_tabel, pastikan_nama_uji, pecah_sql)


@pytest.mark.parametrize("nama", ["ai_jobs_crud_test", "x_test", "A1_b2_test"])
def test_nama_uji_sah(nama):
    assert pastikan_nama_uji(nama) == nama


@pytest.mark.parametrize("nama", [
    "ai_jobs_crud", "ai_jobs_hiring_trend", "test", "crud_test; DROP DATABASE x",
    "a-b_test", "a b_test", "", None, 5, "ai_jobs_crud_test2",
])
def test_nama_bukan_uji_ditolak(nama):
    with pytest.raises(ValueError):
        pastikan_nama_uji(nama)


def test_pecah_sql_tidak_terpecah_oleh_titik_koma_dalam_kutip():
    teks = "-- komentar; abaikan\nCREATE TABLE t (a INT COMMENT 'x; y');\nSELECT 1;\n"
    assert pecah_sql(teks) == ["CREATE TABLE t (a INT COMMENT 'x; y')", "SELECT 1"]


def test_pecah_sql_menyimpan_pernyataan_tanpa_titik_koma_akhir():
    assert pecah_sql("SELECT 1; SELECT 2") == ["SELECT 1", "SELECT 2"]


def test_bagian_tabel_skema_menghasilkan_dua_create_table():
    pernyataan = pecah_sql(bagian_tabel(SKEMA.read_text(encoding="utf-8")))
    assert len(pernyataan) == 2
    assert all(p.startswith("CREATE TABLE IF NOT EXISTS") for p in pernyataan)
    nama = {re.search(r"EXISTS\s+(\w+)", p).group(1) for p in pernyataan}
    assert nama == TABEL_CRUD


def test_skema_crud_tidak_berisi_perintah_perusak():
    kode = "\n".join(b for b in SKEMA.read_text(encoding="utf-8").splitlines()
                     if not b.lstrip().startswith("--"))
    # ON DELETE CASCADE pada foreign key sah, jadi DELETE tidak dicari.
    assert not re.search(r"\b(DROP|TRUNCATE|ALTER)\b", kode, re.I)
