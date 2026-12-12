# -*- coding: utf-8 -*-
"""
conftest.py - fixture pytest (Proyek 2, P2d).

Uji yang butuh MySQL memakai database TERPISAH bernama ai_jobs_crud_test
(bisa diganti lewat env TEST_DB_NAME, tetapi wajib berakhiran _test).
Database itu dibuat dari bagian TABEL pada schema_crud.sql dan DIKOSONGKAN
sebelum setiap uji. Database penelitian dan ai_jobs_crud tidak disentuh.

Sandi hanya dari env DB_PASSWORD. Bila MySQL tidak terjangkau, uji yang butuh
database DILEWATI (skipped) dengan alasan yang tertulis; periksa ringkasan
pytest: untuk laporan resmi jumlah skipped harus 0.
"""
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

from tests.helpers import REF, SKEMA, bagian_tabel, pastikan_nama_uji, pecah_sql

NAMA_UJI = os.environ.get("TEST_DB_NAME", "ai_jobs_crud_test")


def url_mysql(database=None):
    return URL.create(
        "mysql+pymysql",
        username=os.environ.get("DB_USER", "root"),
        password=os.environ.get("DB_PASSWORD") or None,
        host=os.environ.get("DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DB_PORT", "3306")),
        database=database,
        query={"charset": "utf8mb4"},
    )


@pytest.fixture(scope="session")
def engine_uji():
    """Engine ke database uji; tabel dibuat ulang dari schema_crud.sql."""
    try:
        nama = pastikan_nama_uji(NAMA_UJI)
    except ValueError as e:
        pytest.exit(str(e), returncode=2)
    admin = eng = None
    try:
        admin = create_engine(url_mysql(), connect_args={"connect_timeout": 5})
        with admin.begin() as conn:
            conn.exec_driver_sql(
                f"CREATE DATABASE IF NOT EXISTS {nama} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        eng = create_engine(url_mysql(nama), connect_args={"connect_timeout": 5})
        with eng.begin() as conn:
            aktif = conn.execute(text("SELECT DATABASE()")).scalar()
            if aktif != nama or not aktif.endswith("_test"):
                pytest.exit(f"Database aktif '{aktif}' bukan database uji; dihentikan.",
                            returncode=2)
            conn.exec_driver_sql("DROP TABLE IF EXISTS observasi_skills")
            conn.exec_driver_sql("DROP TABLE IF EXISTS observasi_baru")
            for pernyataan in pecah_sql(bagian_tabel(SKEMA.read_text(encoding="utf-8"))):
                conn.exec_driver_sql(pernyataan)
    except SQLAlchemyError as e:
        pytest.skip(f"Database uji tidak dapat dipakai ({e.__class__.__name__}). "
                    "Pastikan Laragon Start All dan DB_PASSWORD terisi bila perlu.")
    yield eng
    eng.dispose()
    admin.dispose()


@pytest.fixture
def engine(engine_uji):
    """Engine uji dengan kedua tabel CRUD dalam keadaan kosong."""
    with engine_uji.begin() as conn:
        conn.execute(text("DELETE FROM observasi_skills"))
        conn.execute(text("DELETE FROM observasi_baru"))
    return engine_uji


@pytest.fixture
def ref():
    return REF
