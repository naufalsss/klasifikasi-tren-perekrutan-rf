# -*- coding: utf-8 -*-
"""
repo.py - lapisan data CRUD observasi baru (Proyek 2, P2b).

Aturan yang dijaga di berkas ini:
  - Hanya menyebut tabel observasi_baru dan observasi_skills (skema ai_jobs_crud).
    Tabel penelitian tidak pernah ditulis.
  - Semua nilai masuk lewat parameter terikat (":nama"). Nama kolom dalam SQL
    berasal dari konstanta KOLOM_DATA, tidak pernah dari input pengguna.
  - Setiap operasi tulis berjalan di satu transaksi (engine.begin()): berhasil
    semua (commit) atau dibatalkan semua (rollback).
  - Tidak mengimpor Streamlit.
"""
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from .validasi import (KOLOM_DATA, SUMBER_SAH, ValidationError, validasi_id,
                       validasi_observasi)

TREN_SAH = ("Growing", "Stable", "Declining")


class RepoError(Exception):
    """Kesalahan lapisan data yang aman ditampilkan ke pengguna."""


class DataTidakDitemukan(RepoError):
    """ID observasi tidak ada."""


class KonfirmasiDiperlukan(RepoError):
    """Penghapusan ditolak karena konfirmasi belum diberikan."""


_KOLOM_BACA = "observasi_id, " + ", ".join(KOLOM_DATA) + ", dibuat_pada, diubah_pada"
_SQL_INSERT = ("INSERT INTO observasi_baru (" + ", ".join(KOLOM_DATA) + ") VALUES ("
               + ", ".join(":" + c for c in KOLOM_DATA) + ")")
_SQL_UPDATE = ("UPDATE observasi_baru SET "
               + ", ".join(f"{c} = :{c}" for c in KOLOM_DATA)
               + ", diubah_pada = :diubah_pada WHERE observasi_id = :observasi_id")


def _bungkus(err):
    """Ubah galat SQLAlchemy menjadi RepoError berpesan jelas."""
    if isinstance(err, OperationalError):
        return RepoError("Database tidak dapat dijangkau atau perintah gagal dijalankan. "
                         "Pastikan Laragon sudah Start All dan database ai_jobs_crud sudah dibuat.")
    if isinstance(err, IntegrityError):
        return RepoError("Data ditolak oleh aturan database (constraint). Tidak ada yang tersimpan.")
    return RepoError("Operasi database gagal. Tidak ada yang tersimpan.")


def _ada(conn, observasi_id):
    r = conn.execute(text("SELECT 1 FROM observasi_baru WHERE observasi_id = :id"),
                     {"id": observasi_id}).first()
    return r is not None


def _simpan_skills(conn, observasi_id, skills):
    conn.execute(
        text("INSERT INTO observasi_skills (observasi_id, skill_name) VALUES (:o, :s)"),
        [{"o": observasi_id, "s": s} for s in skills])


def _ambil(conn, observasi_id):
    baris = conn.execute(
        text(f"SELECT {_KOLOM_BACA} FROM observasi_baru WHERE observasi_id = :id"),
        {"id": observasi_id}).mappings().first()
    if baris is None:
        return None
    hasil = dict(baris)
    hasil["skills"] = [r[0] for r in conn.execute(
        text("SELECT skill_name FROM observasi_skills WHERE observasi_id = :id "
             "ORDER BY skill_name"), {"id": observasi_id})]
    return hasil


# ---------------------------------------------------------------- CREATE
def tambah_observasi(engine, data, skills, ref):
    """Validasi lalu simpan satu observasi beserta skill-nya. Mengembalikan ID baru."""
    bersih, skills_bersih = validasi_observasi(data, skills, ref)
    try:
        with engine.begin() as conn:                 # commit/rollback otomatis
            hasil = conn.execute(text(_SQL_INSERT), bersih)
            if hasil.lastrowid is None:
                raise RepoError("ID baru tidak diperoleh dari database.")
            observasi_id = int(hasil.lastrowid)
            _simpan_skills(conn, observasi_id, skills_bersih)
    except SQLAlchemyError as e:
        raise _bungkus(e) from e
    return observasi_id


# ---------------------------------------------------------------- READ
def ambil_observasi(engine, observasi_id):
    """Satu observasi (dict, termasuk daftar skill) atau None bila tidak ada."""
    oid = validasi_id(observasi_id)
    try:
        with engine.connect() as conn:
            return _ambil(conn, oid)
    except SQLAlchemyError as e:
        raise _bungkus(e) from e


def daftar_observasi(engine, sumber=None, hiring_trend=None, batas=500):
    """Daftar observasi (tanpa skill), urut ID. Filter opsional dan divalidasi."""
    galat = {}
    if sumber is not None and sumber not in SUMBER_SAH:
        galat["sumber"] = "harus salah satu dari: " + ", ".join(SUMBER_SAH)
    if hiring_trend is not None and hiring_trend not in TREN_SAH:
        galat["hiring_trend"] = "harus salah satu dari: " + ", ".join(TREN_SAH)
    if isinstance(batas, bool) or not isinstance(batas, int) or not 1 <= batas <= 10000:
        galat["batas"] = "harus bilangan bulat 1 sampai 10000"
    if galat:
        raise ValidationError(galat)
    kondisi, params = [], {"batas": batas}
    if sumber is not None:
        kondisi.append("sumber = :sumber")
        params["sumber"] = sumber
    if hiring_trend is not None:
        kondisi.append("hiring_trend_2026 = :tren")
        params["tren"] = hiring_trend
    sql = f"SELECT {_KOLOM_BACA} FROM observasi_baru"
    if kondisi:
        sql += " WHERE " + " AND ".join(kondisi)
    sql += " ORDER BY observasi_id LIMIT :batas"
    try:
        with engine.connect() as conn:
            return [dict(r) for r in conn.execute(text(sql), params).mappings()]
    except SQLAlchemyError as e:
        raise _bungkus(e) from e


# ---------------------------------------------------------------- UPDATE
def ubah_observasi(engine, observasi_id, data, skills, ref):
    """Ganti seluruh isi satu observasi (semua kolom dan daftar skill)."""
    oid = validasi_id(observasi_id)
    bersih, skills_bersih = validasi_observasi(data, skills, ref)
    try:
        with engine.begin() as conn:
            if not _ada(conn, oid):
                raise DataTidakDitemukan(f"Observasi dengan ID {oid} tidak ada.")
            params = dict(bersih)
            params["observasi_id"] = oid
            params["diubah_pada"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(text(_SQL_UPDATE), params)
            conn.execute(text("DELETE FROM observasi_skills WHERE observasi_id = :id"),
                         {"id": oid})
            _simpan_skills(conn, oid, skills_bersih)
    except SQLAlchemyError as e:
        raise _bungkus(e) from e
    return True


# ---------------------------------------------------------------- DELETE
def hapus_observasi(engine, observasi_id, konfirmasi=False):
    """Hapus permanen satu observasi dan skill-nya. Wajib konfirmasi=True (bool asli)."""
    oid = validasi_id(observasi_id)
    if konfirmasi is not True:
        raise KonfirmasiDiperlukan("Penghapusan dibatalkan: konfirmasi belum diberikan.")
    try:
        with engine.begin() as conn:
            if not _ada(conn, oid):
                raise DataTidakDitemukan(f"Observasi dengan ID {oid} tidak ada.")
            # Skill dihapus eksplisit (tidak bergantung pada ON DELETE CASCADE),
            # lalu barisnya; keduanya di satu transaksi.
            conn.execute(text("DELETE FROM observasi_skills WHERE observasi_id = :id"),
                         {"id": oid})
            conn.execute(text("DELETE FROM observasi_baru WHERE observasi_id = :id"),
                         {"id": oid})
    except SQLAlchemyError as e:
        raise _bungkus(e) from e
    return True
