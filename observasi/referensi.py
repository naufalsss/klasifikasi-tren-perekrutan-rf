# -*- coding: utf-8 -*-
"""
referensi.py - daftar nilai sah untuk validasi (Proyek 2, P2b).

HANYA MEMBACA (SELECT) dari database penelitian. Tidak ada INSERT, UPDATE,
DELETE, atau commit di berkas ini. Engine yang diberikan harus mengarah ke
database penelitian (ai_jobs_hiring_trend), bukan ke ai_jobs_crud.
"""
from sqlalchemy import text

from .validasi import KOLOM_REFERENSI, Referensi

# Kunci = nama kolom di observasi_baru; nilai = SELECT ke tabel acuan penelitian.
KUERI_REFERENSI = {
    "job_title": "SELECT job_title_name FROM job_titles",
    "industry": "SELECT industry_name FROM industries",
    "country": "SELECT country_name FROM countries",
    "education_level": "SELECT education_name FROM education_levels",
    "company_size": "SELECT size_name FROM company_sizes",
    "hiring_trend_2026": "SELECT trend_name FROM hiring_trends",
    "skill": "SELECT skill_name FROM skills",
}


def muat_referensi(engine_penelitian):
    """Baca semua nilai sah. Gagal bila ada tabel acuan yang kosong."""
    nilai = {}
    with engine_penelitian.connect() as conn:
        for kunci, sql in KUERI_REFERENSI.items():
            baris = conn.execute(text(sql)).fetchall()
            nilai[kunci] = frozenset(str(b[0]) for b in baris)
    kosong = [k for k in (*KOLOM_REFERENSI, "skill") if not nilai.get(k)]
    if kosong:
        raise RuntimeError("Tabel acuan kosong untuk: " + ", ".join(kosong)
                           + ". Pastikan impor Tahap 2 sudah dijalankan.")
    return Referensi(nilai)
