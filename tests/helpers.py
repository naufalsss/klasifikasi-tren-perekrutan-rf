# -*- coding: utf-8 -*-
"""
helpers.py - data dan fungsi bantu untuk unit test (Proyek 2, P2d).

Tidak membuka koneksi database. Isi berkas ini:
  - REF: nilai acuan buatan tangan (supaya uji repo tidak bergantung pada DB penelitian).
  - rekaman(): satu observasi valid yang bisa diubah per kolom.
  - pastikan_nama_uji(): pengaman, menolak nama database yang tidak berakhiran _test.
  - pecah_sql() dan bagian_tabel(): membaca bagian TABEL dari schema_crud.sql.
"""
import re
from pathlib import Path

from observasi.validasi import Referensi

SKEMA = Path(__file__).resolve().parent.parent / "schema_crud.sql"
POLA_NAMA_UJI = re.compile(r"^[A-Za-z0-9_]+_test$")
TABEL_CRUD = {"observasi_baru", "observasi_skills"}

REF = Referensi({
    "job_title": frozenset({"Data Scientist", "Nurse"}),
    "industry": frozenset({"Tech", "Health"}),
    "country": frozenset({"Indonesia", "USA"}),
    "education_level": frozenset({"High School", "Bachelor", "Master", "PhD"}),
    "company_size": frozenset({"Startup", "Medium", "Enterprise"}),
    "hiring_trend_2026": frozenset({"Growing", "Stable", "Declining"}),
    "skill": frozenset({"Python", "SQL", "AWS", "Excel"}),
})


def rekaman(**ubah):
    """Satu observasi valid terhadap REF. Argumen menimpa kolom tertentu."""
    d = dict(
        sumber="uji_manual", job_title="Data Scientist", industry="Tech",
        country="Indonesia", education_level="Bachelor", company_size="Medium",
        years_experience=5, average_salary_usd=60000, work_hours_per_week=40,
        ai_replacement_risk="0.50", future_demand_score="0.50", job_growth_2030=10,
        performance_score="3.00", job_satisfaction="3.00",
        remote_work_possibility="Hybrid", automation_level="Medium",
        ai_tool_usage="Moderate", upskilling_needed="Yes",
        hiring_trend_2026="Growing", catatan="data uji unit test",
    )
    d.update(ubah)
    return d


def pastikan_nama_uji(nama):
    """Kembalikan nama bila aman dipakai sebagai database uji; selain itu ValueError."""
    if not isinstance(nama, str) or not POLA_NAMA_UJI.match(nama):
        raise ValueError(
            f"Nama database uji '{nama}' ditolak: harus huruf/angka/garis bawah dan "
            "berakhiran _test, supaya tidak pernah menyentuh database penelitian.")
    return nama


def pecah_sql(teks):
    """Pecah skrip SQL menjadi pernyataan. Titik koma di dalam tanda kutip tunggal
    (mis. pada COMMENT) tidak memecah; baris komentar '--' dilewati."""
    hasil, saat_ini, kutip = [], [], False
    for baris in teks.splitlines():
        if not kutip and baris.lstrip().startswith("--"):
            continue
        for ch in baris:
            if ch == "'":
                kutip = not kutip
            if ch == ";" and not kutip:
                s = "".join(saat_ini).strip()
                if s:
                    hasil.append(s)
                saat_ini = []
            else:
                saat_ini.append(ch)
        saat_ini.append("\n")
    sisa = "".join(saat_ini).strip()
    if sisa:
        hasil.append(sisa)
    return hasil


def bagian_tabel(teks):
    """Ambil bagian di antara penanda TABEL dan AKHIR TABEL pada schema_crud.sql."""
    awal = teks.index("-- ===== TABEL")
    akhir = teks.index("-- ===== AKHIR TABEL")
    return teks[awal:akhir]


def hitung(engine, tabel):
    from sqlalchemy import text
    assert tabel in TABEL_CRUD
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT COUNT(*) FROM {tabel}")).scalar()
