# -*- coding: utf-8 -*-
"""
smoke_crud.py - uji asap lapisan data CRUD pada MySQL ASLI di laptop (Proyek 2, P2b).

Bukan pengganti unit test (P2d). Tujuannya satu: memastikan repo.py benar-benar
jalan di MySQL Laragon, sebelum antarmuka dibuat.

Yang dilakukan:
  - Membaca nilai acuan dari DB penelitian (SELECT saja).
  - Menjalankan tambah, baca, daftar, ubah, hapus pada ai_jobs_crud.
  - Membuktikan jumlah baris `employees` di DB penelitian tidak berubah.
  - Membersihkan baris percobaan sendiri, termasuk bila ada yang gagal.

Jalankan dari folder v2 (sandi hanya dari env DB_PASSWORD):
    python smoke_crud.py
"""
import argparse
import os
import sys
from types import SimpleNamespace

from sqlalchemy import text

from common import add_db_args, connection_hint, make_engine
from observasi.referensi import muat_referensi
from observasi.repo import (KonfirmasiDiperlukan, ambil_observasi, daftar_observasi,
                            hapus_observasi, tambah_observasi, ubah_observasi)
from observasi.validasi import ValidationError

HASIL = []


def cek(nama, kondisi):
    HASIL.append((nama, bool(kondisi)))
    print(("[OK]    " if kondisi else "[GAGAL] ") + nama)


def hitung(engine, tabel):
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT COUNT(*) FROM {tabel}")).scalar()


def rekaman(ref, **ubah):
    """Satu observasi valid; nilai kategori diambil dari acuan DB penelitian."""
    d = {k: sorted(ref.nilai[k])[0] for k in
         ("job_title", "industry", "country", "education_level", "company_size",
          "hiring_trend_2026")}
    d.update(sumber="uji_manual", years_experience=5, average_salary_usd=60000,
             work_hours_per_week=40, ai_replacement_risk="0.50", future_demand_score="0.50",
             job_growth_2030=10, performance_score="3.00", job_satisfaction="3.00",
             remote_work_possibility="Hybrid", automation_level="Medium",
             ai_tool_usage="Moderate", upskilling_needed="Yes",
             catatan="smoke test otomatis (boleh dihapus)")
    d.update(ubah)
    return d


def main():
    ap = argparse.ArgumentParser(description="Uji asap CRUD (Proyek 2, P2b)")
    add_db_args(ap)   # --database = DB penelitian (hanya dibaca)
    ap.add_argument("--db-crud", default=os.environ.get("CRUD_DB_NAME", "ai_jobs_crud"))
    args = ap.parse_args()
    args_crud = SimpleNamespace(host=args.host, port=args.port, user=args.user,
                                database=args.db_crud)
    new_id = None
    try:
        eng_penelitian = make_engine(args)
        eng_crud = make_engine(args_crud)
        ref = muat_referensi(eng_penelitian)
        cek("referensi termuat (7 daftar nilai tidak kosong)",
            len(ref.nilai) == 7 and all(ref.nilai.values()))
        skills = sorted(ref.nilai["skill"])
        n_emp_awal = hitung(eng_penelitian, "employees")
        n_obs_awal = hitung(eng_crud, "observasi_baru")

        new_id = tambah_observasi(eng_crud, rekaman(ref), skills[:3], ref)
        cek("CREATE: ID baru dikembalikan", isinstance(new_id, int) and new_id > 0)
        baris = ambil_observasi(eng_crud, new_id)
        cek("READ: baris dan 3 skill terbaca", baris is not None and len(baris["skills"]) == 3)
        cek("READ daftar: filter sumber memuat ID baru",
            new_id in [r["observasi_id"] for r in daftar_observasi(eng_crud, sumber="uji_manual")])
        cek("READ ID tidak ada: hasil None", ambil_observasi(eng_crud, 2147483647) is None)

        ubah_observasi(eng_crud, new_id, rekaman(ref, years_experience=9, job_growth_2030=-4),
                       skills[:2], ref)
        b2 = ambil_observasi(eng_crud, new_id)
        cek("UPDATE: nilai berubah dan diubah_pada terisi",
            b2["years_experience"] == 9 and b2["job_growth_2030"] == -4
            and b2["diubah_pada"] is not None)
        cek("UPDATE: skill diganti menjadi 2", len(b2["skills"]) == 2)

        try:
            tambah_observasi(eng_crud, rekaman(ref, average_salary_usd=-5), skills[:1], ref)
            ditolak = False
        except ValidationError:
            ditolak = True
        cek("Input tidak valid ditolak dan tidak ada baris tambahan",
            ditolak and hitung(eng_crud, "observasi_baru") == n_obs_awal + 1)

        try:
            hapus_observasi(eng_crud, new_id)           # tanpa konfirmasi
            tanpa_konf = False
        except KonfirmasiDiperlukan:
            tanpa_konf = True
        cek("DELETE tanpa konfirmasi ditolak dan baris masih ada",
            tanpa_konf and ambil_observasi(eng_crud, new_id) is not None)

        hapus_observasi(eng_crud, new_id, konfirmasi=True)
        cek("DELETE dengan konfirmasi: baris hilang", ambil_observasi(eng_crud, new_id) is None)
        with eng_crud.connect() as conn:
            sisa = conn.execute(text("SELECT COUNT(*) FROM observasi_skills WHERE observasi_id = :i"),
                                {"i": new_id}).scalar()
        cek("DELETE: skill ikut terhapus", sisa == 0)
        new_id = None

        cek("DB penelitian utuh: jumlah baris employees tidak berubah",
            hitung(eng_penelitian, "employees") == n_emp_awal)
        cek("DB CRUD kembali ke jumlah awal", hitung(eng_crud, "observasi_baru") == n_obs_awal)
    except Exception as e:  # noqa: BLE001
        print(f"GALAT: {type(e).__name__}: {e}")
        hint = connection_hint(e)
        if hint:
            print("Petunjuk:", hint)
        HASIL.append(("tidak ada galat tak terduga", False))
    finally:
        if new_id is not None:                      # bersihkan sisa percobaan
            try:
                hapus_observasi(make_engine(args_crud), new_id, konfirmasi=True)
                print(f"(baris percobaan ID {new_id} dibersihkan)")
            except Exception as e:  # noqa: BLE001
                print(f"PERINGATAN: gagal membersihkan ID {new_id}: {e}")
    lulus = sum(1 for _, ok in HASIL if ok)
    print(f"\nRingkasan: {lulus} dari {len(HASIL)} pemeriksaan lulus.")
    sys.exit(0 if lulus == len(HASIL) else 1)


if __name__ == "__main__":
    main()
