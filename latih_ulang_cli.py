# -*- coding: utf-8 -*-
"""
latih_ulang_cli.py - menjalankan pelatihan ulang dari terminal (Proyek 2, P3 / L3).

Jalankan dari folder code/ (satu folder dengan common.py, observasi/, figures/):

  1) UJI KEWARASAN (wajib pertama kali; tidak menyimpan apa pun):
       python latih_ulang_cli.py --skenario A --tanpa-tambahan
       python latih_ulang_cli.py --skenario B --tanpa-tambahan
     Harus mencetak "REPRODUKSI COCOK" dan akurasi 0,3167 (A) / 0,3583 (B).

  2) PELATIHAN ULANG dengan observasi CRUD:
       python latih_ulang_cli.py --skenario A --sumber data_nyata
       python latih_ulang_cli.py --skenario A --sumber data_nyata simulasi
     Hasil dicatat di tabel riwayat_pelatihan (database ai_jobs_crud).
     Tambahkan --tidak-simpan untuk mencoba tanpa mencatat.

Password MySQL hanya dari variabel lingkungan DB_PASSWORD (sama seperti tahap lain).
"""
import argparse
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
from common import make_engine  # noqa: E402
from observasi.latih_ulang import (LatihUlangError, ReproduksiGagal, jalankan,  # noqa: E402
                                   kesimpulan)

warnings.filterwarnings("ignore", category=UserWarning)


def _engine(nama_db):
    return make_engine(SimpleNamespace(
        host=os.environ.get("DB_HOST", "127.0.0.1"),
        port=int(os.environ.get("DB_PORT", "3306")),
        user=os.environ.get("DB_USER", "root"),
        database=nama_db,
    ))


def _f(x):
    return f"{x:.4f}".replace(".", ",")


def cetak(h):
    r, b, m = h["resmi"], h["baru"], h["mcnemar"]
    print(f"\n=== Pelatihan ulang Skenario {h['skenario']} ===")
    print(f"Data latih resmi      : {h['n_latih_resmi']}")
    print(f"Observasi CRUD dipakai: {h['n_tambahan']}  (dikeluarkan karena identik dengan data uji: "
          f"{h['n_dikeluarkan']})")
    print(f"Sebaran kelas tambahan: {h['sebaran_tambahan']}")
    print(f"Data uji (tetap)      : {h['n_uji']}")
    print(f"Hiperparameter resmi  : {h['hiperparameter']}")
    print("REPRODUKSI COCOK: model resmi menghasilkan skor yang sama dengan figures/.")
    print()
    print(f"{'':22s}{'Model resmi':>14s}{'Model baru':>14s}")
    print(f"{'Akurasi':22s}{_f(r['akurasi']):>14s}{_f(b['akurasi']):>14s}")
    print(f"{'F1 makro':22s}{_f(r['f1_makro']):>14s}{_f(b['f1_makro']):>14s}")
    print(f"{'CI Wilson 95% bawah':22s}{_f(r['ci95'][0]):>14s}{_f(b['ci95'][0]):>14s}")
    print(f"{'CI Wilson 95% atas':22s}{_f(r['ci95'][1]):>14s}{_f(b['ci95'][1]):>14s}")
    print(f"{'p binomial vs 1/3':22s}{_f(r['p_binomial']):>14s}{_f(b['p_binomial']):>14s}")
    print()
    print(f"McNemar baru vs resmi : b (resmi benar, baru salah) = {m['b']}, "
          f"c (resmi salah, baru benar) = {m['c']}, p = {_f(m['p'])}")
    kb = h["kontrol_benih"]
    di_luar = None
    if kb["n"]:
        print(f"Kontrol keacakan RF    : akurasi model resmi (benih 42) dan {kb['n']} benih lain berkisar "
              f"{_f(kb['min'])} sampai {_f(kb['maks'])}, tanpa data baru.")
        if h["n_tambahan"] > 0:
            di_luar = not (kb["min"] <= b["akurasi"] <= kb["maks"])
            print(f"                         Akurasi model baru {'DI LUAR' if di_luar else 'masih DI DALAM'} rentang ini.")
    print("Kesimpulan (alfa 0,05):")
    for k in kesimpulan(h):
        print("  - " + k)
    print("Catatan: ini hasil fitur pelatihan ulang, BUKAN hasil artikel.")
    if h.get("riwayat_id"):
        print(f"Tercatat di riwayat_pelatihan dengan riwayat_id = {h['riwayat_id']}")


def main():
    ap = argparse.ArgumentParser(description="Pelatihan ulang RF dengan observasi CRUD")
    ap.add_argument("--skenario", choices=["A", "B"], required=True)
    ap.add_argument("--sumber", nargs="+", default=["data_nyata"],
                    help="data_nyata dan/atau simulasi (uji_manual ditolak)")
    ap.add_argument("--tanpa-tambahan", action="store_true",
                    help="uji kewarasan: latih ulang tanpa observasi CRUD, tidak disimpan")
    ap.add_argument("--tidak-simpan", action="store_true")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--n-kontrol", type=int, default=10,
                    help="jumlah benih acak lain untuk kontrol keacakan (0 = tanpa kontrol)")
    a = ap.parse_args()

    eng_pen = _engine(os.environ.get("DB_NAME", "ai_jobs_hiring_trend"))
    eng_crud = _engine(os.environ.get("CRUD_DB_NAME", "ai_jobs_crud"))
    try:
        h = jalankan(eng_pen, eng_crud, a.skenario, a.sumber, fig_dir=a.fig_dir,
                     tanpa_tambahan=a.tanpa_tambahan, simpan=not a.tidak_simpan, n_jobs=a.n_jobs,
                     n_kontrol=a.n_kontrol)
    except ReproduksiGagal as e:
        print("REPRODUKSI GAGAL:", e)
        sys.exit(2)
    except LatihUlangError as e:
        print("DIHENTIKAN:", e)
        sys.exit(1)
    cetak(h)


if __name__ == "__main__":
    main()
