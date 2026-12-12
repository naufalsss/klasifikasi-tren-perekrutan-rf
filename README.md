# Klasifikasi Tren Perekrutan (Hiring Trend) Berdasarkan Karakteristik Pekerjaan Menggunakan Random Forest

Kode, data, dan berkas hasil untuk artikel JATIKOM (Jurnal Aplikasi dan Teori Ilmu Komputer) oleh Mohammad Naufal Murfid, Muhamad Ridho Ichsani, dan Muhammad Aris Ashidiqi (School of Information Technology, Universitas Logistik dan Bisnis Internasional).

Ringkasan hasil: tidak ada model yang terbukti melampaui tebakan acak (hasil nol). Akurasi Random Forest pada 600 data uji adalah 0,3167 (Skenario A) dan 0,3583 (Skenario B); interval kepercayaan 95% keduanya mencakup 1/3. Dataset diduga sintetis. Repositori ini dibagikan agar setiap angka di artikel dapat diperiksa ulang.

## Isi

| Berkas / folder | Isi |
|---|---|
| `AI_Impact_on_Jobs_2030.csv` | Dataset asli (lihat bagian Data dan lisensi) |
| `schema_ai_jobs.sql` | Skema MySQL 3NF, 9 tabel (database `ai_jobs_hiring_trend`) |
| `common.py` | Koneksi MySQL dan fungsi bersama |
| `import_csv_to_mysql.py`, `validate_import.py` | Impor CSV ke MySQL dan 18 pemeriksaan kecocokan; laporan di `hasil_validasi_impor.txt` |
| `tahap3_pipeline_rf_v3.ipynb` | Notebook resmi: EDA, baseline, Random Forest Skenario A dan B, regresi logistik, uji statistik, sensitivitas, pentingnya fitur |
| `tahap3b_uji_permutasi_tost.py` | Uji permutasi label, TOST, analisis daya (post hoc) |
| `tahap3c_kalibrasi.py` | Kalibrasi (Brier score), ROC-AUC, CI F1 makro (post hoc) |
| `figures/` | Semua keluaran yang dikutip di artikel (JSON, CSV, PNG) |
| `app.py` | Dashboard Streamlit (tab 1-5 hanya membaca; tab 6 CRUD; tab 7 pelatihan ulang) |
| `observasi/`, `schema_crud.sql`, `schema_riwayat_pelatihan.sql`, `latih_ulang_cli.py`, `smoke_crud.py` | Modul CRUD dan pelatihan ulang (database terpisah `ai_jobs_crud`) |
| `tests/`, `pytest.ini`, `.coveragerc` | Kasus uji pytest dan pengaturan code coverage |
| `bukti_uji/` | Keluaran pytest dan coverage yang dilaporkan di artikel |
| `requirements.txt`, `requirements-lock.txt` | Paket yang dipakai dan daftar lengkap lingkungan eksperimen |

## Lingkungan eksperimen

Windows, Python 3.11.9, MySQL 8.4.3 (Laragon), pandas 3.1.0, NumPy 2.4.6, scikit-learn 1.9.1, SQLAlchemy 2.1.6, pytest 9.1.1, coverage 7.17.2. `random_state` = 42 di semua tahap.

```
python -m pip install -r requirements.txt
```

Kata sandi MySQL hanya dibaca dari variabel lingkungan `DB_PASSWORD` (kosong untuk root Laragon bawaan). Host, port, user, dan nama database bisa diatur dengan `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_NAME`.

## Urutan menjalankan

1. Jalankan `schema_ai_jobs.sql` di MySQL (menghapus isi tabel bila sudah ada).
2. `python import_csv_to_mysql.py --csv AI_Impact_on_Jobs_2030.csv`
3. `python validate_import.py --csv AI_Impact_on_Jobs_2030.csv` (harus lulus 18 pemeriksaan)
4. Buka `tahap3_pipeline_rf_v3.ipynb` dan jalankan semua sel (Run All). Keluaran ditulis ke `figures/`.
5. `python tahap3b_uji_permutasi_tost.py`
6. `python tahap3c_kalibrasi.py`
7. Modul CRUD: jalankan `schema_crud.sql` lalu `schema_riwayat_pelatihan.sql`, kemudian `python -m streamlit run app.py`.
8. Pengujian: `python -m pytest --cov --cov-report=term-missing`

Skrip tahap 3B dan 3C memeriksa bahwa jumlah tebakan benar sama dengan notebook (RF A 190, RF B 215 dari 600) dan berhenti bila berbeda.

## Data dan lisensi

- Dataset: M. Waqas, "Ai Impact in future on jobs market in 2030", Kaggle, 2026, https://www.kaggle.com/datasets/muhammadwaqas023/ai-impact-in-future-on-jobs-market-in-2030, lisensi CC BY-SA 4.0. Berkas CSV disertakan tanpa perubahan dan tetap berlisensi CC BY-SA 4.0. Penyedia tidak merinci sumber data; penelitian ini menduga data tersebut sintetis.
- Kode: lisensi MIT (lihat `LICENSE`).

## Sitasi

Gunakan informasi di `CITATION.cff` atau DOI Zenodo dari rilis repositori ini.
