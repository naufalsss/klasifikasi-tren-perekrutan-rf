# -*- coding: utf-8 -*-
"""
import_csv_to_mysql.py - Tahap 2: impor CSV AI Impact on Jobs 2030 ke MySQL.

Prasyarat: schema_ai_jobs.sql sudah dijalankan (database + 9 tabel ada, tabel
education_levels, company_sizes, hiring_trends sudah terisi nilai awal).

Contoh (Windows PowerShell, root tanpa password):
    python import_csv_to_mysql.py --csv "C:\\path\\AI_Impact_on_Jobs_2030.csv"

Sifat skrip:
  - Semua insert dalam SATU transaksi: kalau satu langkah gagal, semuanya
    dibatalkan (rollback), database tidak setengah terisi.
  - Menolak berjalan jika data sudah ada (supaya tidak ganda). Untuk mengulang
    dari nol, jalankan ulang schema_ai_jobs.sql.
"""
import argparse
import sys

from sqlalchemy import text

from common import (LOOKUPS_FROM_CSV, LOOKUPS_SEEDED, add_db_args,
                    connection_hint, make_engine, read_csv_clean, scalar,
                    split_skills, to_dec2, to_int)

EMP_COLS = [
    "employee_id", "job_title_id", "industry_id", "country_id",
    "education_level_id", "company_size_id", "hiring_trend_id",
    "years_experience", "average_salary_usd", "work_hours_per_week",
    "ai_replacement_risk", "future_demand_score", "job_growth_2030",
    "performance_score", "job_satisfaction", "remote_work_possibility",
    "automation_level", "ai_tool_usage", "upskilling_needed",
]


def run_import(conn, df):
    """Isi semua tabel dari DataFrame CSV. Dipanggil di dalam satu transaksi."""
    # 1. Pastikan database masih kosong (kecuali 3 lookup bawaan skema).
    for table in ["employee_skills", "employees", "skills"] + \
                 [t[0] for t in LOOKUPS_FROM_CSV]:
        n = scalar(conn, f"SELECT COUNT(*) FROM {table}")
        if n:
            raise RuntimeError(
                f"Tabel {table} sudah berisi {n} baris. Jalankan ulang "
                "schema_ai_jobs.sql untuk mengosongkan, lalu impor lagi.")

    # 2. Lookup bawaan skema harus mencakup semua nilai di CSV.
    for table, id_col, name_col, csv_col in LOOKUPS_SEEDED:
        db_vals = {r[0] for r in conn.execute(
            text(f"SELECT {name_col} FROM {table}")).fetchall()}
        unknown = set(df[csv_col]) - db_vals
        if unknown:
            raise RuntimeError(f"Nilai {csv_col} di CSV tidak ada di tabel "
                               f"{table}: {sorted(unknown)}")

    # 3. Isi lookup dari nilai unik CSV (diurutkan agar hasil konsisten).
    for table, id_col, name_col, csv_col in LOOKUPS_FROM_CSV:
        vals = sorted(df[csv_col].unique())
        conn.execute(text(f"INSERT INTO {table} ({name_col}) VALUES (:v)"),
                     [{"v": v} for v in vals])
    skill_names = sorted({s for cell in df["Required_Skills"]
                          for s in split_skills(cell)})
    conn.execute(text("INSERT INTO skills (skill_name) VALUES (:v)"),
                 [{"v": v} for v in skill_names])

    # 4. Ambil peta nama -> id dari database.
    def id_map(table, id_col, name_col):
        rows = conn.execute(text(f"SELECT {id_col}, {name_col} FROM {table}")).fetchall()
        return {r[1]: int(r[0]) for r in rows}

    maps = {csv_col: id_map(t, i, n)
            for t, i, n, csv_col in LOOKUPS_FROM_CSV + LOOKUPS_SEEDED}
    skill_map = id_map("skills", "skill_id", "skill_name")

    # 5. Tabel utama employees (nilai diubah ke tipe Python biasa).
    emp_rows, link_rows = [], []
    for r in df.to_dict("records"):
        emp_rows.append({
            "employee_id": r["Employee_ID"],
            "job_title_id": maps["Job_Title"][r["Job_Title"]],
            "industry_id": maps["Industry"][r["Industry"]],
            "country_id": maps["Country"][r["Country"]],
            "education_level_id": maps["Education_Level"][r["Education_Level"]],
            "company_size_id": maps["Company_Size"][r["Company_Size"]],
            "hiring_trend_id": maps["Hiring_Trend_2026"][r["Hiring_Trend_2026"]],
            "years_experience": to_int(r["Years_Experience"], "Years_Experience"),
            "average_salary_usd": to_int(r["Average_Salary_USD"], "Average_Salary_USD"),
            "work_hours_per_week": to_int(r["Work_Hours_Per_Week"], "Work_Hours_Per_Week"),
            "ai_replacement_risk": to_dec2(r["AI_Replacement_Risk"], "AI_Replacement_Risk"),
            "future_demand_score": to_dec2(r["Future_Demand_Score"], "Future_Demand_Score"),
            "job_growth_2030": to_int(r["Job_Growth_2030"], "Job_Growth_2030"),
            "performance_score": to_dec2(r["Performance_Score"], "Performance_Score"),
            "job_satisfaction": to_dec2(r["Job_Satisfaction"], "Job_Satisfaction"),
            "remote_work_possibility": r["Remote_Work_Possibility"],
            "automation_level": r["Automation_Level"],
            "ai_tool_usage": r["AI_Tool_Usage"],
            "upskilling_needed": r["Upskilling_Needed"],
        })
        for s in split_skills(r["Required_Skills"]):
            link_rows.append({"e": r["Employee_ID"], "s": skill_map[s]})

    cols = ", ".join(EMP_COLS)
    params = ", ".join(":" + c for c in EMP_COLS)
    conn.execute(text(f"INSERT INTO employees ({cols}) VALUES ({params})"), emp_rows)
    conn.execute(text("INSERT INTO employee_skills (employee_id, skill_id) "
                      "VALUES (:e, :s)"), link_rows)

    return {"employees": len(emp_rows), "employee_skills": len(link_rows),
            "skills": len(skill_names),
            **{t: len(maps[c]) for t, _, _, c in LOOKUPS_FROM_CSV + LOOKUPS_SEEDED}}


def main():
    ap = argparse.ArgumentParser(description="Impor CSV ke MySQL (Tahap 2)")
    ap.add_argument("--csv", required=True, help="Path file AI_Impact_on_Jobs_2030.csv")
    add_db_args(ap)
    args = ap.parse_args()
    try:
        df = read_csv_clean(args.csv)
        print(f"CSV dibaca: {len(df)} baris, {df.shape[1]} kolom, tanpa sel kosong.")
        engine = make_engine(args)
        with engine.begin() as conn:       # commit di akhir, rollback jika error
            counts = run_import(conn, df)
        print("Impor selesai (transaksi di-commit). Jumlah baris per tabel:")
        for k, v in counts.items():
            print(f"  {k:18} {v}")
        print("Langkah berikut: python validate_import.py --csv <path yang sama>")
    except Exception as e:
        print(f"GAGAL: {e}")
        hint = connection_hint(e)
        if hint:
            print("Petunjuk:", hint)
        print("Tidak ada data yang tersimpan (transaksi dibatalkan).")
        sys.exit(1)


if __name__ == "__main__":
    main()
