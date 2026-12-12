# -*- coding: utf-8 -*-
"""
validate_import.py - Tahap 2: validasi isi MySQL terhadap CSV asli.

Contoh:
    python validate_import.py --csv "C:\\path\\AI_Impact_on_Jobs_2030.csv"

Pemeriksaan: jumlah baris, ID unik, nilai lookup, distribusi kelas target,
tidak ada NULL, tiap employee punya skill yang sama dengan CSV, dan isi SETIAP
sel (3.000 baris x 19 kolom) identik dengan CSV. Hasil juga disimpan ke
hasil_validasi_impor.txt (bahan bagian Metode artikel).
Kode keluar: 0 bila semua lulus, 1 bila ada yang gagal.
"""
import argparse
import datetime
import sys
from decimal import Decimal

from sqlalchemy import text

from common import (DEC_COLS, INT_COLS, LOOKUPS_FROM_CSV, LOOKUPS_SEEDED,
                    add_db_args, connection_hint, fetch_df, make_engine,
                    read_csv_clean, scalar, split_skills)

# Pandangan gabungan (JOIN) dengan nama kolom persis seperti di CSV.
DB_QUERY = """
SELECT e.employee_id AS Employee_ID,
       jt.job_title_name AS Job_Title,
       ind.industry_name AS Industry,
       c.country_name AS Country,
       ed.education_name AS Education_Level,
       e.years_experience AS Years_Experience,
       e.ai_replacement_risk AS AI_Replacement_Risk,
       e.future_demand_score AS Future_Demand_Score,
       e.remote_work_possibility AS Remote_Work_Possibility,
       e.average_salary_usd AS Average_Salary_USD,
       e.automation_level AS Automation_Level,
       e.job_growth_2030 AS Job_Growth_2030,
       e.work_hours_per_week AS Work_Hours_Per_Week,
       cs.size_name AS Company_Size,
       e.ai_tool_usage AS AI_Tool_Usage,
       e.performance_score AS Performance_Score,
       e.upskilling_needed AS Upskilling_Needed,
       e.job_satisfaction AS Job_Satisfaction,
       ht.trend_name AS Hiring_Trend_2026
FROM employees e
JOIN job_titles jt ON jt.job_title_id = e.job_title_id
JOIN industries ind ON ind.industry_id = e.industry_id
JOIN countries c ON c.country_id = e.country_id
JOIN education_levels ed ON ed.education_level_id = e.education_level_id
JOIN company_sizes cs ON cs.company_size_id = e.company_size_id
JOIN hiring_trends ht ON ht.hiring_trend_id = e.hiring_trend_id
"""

EMP_DB_COLS = [
    "employee_id", "job_title_id", "industry_id", "country_id",
    "education_level_id", "company_size_id", "hiring_trend_id",
    "years_experience", "average_salary_usd", "work_hours_per_week",
    "ai_replacement_risk", "future_demand_score", "job_growth_2030",
    "performance_score", "job_satisfaction", "remote_work_possibility",
    "automation_level", "ai_tool_usage", "upskilling_needed",
]
STR_COLS = ["Job_Title", "Industry", "Country", "Education_Level",
            "Remote_Work_Possibility", "Automation_Level", "Company_Size",
            "AI_Tool_Usage", "Upskilling_Needed", "Hiring_Trend_2026"]


def norm_dec(v):
    return str(Decimal(str(v)).quantize(Decimal("0.01")))


def run_validation(conn, df):
    """Kembalikan (hasil_pemeriksaan, baris_info). hasil = [(nama, lulus, detail)]."""
    results, info = [], []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    n_csv = len(df)
    csv_skills = {r["Employee_ID"]: set(split_skills(r["Required_Skills"]))
                  for r in df.to_dict("records")}

    # --- 1. Jumlah baris ---
    n_emp = int(scalar(conn, "SELECT COUNT(*) FROM employees"))
    check("Jumlah baris employees = jumlah baris CSV", n_emp == n_csv,
          f"DB={n_emp}, CSV={n_csv}")
    n_ids = int(scalar(conn, "SELECT COUNT(DISTINCT employee_id) FROM employees"))
    check("employee_id unik semua", n_ids == n_csv, f"unik di DB={n_ids}")
    pairs_csv = sum(len(v) for v in csv_skills.values())
    pairs_db = int(scalar(conn, "SELECT COUNT(*) FROM employee_skills"))
    check("Jumlah pasangan employee-skill sama dengan CSV", pairs_db == pairs_csv,
          f"DB={pairs_db}, CSV={pairs_csv}")

    # --- 2. Nilai di tabel lookup ---
    for table, id_col, name_col, csv_col in LOOKUPS_FROM_CSV + LOOKUPS_SEEDED:
        db_vals = {r[0] for r in conn.execute(
            text(f"SELECT {name_col} FROM {table}")).fetchall()}
        csv_vals = set(df[csv_col])
        check(f"Lookup {table} berisi tepat nilai unik CSV", db_vals == csv_vals,
              f"DB={len(db_vals)} nilai, CSV={len(csv_vals)} nilai")
    db_sk = {r[0] for r in conn.execute(text("SELECT skill_name FROM skills")).fetchall()}
    csv_sk = set().union(*csv_skills.values())
    check("Lookup skills berisi tepat skill unik CSV", db_sk == csv_sk,
          f"DB={len(db_sk)} skill, CSV={len(csv_sk)} skill")

    # --- 3. Distribusi kelas target ---
    rows = conn.execute(text(
        "SELECT ht.trend_name, COUNT(*) FROM employees e "
        "JOIN hiring_trends ht ON ht.hiring_trend_id = e.hiring_trend_id "
        "GROUP BY ht.trend_name")).fetchall()
    db_dist = {r[0]: int(r[1]) for r in rows}
    csv_dist = {k: int(v) for k, v in df["Hiring_Trend_2026"].value_counts().items()}
    check("Distribusi kelas Hiring_Trend_2026 identik dengan CSV",
          db_dist == csv_dist, f"DB={db_dist}")
    info.append("Distribusi kelas target (DB vs CSV):")
    for k in sorted(csv_dist):
        info.append(f"  {k:10} DB={db_dist.get(k, 0):5}  CSV={csv_dist[k]:5}  "
                    f"({100 * csv_dist[k] / n_csv:.1f}%)")
    info.append(f"  Akurasi tebakan kelas mayoritas (acuan baseline): "
                f"{100 * max(csv_dist.values()) / n_csv:.2f}%")

    # --- 4. Tidak ada data hilang ---
    sums = ", ".join(f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)"
                     for c in EMP_DB_COLS)
    nulls = [int(x or 0) for x in conn.execute(text(
        f"SELECT {sums} FROM employees")).fetchone()]
    check("Tidak ada NULL di 19 kolom employees", sum(nulls) == 0,
          f"total NULL={sum(nulls)}")
    csv_empty = int((df == "").sum().sum())
    check("Tidak ada sel kosong di CSV", csv_empty == 0, f"sel kosong={csv_empty}")

    # --- 5. Skill per employee ---
    db_skills = {}
    for e, s in conn.execute(text(
            "SELECT es.employee_id, s.skill_name FROM employee_skills es "
            "JOIN skills s ON s.skill_id = es.skill_id")).fetchall():
        db_skills.setdefault(e, set()).add(s)
    without = [e for e in csv_skills if e not in db_skills]
    check("Setiap employee punya minimal satu skill", not without,
          f"tanpa skill={len(without)}")
    diff = [e for e in csv_skills if db_skills.get(e, set()) != csv_skills[e]]
    check("Himpunan skill tiap employee identik dengan CSV", not diff,
          f"berbeda={len(diff)}" + (f", contoh={diff[:3]}" if diff else ""))
    sizes = [len(v) for v in db_skills.values()] or [0]
    info.append(f"Skill per employee di DB: min={min(sizes)}, maks={max(sizes)}")

    # --- 6. Isi sel demi sel (JOIN 6 lookup, bentuk query Tahap 3) ---
    db = fetch_df(conn, DB_QUERY)
    check("JOIN 6 lookup menghasilkan semua baris (tidak ada FK yatim)",
          len(db) == n_csv, f"baris hasil JOIN={len(db)}")
    a = df.set_index("Employee_ID")
    b = db.set_index("Employee_ID")
    lost, extra = a.index.difference(b.index), b.index.difference(a.index)
    check("Himpunan Employee_ID di DB sama dengan CSV",
          len(lost) == 0 and len(extra) == 0,
          f"hilang di DB={len(lost)}, lebih di DB={len(extra)}")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    bad = {}
    for c in STR_COLS:
        m = a[c].astype(str) != b[c].astype(str)
        if m.any():
            bad[c] = (int(m.sum()), list(common[m.values][:2]))
    for c in INT_COLS:
        m = a[c].map(int) != b[c].map(int)
        if m.any():
            bad[c] = (int(m.sum()), list(common[m.values][:2]))
    for c in DEC_COLS:
        m = a[c].map(norm_dec) != b[c].map(norm_dec)
        if m.any():
            bad[c] = (int(m.sum()), list(common[m.values][:2]))
    check(f"Isi {len(common)} baris x 18 kolom non-skill identik dengan CSV",
          not bad, "0 sel berbeda" if not bad else f"kolom berbeda: {bad}")
    return results, info


def format_report(results, info, meta):
    lines = ["LAPORAN VALIDASI IMPOR CSV -> MYSQL", "=" * 40]
    lines += [f"{k}: {v}" for k, v in meta.items()]
    lines.append("")
    for name, ok, detail in results:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" +
                     (f"  ({detail})" if detail else ""))
    lines.append("")
    lines += info
    passed = sum(1 for _, ok, _ in results if ok)
    lines += ["", f"HASIL AKHIR: {passed}/{len(results)} pemeriksaan lulus -> "
              + ("SEMUA LULUS" if passed == len(results) else "ADA YANG GAGAL")]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Validasi impor (Tahap 2)")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--report", default="hasil_validasi_impor.txt")
    add_db_args(ap)
    args = ap.parse_args()
    try:
        df = read_csv_clean(args.csv)
        engine = make_engine(args)
        with engine.connect() as conn:
            try:
                version = str(scalar(conn, "SELECT VERSION()"))
            except Exception:
                version = "tidak diketahui"
            results, info = run_validation(conn, df)
    except Exception as e:
        print(f"GAGAL menjalankan validasi: {e}")
        hint = connection_hint(e)
        if hint:
            print("Petunjuk:", hint)
        sys.exit(2)
    meta = {"Waktu": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Versi server": version, "Database": args.database,
            "File CSV": args.csv, "Baris CSV": len(df)}
    report = format_report(results, info, meta)
    print(report)
    with open(args.report, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nLaporan disimpan: {args.report}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
