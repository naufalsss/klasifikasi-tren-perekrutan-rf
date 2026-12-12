# -*- coding: utf-8 -*-
"""
common.py - fungsi bersama untuk Tahap 2 (impor dan validasi).
Dipakai oleh import_csv_to_mysql.py dan validate_import.py.
"""
import argparse
import os
from decimal import Decimal, InvalidOperation

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

DB_NAME_DEFAULT = "ai_jobs_hiring_trend"

CSV_COLUMNS = [
    "Employee_ID", "Job_Title", "Industry", "Country", "Education_Level",
    "Years_Experience", "AI_Replacement_Risk", "Future_Demand_Score",
    "Remote_Work_Possibility", "Average_Salary_USD", "Required_Skills",
    "Automation_Level", "Job_Growth_2030", "Work_Hours_Per_Week",
    "Company_Size", "AI_Tool_Usage", "Performance_Score", "Upskilling_Needed",
    "Job_Satisfaction", "Hiring_Trend_2026",
]
INT_COLS = ["Years_Experience", "Average_Salary_USD", "Job_Growth_2030",
            "Work_Hours_Per_Week"]
DEC_COLS = ["AI_Replacement_Risk", "Future_Demand_Score", "Performance_Score",
            "Job_Satisfaction"]

# (tabel, kolom id, kolom nama, kolom CSV)
LOOKUPS_FROM_CSV = [
    ("job_titles", "job_title_id", "job_title_name", "Job_Title"),
    ("industries", "industry_id", "industry_name", "Industry"),
    ("countries", "country_id", "country_name", "Country"),
]
# Sudah diisi oleh schema_ai_jobs.sql; skrip impor hanya memeriksa kecocokannya.
LOOKUPS_SEEDED = [
    ("education_levels", "education_level_id", "education_name", "Education_Level"),
    ("company_sizes", "company_size_id", "size_name", "Company_Size"),
    ("hiring_trends", "hiring_trend_id", "trend_name", "Hiring_Trend_2026"),
]


def add_db_args(parser):
    """Argumen koneksi. Password HANYA dari variabel lingkungan DB_PASSWORD."""
    parser.add_argument("--host", default=os.environ.get("DB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("DB_PORT", "3306")))
    parser.add_argument("--user", default=os.environ.get("DB_USER", "root"))
    parser.add_argument("--database",
                        default=os.environ.get("DB_NAME", DB_NAME_DEFAULT))


def make_engine(args):
    password = os.environ.get("DB_PASSWORD", "")
    url = URL.create(
        "mysql+pymysql",
        username=args.user,
        password=password or None,   # root Laragon bawaan: password kosong
        host=args.host,
        port=args.port,
        database=args.database,
        query={"charset": "utf8mb4"},
    )
    return create_engine(url, pool_pre_ping=True)


def connection_hint(err):
    msg = str(err)
    if "Can't connect" in msg or "Connection refused" in msg or "2003" in msg:
        return "Server MySQL tidak terjangkau. Pastikan Laragon sudah Start All."
    if "Access denied" in msg or "1045" in msg:
        return ("User/password ditolak. Atur DB_USER / DB_PASSWORD "
                "(password lewat variabel lingkungan, bukan argumen).")
    if "Unknown database" in msg or "1049" in msg:
        return "Database belum ada. Jalankan schema_ai_jobs.sql dulu (Tahap 1)."
    if "cryptography" in msg:
        return "Jalankan: pip install cryptography"
    if "doesn't exist" in msg or "1146" in msg:
        return "Tabel belum ada. Jalankan schema_ai_jobs.sql dulu (Tahap 1)."
    return ""


def to_int(value, col):
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"Kolom {col} berisi nilai bukan bilangan bulat: {value!r}")


def to_dec2(value, col="?"):
    """Teks desimal -> teks dengan tepat 2 angka desimal (kolom DECIMAL(3,2))."""
    try:
        d = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"Kolom {col} berisi nilai bukan angka: {value!r}")
    q = d.quantize(Decimal("0.01"))
    if d != q:
        raise ValueError(f"Kolom {col}: {value!r} punya lebih dari 2 desimal "
                         "dan akan kehilangan presisi")
    return str(q)


def split_skills(cell):
    """'Python, SQL, AWS' -> ['Python', 'SQL', 'AWS'] (tanpa duplikat, urutan asli)."""
    out = []
    for s in cell.split(","):
        s = s.strip()
        if s and s not in out:
            out.append(s)
    return out


def read_csv_clean(path):
    """Baca CSV sebagai teks, rapikan spasi, dan pastikan layak diimpor."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in CSV_COLUMNS]
    if missing or extra:
        raise ValueError(f"Kolom CSV tidak sesuai. Hilang: {missing}, lebih: {extra}")
    for c in CSV_COLUMNS:
        df[c] = df[c].str.strip()
    empty = {c: int((df[c] == "").sum()) for c in CSV_COLUMNS if (df[c] == "").any()}
    if empty:
        raise ValueError(f"Ada sel kosong di CSV: {empty}")
    if df["Employee_ID"].duplicated().any():
        raise ValueError("Employee_ID di CSV tidak unik")
    for c in INT_COLS:
        df[c].map(lambda v, c=c: to_int(v, c))
    for c in DEC_COLS:
        df[c].map(lambda v, c=c: to_dec2(v, c))
    return df[CSV_COLUMNS].copy()


def scalar(conn, sql):
    return conn.execute(text(sql)).scalar()


def fetch_df(conn, sql):
    res = conn.execute(text(sql))
    cols = list(res.keys())
    rows = [tuple(r) for r in res.fetchall()]
    return pd.DataFrame(rows, columns=cols)
