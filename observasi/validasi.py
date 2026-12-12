# -*- coding: utf-8 -*-
"""
validasi.py - aturan validasi observasi baru (Proyek 2, P2b).

Murni Python: tidak mengimpor database maupun Streamlit, sehingga bisa diuji
tanpa koneksi apa pun. Batas angka meniru CHECK constraint di schema_crud.sql
(yang sendiri meniru schema_ai_jobs.sql milik penelitian).
"""
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

SUMBER_SAH = ("uji_manual", "simulasi", "data_nyata")

# Kolom ENUM tetap (sama dengan ENUM di tabel employees penelitian).
ENUM_TETAP = {
    "remote_work_possibility": ("No", "Hybrid", "Yes"),
    "automation_level": ("Low", "Medium", "High"),
    "ai_tool_usage": ("Low", "Moderate", "High"),
    "upskilling_needed": ("No", "Yes"),
}

# Kolom kategori yang nilai sahnya dibaca dari DB penelitian (lihat referensi.py).
KOLOM_REFERENSI = ("job_title", "industry", "country", "education_level",
                   "company_size", "hiring_trend_2026")

# Kolom bilangan bulat: (batas bawah, batas atas), inklusif.
KOLOM_INT = {
    "years_experience": (0, 60),
    "average_salary_usd": (1, 4294967295),
    "work_hours_per_week": (1, 168),
    "job_growth_2030": (-32768, 32767),
}

# Kolom desimal DECIMAL(3,2): (batas bawah, batas atas), inklusif, maks 2 desimal.
KOLOM_DESIMAL = {
    "ai_replacement_risk": (0, 1),
    "future_demand_score": (0, 1),
    "performance_score": (1, 5),
    "job_satisfaction": (1, 5),
}

CATATAN_MAKS = 1000

# Urutan kolom data (tanpa observasi_id, dibuat_pada, diubah_pada).
KOLOM_DATA = (("sumber",) + KOLOM_REFERENSI + tuple(KOLOM_INT)
              + tuple(KOLOM_DESIMAL) + tuple(ENUM_TETAP) + ("catatan",))


class ValidationError(ValueError):
    """Input tidak valid. `errors` memuat pesan per kolom: {kolom: pesan}."""

    def __init__(self, errors):
        self.errors = dict(errors)
        super().__init__("; ".join(f"{k}: {v}" for k, v in self.errors.items()))


@dataclass(frozen=True)
class Referensi:
    """Daftar nilai sah untuk kolom kategori dan skill.

    `nilai` berbentuk {nama_kolom: himpunan nilai sah}; kunci yang dipakai:
    KOLOM_REFERENSI dan "skill".
    """
    nilai: dict

    def sah(self, kunci):
        return self.nilai.get(kunci, frozenset())


# ---------------------------------------------------------------- pembantu
_POLA_INT = re.compile(r"^[+-]?[0-9]+$")


def _kosong(nilai):
    return nilai is None or (isinstance(nilai, str) and nilai.strip() == "")


def _parse_int(nilai):
    """Terima int, float bulat, atau teks angka bulat. Tolak bool, NaN, 1.5."""
    if isinstance(nilai, bool):
        raise ValueError("harus bilangan bulat")
    if isinstance(nilai, int):
        return nilai
    if isinstance(nilai, float):
        if nilai.is_integer():       # NaN dan inf menghasilkan False
            return int(nilai)
        raise ValueError("harus bilangan bulat")
    if isinstance(nilai, str):
        s = nilai.strip()
        if _POLA_INT.match(s):
            return int(s)
    raise ValueError("harus bilangan bulat")


def _parse_dec2(nilai):
    """Terima angka/teks dengan paling banyak 2 desimal; kembalikan Decimal."""
    if isinstance(nilai, bool):
        raise ValueError("harus angka")
    try:
        if isinstance(nilai, float):
            if not math.isfinite(nilai):
                raise ValueError("harus angka")
            d = Decimal(str(nilai))
        elif isinstance(nilai, (int, Decimal)):
            d = Decimal(nilai)
        elif isinstance(nilai, str):
            d = Decimal(nilai.strip())
        else:
            raise ValueError("harus angka")
        if not d.is_finite():
            raise ValueError("harus angka")
        q = d.quantize(Decimal("0.01"))
    except InvalidOperation:
        raise ValueError("harus angka dengan paling banyak 2 desimal")
    if d != q:
        raise ValueError("paling banyak 2 angka desimal")
    return q


def _pilih(nilai, sah):
    if not isinstance(nilai, str):
        raise ValueError("harus berupa teks")
    s = nilai.strip()
    if s not in sah:
        if 0 < len(sah) <= 6:
            raise ValueError("harus salah satu dari: " + ", ".join(sorted(sah)))
        raise ValueError("tidak ada di daftar nilai sah")
    return s


def _catatan(nilai):
    if nilai is None:
        return None
    if not isinstance(nilai, str):
        raise ValueError("harus berupa teks")
    s = nilai.strip()
    if s == "":
        return None
    if len(s) > CATATAN_MAKS:
        raise ValueError(f"maksimal {CATATAN_MAKS} karakter")
    return s


def _bersihkan(kolom, nilai, ref):
    if kolom == "catatan":
        return _catatan(nilai)
    if _kosong(nilai):
        raise ValueError("wajib diisi")
    if kolom == "sumber":
        return _pilih(nilai, SUMBER_SAH)
    if kolom in ENUM_TETAP:
        return _pilih(nilai, ENUM_TETAP[kolom])
    if kolom in KOLOM_REFERENSI:
        return _pilih(nilai, ref.sah(kolom))
    if kolom in KOLOM_INT:
        lo, hi = KOLOM_INT[kolom]
        v = _parse_int(nilai)
        if not lo <= v <= hi:
            raise ValueError(f"harus antara {lo} dan {hi}")
        return v
    lo, hi = KOLOM_DESIMAL[kolom]          # kolom desimal
    d = _parse_dec2(nilai)
    if not lo <= d <= hi:
        raise ValueError(f"harus antara {lo} dan {hi}")
    return str(d)                          # teks "0.55": aman untuk MySQL dan SQLite


def _bersihkan_skills(skills, ref):
    if isinstance(skills, (str, bytes)) or not isinstance(skills, (list, tuple, set, frozenset)):
        raise ValueError("harus berupa daftar skill")
    hasil = []
    for s in skills:
        if not isinstance(s, str):
            raise ValueError("setiap skill harus berupa teks")
        s = s.strip()
        if s and s not in hasil:
            hasil.append(s)
    if not hasil:
        raise ValueError("minimal satu skill")
    tak_dikenal = [s for s in hasil if s not in ref.sah("skill")]
    if tak_dikenal:
        raise ValueError("skill tidak dikenal: " + ", ".join(tak_dikenal[:5]))
    return hasil


# ---------------------------------------------------------------- antarmuka
def validasi_observasi(data, skills, ref):
    """Validasi satu observasi. Mengembalikan (data_bersih, daftar_skill).

    Semua kesalahan dikumpulkan lalu dilempar sekaligus sebagai ValidationError,
    supaya pengguna melihat seluruh kolom yang salah dalam satu kali coba.
    """
    if not isinstance(data, dict):
        raise ValidationError({"data": "harus berupa kamus kolom -> nilai"})
    galat = {}
    for k in sorted(set(data) - set(KOLOM_DATA), key=str):
        galat[str(k)] = "kolom tidak dikenal"
    bersih = {}
    for kolom in KOLOM_DATA:
        try:
            bersih[kolom] = _bersihkan(kolom, data.get(kolom), ref)
        except ValueError as e:
            galat[kolom] = str(e)
    skills_bersih = []
    try:
        skills_bersih = _bersihkan_skills(skills, ref)
    except ValueError as e:
        galat["skills"] = str(e)
    if galat:
        raise ValidationError(galat)
    return bersih, skills_bersih


def validasi_id(nilai):
    """ID observasi harus bilangan bulat positif."""
    try:
        v = _parse_int(nilai)
    except ValueError:
        raise ValidationError({"observasi_id": "harus bilangan bulat positif"})
    if v < 1:
        raise ValidationError({"observasi_id": "harus bilangan bulat positif"})
    return v
