# -*- coding: utf-8 -*-
"""
ui.py - tab ke-6 dashboard: kelola observasi baru (Proyek 2, P2c).

Berkas ini TIPIS: hanya menampilkan formulir dan memanggil fungsi di repo.py.
Semua validasi dan akses database ada di validasi.py dan repo.py (yang diuji).
Tab ini menulis HANYA ke database ai_jobs_crud; tabel penelitian tidak disentuh.
"""
import pandas as pd
import streamlit as st

from .repo import (TREN_SAH, DataTidakDitemukan, KonfirmasiDiperlukan, RepoError,
                   ambil_observasi, daftar_observasi, hapus_observasi,
                   tambah_observasi, ubah_observasi)
from .validasi import (ENUM_TETAP, KOLOM_DESIMAL, KOLOM_INT, SUMBER_SAH,
                       ValidationError)

MENU = ["Daftar", "Tambah", "Ubah", "Hapus"]
SEMUA = "(semua)"
_FLASH = "_flash_observasi"


# ---------------------------------------------------------------- pesan
def _petunjuk(err):
    """Petunjuk untuk galat koneksi/skema. Khusus database CRUD (bukan schema_ai_jobs.sql)."""
    msg = str(err)
    if "Can't connect" in msg or "Connection refused" in msg or "2003" in msg:
        return "Server MySQL tidak terjangkau. Pastikan Laragon sudah Start All."
    if "Access denied" in msg or "1045" in msg:
        return ("User/password ditolak. Atur DB_USER / DB_PASSWORD "
                "(kata sandi lewat variabel lingkungan).")
    if "Unknown database" in msg or "1049" in msg:
        return "Database ai_jobs_crud belum ada. Jalankan schema_crud.sql."
    if "doesn't exist" in msg or "1146" in msg:
        return "Tabel CRUD belum ada. Jalankan schema_crud.sql."
    return ""


def _galat(e):
    if isinstance(e, ValidationError):
        st.error("Input belum valid. Perbaiki kolom berikut:")
        for kolom, pesan in e.errors.items():
            st.markdown(f"- **{kolom}**: {pesan}")
        return
    if isinstance(e, (KonfirmasiDiperlukan, DataTidakDitemukan)):
        st.warning(str(e))
        return
    st.error(str(e))
    sebab = e.__cause__
    if sebab is not None:
        hint = _petunjuk(sebab)
        if hint:
            st.info(hint)
        with st.expander("Detail galat"):
            st.code(str(sebab))


def _flash(pesan):
    st.session_state[_FLASH] = pesan


def _tampilkan_flash():
    pesan = st.session_state.pop(_FLASH, None)
    if pesan:
        st.success(pesan)


# ---------------------------------------------------------------- formulir
def _idx(pilihan, nilai):
    try:
        return list(pilihan).index(nilai)
    except ValueError:
        return 0


def _pilih(label, kolom, pilihan, a, kunci):
    pilihan = list(pilihan)
    return st.selectbox(label, pilihan, index=_idx(pilihan, a.get(kolom)),
                        key=f"{kunci}_{kolom}")


def _int(label, kolom, default, a, kunci, step=1):
    lo, hi = KOLOM_INT[kolom]
    return int(st.number_input(label, min_value=lo, max_value=hi,
                               value=int(a.get(kolom, default)), step=step,
                               key=f"{kunci}_{kolom}"))


def _desimal(label, kolom, default, a, kunci):
    lo, hi = KOLOM_DESIMAL[kolom]
    v = st.number_input(label, min_value=float(lo), max_value=float(hi),
                        value=float(a.get(kolom, default)), step=0.01, format="%.2f",
                        key=f"{kunci}_{kolom}")
    return round(float(v), 2)


def _bentuk_formulir(ref, awal, kunci):
    """Widget untuk semua kolom. Mengembalikan (data, skills). Dipanggil di dalam st.form."""
    a = awal or {}
    d = {}
    kiri, kanan = st.columns(2)
    with kiri:
        d["sumber"] = _pilih("Sumber data", "sumber", SUMBER_SAH, a, kunci)
        d["job_title"] = _pilih("Job_Title", "job_title", sorted(ref.sah("job_title")), a, kunci)
        d["industry"] = _pilih("Industry", "industry", sorted(ref.sah("industry")), a, kunci)
        d["country"] = _pilih("Country", "country", sorted(ref.sah("country")), a, kunci)
        d["education_level"] = _pilih("Education_Level", "education_level",
                                      sorted(ref.sah("education_level")), a, kunci)
        d["company_size"] = _pilih("Company_Size", "company_size",
                                   sorted(ref.sah("company_size")), a, kunci)
        d["years_experience"] = _int("Years_Experience", "years_experience", 5, a, kunci)
        d["average_salary_usd"] = _int("Average_Salary_USD", "average_salary_usd", 60000,
                                       a, kunci, step=1000)
        d["work_hours_per_week"] = _int("Work_Hours_Per_Week", "work_hours_per_week", 40, a, kunci)
        d["hiring_trend_2026"] = _pilih("Hiring_Trend_2026 (label diisi pengguna)",
                                        "hiring_trend_2026",
                                        sorted(ref.sah("hiring_trend_2026")), a, kunci)
    with kanan:
        d["ai_replacement_risk"] = _desimal("AI_Replacement_Risk (0 sampai 1)",
                                            "ai_replacement_risk", 0.50, a, kunci)
        d["future_demand_score"] = _desimal("Future_Demand_Score (0 sampai 1)",
                                            "future_demand_score", 0.50, a, kunci)
        d["job_growth_2030"] = _int("Job_Growth_2030", "job_growth_2030", 0, a, kunci)
        d["performance_score"] = _desimal("Performance_Score (1 sampai 5)",
                                          "performance_score", 3.00, a, kunci)
        d["job_satisfaction"] = _desimal("Job_Satisfaction (1 sampai 5)",
                                         "job_satisfaction", 3.00, a, kunci)
        for kolom, label in (("remote_work_possibility", "Remote_Work_Possibility"),
                             ("automation_level", "Automation_Level"),
                             ("ai_tool_usage", "AI_Tool_Usage"),
                             ("upskilling_needed", "Upskilling_Needed")):
            d[kolom] = _pilih(label, kolom, ENUM_TETAP[kolom], a, kunci)
        d["catatan"] = st.text_area("Catatan (opsional, maksimal 1000 karakter)",
                                    value=a.get("catatan") or "", max_chars=1000,
                                    key=f"{kunci}_catatan")
    skill_sah = sorted(ref.sah("skill"))
    skills = st.multiselect("Required_Skills (minimal satu)", skill_sah,
                            default=[s for s in a.get("skills", []) if s in skill_sah],
                            key=f"{kunci}_skills")
    return d, skills


# ---------------------------------------------------------------- menu
def _muat_daftar(eng, **filter_):
    try:
        return daftar_observasi(eng, **filter_)
    except (RepoError, ValidationError) as e:
        _galat(e)
        return None


def _tampil_detail(eng, oid):
    try:
        d = ambil_observasi(eng, oid)
    except (RepoError, ValidationError) as e:
        _galat(e)
        return
    if d is None:
        st.warning(f"Observasi dengan ID {oid} tidak ditemukan.")
        return
    d["skills"] = ", ".join(d["skills"])
    tabel = pd.DataFrame({"nilai": {k: ("" if v is None else str(v)) for k, v in d.items()}})
    st.dataframe(tabel)


def _menu_daftar(eng):
    c1, c2 = st.columns(2)
    sumber = c1.selectbox("Filter sumber", [SEMUA, *SUMBER_SAH], key="obs_f_sumber")
    tren = c2.selectbox("Filter hiring trend", [SEMUA, *TREN_SAH], key="obs_f_tren")
    baris = _muat_daftar(eng, sumber=None if sumber == SEMUA else sumber,
                         hiring_trend=None if tren == SEMUA else tren)
    if baris is None:
        return
    st.write(f"Jumlah baris: **{len(baris)}**")
    if not baris:
        st.info("Belum ada observasi. Tambahkan lewat menu Tambah.")
        return
    df = pd.DataFrame(baris)
    st.dataframe(df[["observasi_id", "sumber", "job_title", "industry", "country",
                     "hiring_trend_2026", "dibuat_pada", "diubah_pada"]], hide_index=True)
    oid = st.selectbox("Lihat detail ID", [b["observasi_id"] for b in baris],
                       key="obs_detail_id")
    _tampil_detail(eng, oid)


def _menu_tambah(eng, ref):
    st.write("Isi semua kolom lalu simpan. Setiap kolom divalidasi sebelum disimpan.")
    with st.form("form_tambah_obs"):
        data, skills = _bentuk_formulir(ref, None, "tambah")
        kirim = st.form_submit_button("Simpan observasi")
    if kirim:
        try:
            oid = tambah_observasi(eng, data, skills, ref)
        except (ValidationError, RepoError) as e:
            _galat(e)
        else:
            st.success(f"Observasi tersimpan dengan ID {oid}.")


def _pilih_id(eng, label, kunci):
    baris = _muat_daftar(eng)
    if baris is None:
        return None
    if not baris:
        st.info("Belum ada observasi.")
        return None
    return st.selectbox(label, [b["observasi_id"] for b in baris], key=kunci)


def _menu_ubah(eng, ref):
    oid = _pilih_id(eng, "Pilih ID yang diubah", "obs_ubah_id")
    if oid is None:
        return
    try:
        awal = ambil_observasi(eng, oid)
    except (RepoError, ValidationError) as e:
        _galat(e)
        return
    if awal is None:
        st.warning(f"Observasi dengan ID {oid} tidak ditemukan.")
        return
    with st.form(f"form_ubah_obs_{oid}"):
        data, skills = _bentuk_formulir(ref, awal, f"ubah{oid}")
        kirim = st.form_submit_button("Simpan perubahan")
    if kirim:
        try:
            ubah_observasi(eng, oid, data, skills, ref)
        except (ValidationError, RepoError) as e:
            _galat(e)
        else:
            _flash(f"Observasi ID {oid} berhasil diubah.")
            st.rerun()


def _menu_hapus(eng):
    oid = _pilih_id(eng, "Pilih ID yang dihapus", "obs_hapus_id")
    if oid is None:
        return
    _tampil_detail(eng, oid)
    st.warning("Penghapusan bersifat permanen dan tidak bisa dibatalkan.")
    yakin = st.checkbox("Saya yakin menghapus observasi ini secara permanen",
                        key=f"obs_yakin_{oid}")
    if st.button("Hapus", key=f"obs_hapus_btn_{oid}"):
        try:
            hapus_observasi(eng, oid, konfirmasi=yakin)
        except (ValidationError, RepoError) as e:
            _galat(e)
        else:
            _flash(f"Observasi ID {oid} berhasil dihapus.")
            st.rerun()


# ---------------------------------------------------------------- tab
def tab_kelola_observasi(get_engine_crud, load_referensi):
    """Isi tab ke-6. Dua argumen adalah fungsi (dari app.py) agar galat koneksi
    hanya tampil di tab ini dan tidak mengganggu tab 1 sampai 5."""
    st.subheader("Kelola observasi baru (CRUD)")
    st.info("Data di tab ini **bukan data penelitian** dan tidak mengubah hasil model. "
            "Observasi disimpan di database terpisah (`ai_jobs_crud`); model tidak dilatih ulang. "
            "Label `Hiring_Trend_2026` di sini diisi pengguna, bukan hasil prediksi. "
            "Baris bersumber `uji_manual` tidak boleh dipakai untuk klaim ilmiah.")
    _tampilkan_flash()
    try:
        ref = load_referensi()
    except Exception as e:  # noqa: BLE001 - tampilkan pesan yang bisa ditindaklanjuti
        st.error("Gagal membaca nilai acuan dari database penelitian (hanya SELECT).")
        hint = _petunjuk(e)
        if hint:
            st.info(hint)
        with st.expander("Detail galat"):
            st.code(str(e))
        return
    eng = get_engine_crud()
    menu = st.radio("Menu", MENU, horizontal=True, key="obs_menu")
    if menu == "Daftar":
        _menu_daftar(eng)
    elif menu == "Tambah":
        _menu_tambah(eng, ref)
    elif menu == "Ubah":
        _menu_ubah(eng, ref)
    else:
        _menu_hapus(eng)
