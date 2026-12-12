# -*- coding: utf-8 -*-
"""
ui_latih.py - tab ke-7 dashboard: pelatihan ulang dengan observasi CRUD (Proyek 2, P3 / L4).

Pilihan dosen: HANYA menunjukkan perubahan performa (tidak ada prediksi data baru).

Berkas ini TIPIS: hanya menampilkan kontrol dan hasil, lalu memanggil latih_ulang.py
(yang berisi seluruh logika). Yang dibaca: database penelitian (SELECT), figures/hasil_skenario_X.json,
dan observasi CRUD (SELECT). Yang ditulis: HANYA tabel riwayat_pelatihan di ai_jobs_crud,
dan hanya bila kotak "catat ke riwayat" dicentang. Berkas figures/ tidak pernah diubah.
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

from .latih_ulang import (KELAS, P0, SUMBER_BOLEH, LatihUlangError, ReproduksiGagal,
                          daftar_riwayat, hitung_per_sumber, jalankan, kesimpulan,
                          ringkas_pilihan)

_HASIL = "_hasil_latih_ulang"
PATOKAN_PERSEN = 5.0   # patokan kasar peringatan; BUKAN hasil penelitian


def _koma(x, nd=4):
    return f"{x:.{nd}f}".replace(".", ",")


def _petunjuk(err):
    msg = str(err)
    if "Can't connect" in msg or "Connection refused" in msg or "2003" in msg:
        return "Server MySQL tidak terjangkau. Pastikan Laragon sudah Start All."
    if "Access denied" in msg or "1045" in msg:
        return ("User/password ditolak. Atur DB_USER / DB_PASSWORD "
                "(kata sandi lewat variabel lingkungan).")
    if "Unknown database" in msg or "1049" in msg:
        return "Database belum ada. Jalankan schema_crud.sql dan schema_riwayat_pelatihan.sql."
    if "riwayat_pelatihan" in msg and ("doesn't exist" in msg or "1146" in msg):
        return "Tabel riwayat belum ada. Jalankan schema_riwayat_pelatihan.sql."
    if "doesn't exist" in msg or "1146" in msg:
        return "Tabel belum ada. Jalankan schema_crud.sql dan schema_riwayat_pelatihan.sql."
    if "hasil_skenario" in msg or "No such file" in msg:
        return "Berkas figures/hasil_skenario_A.json atau _B.json tidak ditemukan. Jalankan notebook Tahap 3."
    return ""


def _tampil_galat(e, judul):
    st.error(judul)
    hint = _petunjuk(e)
    if hint:
        st.info(hint)
    with st.expander("Detail galat"):
        st.code(str(e))


def gambar_perbandingan(h):
    """Akurasi model resmi dan baru dengan interval Wilson 95%, garis 1/3, dan rentang kontrol keacakan."""
    r, b, kb = h["resmi"], h["baru"], h["kontrol_benih"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    nama = ["Model resmi", "Model baru"]
    nilai = [r["akurasi"], b["akurasi"]]
    bawah = [r["akurasi"] - r["ci95"][0], b["akurasi"] - b["ci95"][0]]
    atas = [r["ci95"][1] - r["akurasi"], b["ci95"][1] - b["akurasi"]]
    if kb["n"]:
        ax.axhspan(kb["min"], kb["maks"], color="#b8c4d6", alpha=0.45, lw=0,
                   label=f"Rentang kontrol keacakan ({kb['n']} benih lain + benih 42)")
    ax.bar(nama, nilai, width=0.5, color=["#6b7a90", "#2f5d9e"], zorder=2)
    ax.errorbar(nama, nilai, yerr=[bawah, atas], fmt="none", ecolor="#222222", capsize=5, lw=1.3, zorder=3)
    ax.axhline(P0, color="#b03a2e", ls="--", lw=1.2, zorder=4, label="Tebakan acak (1/3)")
    for i, v in enumerate(nilai):
        ax.text(i, 0.012, _koma(v), ha="center", va="bottom", color="white", fontsize=10, zorder=5)
    ax.set_ylim(0, 0.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.set_ylabel("Akurasi pada 600 data uji")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.set_title("Akurasi dan interval Wilson 95%", fontsize=10)
    fig.tight_layout()
    return fig


def tabel_perbandingan(h):
    r, b = h["resmi"], h["baru"]
    return pd.DataFrame({
        "Model resmi": [_koma(r["akurasi"]), _koma(r["f1_makro"]),
                        f"[{_koma(r['ci95'][0])}; {_koma(r['ci95'][1])}]", _koma(r["p_binomial"])],
        "Model baru": [_koma(b["akurasi"]), _koma(b["f1_makro"]),
                       f"[{_koma(b['ci95'][0])}; {_koma(b['ci95'][1])}]", _koma(b["p_binomial"])],
    }, index=["Akurasi", "F1 makro", "Interval Wilson 95% akurasi", "p binomial vs 1/3"])


def tampilkan_hasil(h):
    st.markdown(f"#### Hasil pelatihan ulang Skenario {h['skenario']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Data latih resmi", h["n_latih_resmi"])
    c2.metric("Observasi CRUD ikut dilatih", h["n_tambahan"])
    c3.metric("Data uji (tetap)", h["n_uji"])
    if h["n_dikeluarkan"]:
        st.warning(f"{h['n_dikeluarkan']} observasi dikeluarkan karena fiturnya identik dengan salah satu "
                   "baris data uji (mencegah model 'melihat soal ujian').")
    st.caption("Sebaran kelas data tambahan: " + ", ".join(f"{k} {v}" for k, v in h["sebaran_tambahan"].items()))

    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.dataframe(tabel_perbandingan(h))
        m = h["mcnemar"]
        st.markdown(f"**McNemar, model baru vs resmi:** b (resmi benar, baru salah) = {m['b']}, "
                    f"c (resmi salah, baru benar) = {m['c']}, p = {_koma(m['p'])}")
        kb = h["kontrol_benih"]
        if kb["n"]:
            st.markdown(f"**Kontrol keacakan:** akurasi model resmi dengan benih acak berbeda berkisar "
                        f"{_koma(kb['min'])} sampai {_koma(kb['maks'])}, tanpa data baru.")
    with kanan:
        fig = gambar_perbandingan(h)
        st.pyplot(fig)
        plt.close(fig)
    st.markdown("**Kesimpulan (alfa 0,05):**")
    for k in kesimpulan(h):
        st.markdown("- " + k)
    if h.get("riwayat_id"):
        st.success(f"Tercatat di riwayat dengan riwayat_id = {h['riwayat_id']}.")
    st.caption("Ini hasil fitur pelatihan ulang, BUKAN hasil artikel. Hasil artikel tetap berasal dari "
               "notebook Tahap 3 dan tidak berubah.")


def _riwayat(eng_crud):
    st.markdown("#### Riwayat pelatihan ulang")
    try:
        r = daftar_riwayat(eng_crud, batas=50)
    except Exception as e:  # noqa: BLE001
        _tampil_galat(e, "Gagal membaca riwayat pelatihan.")
        return
    if r.empty:
        st.caption("Belum ada pelatihan ulang yang dicatat.")
        return
    t = pd.DataFrame({
        "ID": r["riwayat_id"], "Waktu": r["dibuat_pada"].astype(str), "Skenario": r["skenario"],
        "Sumber": r["sumber_dipakai"], "Tambahan": r["n_tambahan"], "Dikeluarkan": r["n_dikeluarkan"],
        "Akurasi resmi": r["akurasi_resmi"].astype(float).map(_koma),
        "Akurasi baru": r["akurasi_baru"].astype(float).map(_koma),
        "p McNemar": r["p_mcnemar"].astype(float).map(_koma),
        "Rentang kontrol": [f"{_koma(float(a))} sampai {_koma(float(b))}" if pd.notna(a) and pd.notna(b) else "-"
                            for a, b in zip(r["kontrol_akurasi_min"], r["kontrol_akurasi_maks"])],
    })
    st.dataframe(t, hide_index=True)


def tab_latih_ulang(get_engine, get_engine_crud, fig_dir):
    """Isi tab ke-7. get_engine / get_engine_crud adalah fungsi dari app.py;
    fig_dir adalah folder figures/ (hanya dibaca)."""
    st.subheader("Pelatihan ulang model dengan observasi CRUD")
    st.info("Fitur ini menunjukkan **perubahan performa**, bukan alat prediksi. Model resmi dan model baru "
            "diuji pada **600 data uji resmi yang sama**; observasi CRUD hanya menambah data latih. "
            "Label tren pada observasi diisi pengguna, bukan hasil model. Observasi bersumber `uji_manual` "
            "tidak pernah ikut dilatih. Hasil di sini **bukan hasil artikel**.")
    try:
        eng_crud = get_engine_crud()
        jumlah = hitung_per_sumber(eng_crud)
    except Exception as e:  # noqa: BLE001
        _tampil_galat(e, "Gagal membaca observasi CRUD.")
        return

    st.markdown("#### 1. Observasi yang tersedia")
    k1, k2, k3 = st.columns(3)
    k1.metric("data_nyata", jumlah["data_nyata"])
    k2.metric("simulasi", jumlah["simulasi"])
    k3.metric("uji_manual (tidak dipakai)", jumlah["uji_manual"])

    st.markdown("#### 2. Pengaturan")
    skenario = st.radio("Skenario fitur", ["A", "B"], horizontal=True, key="lu_skenario",
                        help="A = hanya karakteristik pekerjaan (utama). B = A + tiga indikator proyeksi.")
    sumber = st.multiselect("Sumber observasi yang ikut dilatih", list(SUMBER_BOLEH),
                            default=["data_nyata"], key="lu_sumber",
                            help="uji_manual sengaja tidak tersedia.")
    if "simulasi" in sumber:
        st.warning("Data simulasi hanya untuk demonstrasi, bukan bukti ilmiah.")
    catat = st.checkbox("Catat hasil ke riwayat (tabel riwayat_pelatihan di ai_jobs_crud)",
                        value=True, key="lu_catat")

    ringkas = None
    if sumber:
        try:
            ringkas = ringkas_pilihan(eng_crud, sumber)
        except Exception as e:  # noqa: BLE001
            _tampil_galat(e, "Gagal meringkas observasi terpilih.")
            return
        st.caption(f"Terpilih: {ringkas['n']} observasi (" + ", ".join(
            f"{k} {ringkas['sebaran'][k]}" for k in KELAS) + ").")
        if ringkas["n"] == 0:
            st.warning("Tidak ada observasi pada sumber terpilih, sehingga tombol latih ulang dinonaktifkan. "
                       "Tambahkan observasi di tab \"Kelola observasi baru\" lebih dulu.")
        else:
            persen = ringkas["n"] / 2400 * 100
            if persen < PATOKAN_PERSEN:
                st.warning(f"Tambahan hanya {_koma(persen, 1)}% dari 2.400 data latih (patokan kasar: di bawah "
                           f"{PATOKAN_PERSEN:.0f}%). Perubahan akurasi hampir pasti di dalam rentang kontrol "
                           "keacakan dan tidak bisa dikaitkan dengan data baru.")
    else:
        st.warning("Pilih minimal satu sumber.")

    st.markdown("#### 3. Latih ulang")
    st.caption("Proses melatih 12 model Random Forest (model resmi, model baru, dan 10 model kontrol "
               "dengan benih acak lain) dan bisa memakan waktu beberapa puluh detik.")
    kosong = (not sumber) or (ringkas is not None and ringkas["n"] == 0)
    if st.button("Latih ulang", key="lu_tombol", disabled=kosong):
        try:
            with st.spinner("Melatih ulang model ..."):
                h = jalankan(get_engine(), eng_crud, skenario, sumber, fig_dir=str(fig_dir), simpan=catat)
            st.session_state[_HASIL] = h
        except ReproduksiGagal as e:
            st.session_state.pop(_HASIL, None)
            st.error("Reproduksi model resmi gagal. Tidak ada yang disimpan.")
            st.code(str(e))
        except LatihUlangError as e:
            st.session_state.pop(_HASIL, None)
            st.warning(str(e))
        except Exception as e:  # noqa: BLE001
            st.session_state.pop(_HASIL, None)
            _tampil_galat(e, "Pelatihan ulang gagal. Tidak ada yang disimpan.")

    h = st.session_state.get(_HASIL)
    if h is not None:
        tampilkan_hasil(h)
    st.divider()
    _riwayat(eng_crud)
