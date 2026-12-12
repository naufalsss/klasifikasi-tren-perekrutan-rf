# -*- coding: utf-8 -*-
"""
Tahap 3C (tambahan, POST HOC): penilaian kalibrasi peluang pada data uji.

Pertanyaan: apakah peluang yang dikeluarkan model sesuai dengan kenyataan?
(Akurasi hanya menilai label; kalibrasi menilai keyakinan model.)

Setiap langkah punya dasar:
  - Brier score multikelas: definisi asli Brier (1950), Monthly Weather Review 78(1):1-3,
    doi:10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2. Dipakai Jia (2026) [13 di naskah]
    sebagai ukuran kalibrasi peluang. Butir C Validation Rigor Score dan butir 8 checklist SLR.
  - Kurva kalibrasi (reliability curve): butir C SLR ("calibration curve, Brier score").
    Jia [13] menulis bahwa Brier hanya ringkasan tunggal, bukan penilaian kurva reliabilitas
    penuh, sehingga kurva ditambahkan. Kelas dinilai satu lawan sisanya, pengaturan bawaan
    sklearn.calibration.calibration_curve (5 bin seragam).
  - Pembanding naif: DummyClassifier(strategy="prior") (peluang = proporsi kelas data latih)
    dan tebakan seragam 1/3 (Brier = 2/3). Butir 4 checklist SLR (baseline naif).
  - Interval kepercayaan 95%: 1.000 bootstrap berstrata pada data uji; selisih model vs Dummy
    dengan bootstrap berpasangan pada sampel bootstrap yang sama. Prosedur yang sama dengan Jia [13].
  - ROC-AUC makro satu lawan sisanya (0,5 = menebak): dipakai Jia [13] dan Junquera dan Kern [10];
    ringkasan ROC-AUC di SLR. CI dengan sampel bootstrap yang sama.
  - CI 95% untuk F1 makro: butir 5 checklist SLR (metrik imbalance-aware dengan CI); Jia [13]
    memberi CI bootstrap untuk semua metrik data uji. CI dengan sampel bootstrap yang sama.
Tidak dilakukan (tidak ada dasar di sumber di atas atau tidak bermakna di sini): kalibrasi ulang
(Platt/isotonic), log loss, ECE, penyetelan ambang keputusan.

Aturan: hanya MEMBACA MySQL; data, split, fitur, encoding, dan hiperparameter sama dengan Tahap 3
(random_state = 42). Skrip berhenti bila jumlah tebakan benar tidak sama dengan Tahap 3.
Berkas Tahap 3 tidak diubah; keluaran baru: figures/hasil_kalibrasi.json, figures/kalibrasi.png.

Cara pakai (satu folder dengan common.py, tahap3b_uji_permutasi_tost.py, dan figures/):
    python tahap3c_kalibrasi.py
Password MySQL dari variabel lingkungan DB_PASSWORD (sama seperti Tahap 2).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

sys.path.insert(0, os.getcwd())
import tahap3b_uji_permutasi_tost as t3b   # noqa: E402  (data, fitur, dan pipeline RF yang sama)

RANDOM_STATE = t3b.RANDOM_STATE
SEED_BOOTSTRAP = 42             # ditetapkan sebelum melihat hasil
N_BOOT = 1000                   # sama dengan Jia [13]
FIG_DIR = t3b.FIG_DIR
# jumlah tebakan benar Tahap 3 (n uji 600): RF dari ringkasan, regresi logistik dari hasil_baseline_lr.json
BENAR_TAHAP3 = {("RF", "A"): 190, ("RF", "B"): 215, ("LR", "A"): 211, ("LR", "B"): 204}


def build_lr(scenario, skill_feats, **lr_params):
    """Salinan build_lr dari sel regresi logistik notebook v3 (tidak diubah)."""
    ordinal_scaled = Pipeline([
        ("ord", OrdinalEncoder(categories=[t3b.ORDINAL_ORDER[c] for c in t3b.ORDINAL_COLS])),
        ("sc", StandardScaler())])
    pre = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), t3b.NOMINAL_COLS),
         ("ordinal", ordinal_scaled, t3b.ORDINAL_COLS),
         ("num", StandardScaler(), t3b.SCENARIO_NUM[scenario]),
         ("skills", "passthrough", skill_feats)],
        remainder="drop", verbose_feature_names_out=False)
    lr = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **lr_params)
    return Pipeline([("prep", pre), ("lr", lr)])


def brier_multikelas(Y, P):
    """Brier (1950): rata-rata jumlah kuadrat selisih peluang dan kenyataan (0 sampai 2)."""
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def bootstrap_berstrata(y_idx, rng):
    """Satu sampel bootstrap berstrata: tiap kelas diambil ulang sebanyak jumlah aslinya."""
    return np.concatenate([rng.choice(np.flatnonzero(y_idx == k), size=int((y_idx == k).sum()), replace=True)
                           for k in np.unique(y_idx)])


def main():
    # pemeriksaan rumus: tebakan seragam 1/3 pada 3 kelas harus memberi Brier 2/3
    assert abs(brier_multikelas(np.eye(3), np.full((3, 3), 1 / 3)) - 2 / 3) < 1e-12

    print("scikit-learn", sklearn.__version__, "| pandas", pd.__version__, "| numpy", np.__version__)
    df, skill_matrix = t3b.load_data()
    skill_feats = ["skill_" + s for s in skill_matrix.columns]
    y = df[t3b.TARGET].astype(object)
    pos_train, pos_test = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    y_train, y_test = y.iloc[pos_train], y.iloc[pos_test]
    with open(os.path.join(FIG_DIR, "hasil_baseline_lr.json"), encoding="utf-8") as f:
        lr_info = json.load(f)

    peluang, kelas, f1_tahap3 = {}, None, {}
    for sc in ["A", "B"]:
        X = t3b.make_X(df, skill_matrix, sc)
        Xtr, Xte = X.iloc[pos_train], X.iloc[pos_test]
        rf_params, _, f1_tahap3[f"RF {sc}"] = t3b.load_best_params(sc)
        f1_tahap3[f"LR {sc}"] = float(lr_info[sc]["test"]["f1_macro"])
        modelnya = {"RF": t3b.build_pipeline(sc, skill_feats, -1, **rf_params),
                    "LR": build_lr(sc, skill_feats, C=lr_info[sc]["best_C"])}
        for nama, m in modelnya.items():
            m.fit(Xtr, y_train)
            benar = int((m.predict(Xte) == y_test.values).sum())
            if benar != BENAR_TAHAP3[(nama, sc)]:
                sys.exit(f"BERHENTI: {nama} {sc} benar {benar}, Tahap 3 {BENAR_TAHAP3[(nama, sc)]}. "
                         "Periksa data/lingkungan sebelum melanjutkan.")
            print(f"  [{nama} {sc}] reproduksi OK: {benar}/600 benar")
            kelas = list(m.classes_) if kelas is None else kelas
            assert list(m.classes_) == kelas
            peluang[f"{nama} {sc}"] = m.predict_proba(Xte)
    dummy = DummyClassifier(strategy="prior").fit(np.zeros((len(y_train), 1)), y_train)
    assert list(dummy.classes_) == kelas
    peluang["Dummy prior"] = dummy.predict_proba(np.zeros((len(y_test), 1)))

    y_idx = np.array([kelas.index(v) for v in y_test.values])
    Y = np.eye(len(kelas))[y_idx]
    rng = np.random.default_rng(SEED_BOOTSTRAP)
    sampel = [bootstrap_berstrata(y_idx, rng) for _ in range(N_BOOT)]
    nama_model = ["RF A", "RF B", "LR A", "LR B", "Dummy prior"]
    boot = {n: np.array([brier_multikelas(Y[i], peluang[n][i]) for i in sampel]) for n in nama_model}

    hasil = {}
    print("\n=== Brier score multikelas pada data uji (n = %d; seragam 1/3 = %.4f) ===" % (len(y_test), 2 / 3))
    for n in nama_model:
        P = peluang[n]
        d = boot[n] - boot["Dummy prior"]
        hasil[n] = {
            "brier": brier_multikelas(Y, P),
            "brier_ci95": [float(np.quantile(boot[n], 0.025)), float(np.quantile(boot[n], 0.975))],
            "selisih_vs_dummy_prior": brier_multikelas(Y, P) - brier_multikelas(Y, peluang["Dummy prior"]),
            "selisih_ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "peluang_maks_rata2": float(P.max(axis=1).mean()),
            "peluang_maks_rentang": [float(P.max(axis=1).min()), float(P.max(axis=1).max())],
        }
        h = hasil[n]
        print(f"  {n:12s} Brier {h['brier']:.4f} [{h['brier_ci95'][0]:.4f}; {h['brier_ci95'][1]:.4f}] | "
              f"selisih vs Dummy prior {h['selisih_vs_dummy_prior']:+.4f} "
              f"[{h['selisih_ci95'][0]:+.4f}; {h['selisih_ci95'][1]:+.4f}] | "
              f"keyakinan tebakan rata-rata {h['peluang_maks_rata2']:.4f}")

    print("\n=== ROC-AUC makro (satu lawan sisanya; 0,5 = menebak) dan F1 makro, CI 95% bootstrap ===")
    semua = np.arange(len(y_idx))
    for n in ["RF A", "RF B", "LR A", "LR B"]:
        P = peluang[n]
        pred = P.argmax(axis=1)
        auc = lambda i: float(roc_auc_score(y_idx[i], P[i], multi_class="ovr", average="macro"))  # noqa: E731
        f1 = lambda i: float(f1_score(y_idx[i], pred[i], average="macro"))  # noqa: E731
        # pemeriksaan: F1 dari peluang harus sama dengan F1 Tahap 3 (tebakan = peluang terbesar)
        assert abs(f1(semua) - f1_tahap3[n]) < 1e-9, f"F1 {n} beda dengan Tahap 3"
        auc_b = np.array([auc(i) for i in sampel])
        f1_b = np.array([f1(i) for i in sampel])
        hasil[n].update({
            "auc_ovr_makro": auc(semua),
            "auc_ci95": [float(np.quantile(auc_b, 0.025)), float(np.quantile(auc_b, 0.975))],
            "f1_makro": f1(semua),
            "f1_ci95": [float(np.quantile(f1_b, 0.025)), float(np.quantile(f1_b, 0.975))],
        })
        h = hasil[n]
        print(f"  {n:5s} ROC-AUC {h['auc_ovr_makro']:.4f} [{h['auc_ci95'][0]:.4f}; {h['auc_ci95'][1]:.4f}] | "
              f"F1 makro {h['f1_makro']:.4f} [{h['f1_ci95'][0]:.4f}; {h['f1_ci95'][1]:.4f}]")

    # kurva kalibrasi satu lawan sisanya (pengaturan bawaan scikit-learn)
    kurva = {}
    for n in ["RF A", "RF B", "LR A", "LR B"]:
        kurva[n] = {}
        for k, nm in enumerate(kelas):
            frac, mean = calibration_curve(Y[:, k], peluang[n][:, k])
            kurva[n][nm] = {"rata2_peluang": mean.tolist(), "proporsi_nyata": frac.tolist()}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), sharex=True, sharey=True)
    gaya = {kelas[0]: "o-", kelas[1]: "s--", kelas[2]: "^:"}
    for ax, n in zip(axes, ["RF A", "RF B", "LR A", "LR B"]):
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, label="Kalibrasi sempurna")
        for nm in kelas:
            ax.plot(kurva[n][nm]["rata2_peluang"], kurva[n][nm]["proporsi_nyata"], gaya[nm],
                    color="black", ms=3, lw=1, label=nm)
        ax.set_title(f"{n} (Brier {hasil[n]['brier']:.3f})", fontsize=9)
        ax.set_xlabel("Rata-rata peluang", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Proporsi nyata", fontsize=8)
    axes[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    path_fig = os.path.join(FIG_DIR, "kalibrasi.png")
    fig.savefig(path_fig, dpi=300)

    out = {"catatan": "POST HOC. Dijalankan oleh pengguna; angka resmi berasal dari berkas ini.",
           "n_uji": int(len(y_test)), "kelas": kelas, "brier_seragam": 2 / 3,
           "n_boot": N_BOOT, "seed_bootstrap": SEED_BOOTSTRAP, "random_state": RANDOM_STATE,
           "versi": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
           "brier": hasil,  # berisi juga auc_ovr_makro, auc_ci95, f1_makro, f1_ci95 untuk RF dan LR
           "kurva_kalibrasi": kurva, "gambar": path_fig}
    with open(os.path.join(FIG_DIR, "hasil_kalibrasi.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nTersimpan: figures/hasil_kalibrasi.json,", path_fig)


if __name__ == "__main__":
    main()
