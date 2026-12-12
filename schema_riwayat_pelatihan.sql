-- ============================================================
-- Proyek 2, P3 (L2): tabel riwayat pelatihan ulang
-- Ditambahkan ke database ai_jobs_crud (BUKAN database penelitian).
-- Aman dijalankan ulang: CREATE ... IF NOT EXISTS, tidak menghapus apa pun.
-- Kompatibel MySQL 8.0.16+ (CHECK ditegakkan) / MySQL 8.4.
--
-- Satu baris = satu kali pelatihan ulang. Tabel ini hanya MENCATAT hasil;
-- hasil artikel (berkas figures/ dari notebook resmi) tidak pernah diubah.
-- ============================================================

USE ai_jobs_crud;

CREATE TABLE IF NOT EXISTS riwayat_pelatihan (
  riwayat_id            INT UNSIGNED NOT NULL AUTO_INCREMENT,
  dibuat_pada           DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  skenario              CHAR(1)      NOT NULL COMMENT 'A atau B',
  sumber_dipakai        VARCHAR(40)  NOT NULL COMMENT 'mis. data_nyata atau data_nyata,simulasi',
  n_latih_resmi         SMALLINT UNSIGNED NOT NULL COMMENT 'Data latih resmi (2400)',
  n_tambahan            INT UNSIGNED NOT NULL COMMENT 'Observasi CRUD yang ikut dilatih',
  n_dikeluarkan         INT UNSIGNED NOT NULL COMMENT 'Observasi CRUD yang dikeluarkan karena sama dengan data uji',
  n_uji                 SMALLINT UNSIGNED NOT NULL COMMENT 'Data uji resmi (600), tidak pernah berubah',
  sebaran_tambahan      VARCHAR(200) NOT NULL COMMENT 'JSON jumlah per kelas pada data tambahan',
  akurasi_resmi         DECIMAL(6,4) NOT NULL,
  f1_makro_resmi        DECIMAL(6,4) NOT NULL,
  akurasi_baru          DECIMAL(6,4) NOT NULL,
  f1_makro_baru         DECIMAL(6,4) NOT NULL,
  ci95_bawah_baru       DECIMAL(6,4) NOT NULL COMMENT 'Interval Wilson 95% akurasi model baru',
  ci95_atas_baru        DECIMAL(6,4) NOT NULL,
  p_binomial_baru       DOUBLE       NOT NULL COMMENT 'Uji binomial eksak dua sisi akurasi baru vs 1/3',
  mcnemar_b             SMALLINT UNSIGNED NOT NULL COMMENT 'Resmi benar, baru salah',
  mcnemar_c             SMALLINT UNSIGNED NOT NULL COMMENT 'Resmi salah, baru benar',
  p_mcnemar             DOUBLE       NOT NULL COMMENT 'McNemar eksak model baru vs model resmi',
  kontrol_n_benih       TINYINT UNSIGNED NOT NULL COMMENT 'Jumlah benih acak lain untuk kontrol keacakan RF',
  kontrol_akurasi_min   DECIMAL(6,4) NULL COMMENT 'Akurasi terendah model resmi dengan benih lain',
  kontrol_akurasi_maks  DECIMAL(6,4) NULL COMMENT 'Akurasi tertinggi model resmi dengan benih lain',
  hiperparameter        VARCHAR(200) NOT NULL COMMENT 'JSON; diambil dari figures/hasil_skenario_X.json',
  id_observasi          TEXT         NOT NULL COMMENT 'JSON daftar observasi_id yang dipakai',
  sha256_tambahan       CHAR(64)     NOT NULL COMMENT 'Sidik data tambahan (untuk audit)',
  versi_sklearn         VARCHAR(20)  NOT NULL,
  PRIMARY KEY (riwayat_id),
  CONSTRAINT ck_rw_skenario CHECK (skenario IN ('A','B')),
  CONSTRAINT ck_rw_akurasi CHECK (akurasi_baru BETWEEN 0 AND 1 AND akurasi_resmi BETWEEN 0 AND 1),
  CONSTRAINT ck_rw_p CHECK (p_binomial_baru BETWEEN 0 AND 1 AND p_mcnemar BETWEEN 0 AND 1)
) ENGINE=InnoDB COMMENT='Riwayat pelatihan ulang dari observasi CRUD. BUKAN hasil artikel.';

-- Cek (manual):
-- SHOW TABLES;                              -- 3 tabel: observasi_baru, observasi_skills, riwayat_pelatihan
-- SELECT COUNT(*) FROM riwayat_pelatihan;   -- 0
