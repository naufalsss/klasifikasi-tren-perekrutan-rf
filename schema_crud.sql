-- ============================================================
-- Proyek 2, P2b: skema CRUD observasi baru
-- Database TERPISAH dari data penelitian (ai_jobs_hiring_trend).
-- Kompatibel: MySQL 8.0.16+ (CHECK ditegakkan) / MySQL 8.4.
-- Aman dijalankan ulang: memakai CREATE ... IF NOT EXISTS dan TIDAK
-- menghapus apa pun. Tidak menyentuh ai_jobs_hiring_trend.
-- ============================================================

CREATE DATABASE IF NOT EXISTS ai_jobs_crud
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE ai_jobs_crud;

-- ===== TABEL (bagian ini yang dipakai ulang untuk database uji) =====

CREATE TABLE IF NOT EXISTS observasi_baru (
  observasi_id            INT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Kunci utama observasi',
  sumber                  VARCHAR(20)  NOT NULL COMMENT 'Asal baris: uji_manual, simulasi, data_nyata',
  job_title               VARCHAR(50)  NOT NULL COMMENT 'Teks; nilai sah dicek terhadap job_titles di DB penelitian',
  industry                VARCHAR(50)  NOT NULL COMMENT 'Teks; dicek terhadap industries',
  country                 VARCHAR(50)  NOT NULL COMMENT 'Teks; dicek terhadap countries',
  education_level         VARCHAR(20)  NOT NULL COMMENT 'Teks; dicek terhadap education_levels',
  company_size            VARCHAR(20)  NOT NULL COMMENT 'Teks; dicek terhadap company_sizes',
  years_experience        TINYINT UNSIGNED NOT NULL,
  average_salary_usd      INT UNSIGNED NOT NULL,
  work_hours_per_week     TINYINT UNSIGNED NOT NULL,
  ai_replacement_risk     DECIMAL(3,2) NOT NULL,
  future_demand_score     DECIMAL(3,2) NOT NULL,
  job_growth_2030         SMALLINT NOT NULL,
  performance_score       DECIMAL(3,2) NOT NULL,
  job_satisfaction        DECIMAL(3,2) NOT NULL,
  remote_work_possibility VARCHAR(10)  NOT NULL,
  automation_level        VARCHAR(10)  NOT NULL,
  ai_tool_usage           VARCHAR(10)  NOT NULL,
  upskilling_needed       VARCHAR(5)   NOT NULL,
  hiring_trend_2026       VARCHAR(20)  NOT NULL COMMENT 'Label target yang diisi pengguna; BUKAN hasil model',
  catatan                 TEXT NULL COMMENT 'Catatan bebas, maksimal 1000 karakter (dijaga validasi)',
  dibuat_pada             DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  diubah_pada             DATETIME NULL,
  PRIMARY KEY (observasi_id),
  KEY idx_obs_sumber (sumber),
  KEY idx_obs_tren (hiring_trend_2026),
  CONSTRAINT ck_obs_sumber CHECK (sumber IN ('uji_manual','simulasi','data_nyata')),
  CONSTRAINT ck_obs_tren CHECK (hiring_trend_2026 IN ('Growing','Stable','Declining')),
  CONSTRAINT ck_obs_remote CHECK (remote_work_possibility IN ('No','Hybrid','Yes')),
  CONSTRAINT ck_obs_auto CHECK (automation_level IN ('Low','Medium','High')),
  CONSTRAINT ck_obs_aitool CHECK (ai_tool_usage IN ('Low','Moderate','High')),
  CONSTRAINT ck_obs_upskill CHECK (upskilling_needed IN ('No','Yes')),
  CONSTRAINT ck_obs_years CHECK (years_experience BETWEEN 0 AND 60),
  CONSTRAINT ck_obs_salary CHECK (average_salary_usd > 0),
  CONSTRAINT ck_obs_hours CHECK (work_hours_per_week BETWEEN 1 AND 168),
  CONSTRAINT ck_obs_risk CHECK (ai_replacement_risk BETWEEN 0 AND 1),
  CONSTRAINT ck_obs_demand CHECK (future_demand_score BETWEEN 0 AND 1),
  CONSTRAINT ck_obs_perf CHECK (performance_score BETWEEN 1 AND 5),
  CONSTRAINT ck_obs_satisf CHECK (job_satisfaction BETWEEN 1 AND 5)
) ENGINE=InnoDB COMMENT='Observasi baru hasil input CRUD. BUKAN data penelitian.';

CREATE TABLE IF NOT EXISTS observasi_skills (
  observasi_id INT UNSIGNED NOT NULL,
  skill_name   VARCHAR(50)  NOT NULL COMMENT 'Teks; dicek terhadap skills di DB penelitian',
  PRIMARY KEY (observasi_id, skill_name),
  CONSTRAINT fk_obsskill_obs FOREIGN KEY (observasi_id)
    REFERENCES observasi_baru (observasi_id) ON UPDATE CASCADE ON DELETE CASCADE
) ENGINE=InnoDB COMMENT='Penghubung many-to-many observasi dan skill (nama skill sebagai teks)';

-- ===== AKHIR TABEL =====

-- ------------------------------------------------------------
-- OPSIONAL (belum diuji): user khusus aplikasi CRUD. Hanya bisa BACA
-- data penelitian dan bebas menulis hanya di ai_jobs_crud.
-- Ketik kata sandi langsung di klien MySQL; jangan disimpan di berkas.
--
-- CREATE USER IF NOT EXISTS 'crud_app'@'localhost' IDENTIFIED BY '<isi-di-klien-mysql>';
-- GRANT SELECT ON ai_jobs_hiring_trend.* TO 'crud_app'@'localhost';
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ai_jobs_crud.* TO 'crud_app'@'localhost';
-- ------------------------------------------------------------

-- Cek setelah dijalankan (manual):
-- SHOW TABLES;                          -- 2 tabel: observasi_baru, observasi_skills
-- SELECT COUNT(*) FROM observasi_baru;  -- 0
