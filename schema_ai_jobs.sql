-- ============================================================
-- Tahap 1 (revisi 2): Skema relasional dataset AI Impact on Jobs 2030
-- Kompatibel: MySQL 5.7 / 8.x dan MariaDB 10.x (Laragon)
-- Perubahan dari revisi 1: ditambah CHECK constraint dan COMMENT
--   (tabel + kolom) sebagai kamus data.
-- Catatan CHECK: ditegakkan di MySQL >= 8.0.16 dan MariaDB >= 10.2.1.
--   Di MySQL 5.7 sintaks diterima tetapi diabaikan (tanpa error).
-- PERINGATAN: menjalankan ulang file ini MENGHAPUS isi tabel.
-- ============================================================

CREATE DATABASE IF NOT EXISTS ai_jobs_hiring_trend
  CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE ai_jobs_hiring_trend;

SET FOREIGN_KEY_CHECKS = 0;
DROP TABLE IF EXISTS employee_skills;
DROP TABLE IF EXISTS employees;
DROP TABLE IF EXISTS skills;
DROP TABLE IF EXISTS hiring_trends;
DROP TABLE IF EXISTS company_sizes;
DROP TABLE IF EXISTS education_levels;
DROP TABLE IF EXISTS countries;
DROP TABLE IF EXISTS industries;
DROP TABLE IF EXISTS job_titles;
SET FOREIGN_KEY_CHECKS = 1;

-- ---------- Tabel lookup ----------
CREATE TABLE job_titles (
  job_title_id   TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key judul pekerjaan',
  job_title_name VARCHAR(50) NOT NULL COMMENT 'Nama judul pekerjaan (kolom Job_Title)',
  PRIMARY KEY (job_title_id),
  UNIQUE KEY uq_job_title_name (job_title_name)
) ENGINE=InnoDB COMMENT='Lookup: judul pekerjaan';

CREATE TABLE industries (
  industry_id   TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key industri',
  industry_name VARCHAR(50) NOT NULL COMMENT 'Nama industri (kolom Industry)',
  PRIMARY KEY (industry_id),
  UNIQUE KEY uq_industry_name (industry_name)
) ENGINE=InnoDB COMMENT='Lookup: industri';

CREATE TABLE countries (
  country_id   TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key negara',
  country_name VARCHAR(50) NOT NULL COMMENT 'Nama negara (kolom Country)',
  PRIMARY KEY (country_id),
  UNIQUE KEY uq_country_name (country_name)
) ENGINE=InnoDB COMMENT='Lookup: negara';

-- level_rank menyimpan urutan alami kategori (dipakai saat encoding di Tahap 3)
CREATE TABLE education_levels (
  education_level_id TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key jenjang pendidikan',
  education_name     VARCHAR(20) NOT NULL COMMENT 'Nama jenjang (kolom Education_Level)',
  level_rank         TINYINT UNSIGNED NOT NULL COMMENT 'Urutan jenjang: 1 terendah',
  PRIMARY KEY (education_level_id),
  UNIQUE KEY uq_education_name (education_name),
  UNIQUE KEY uq_education_rank (level_rank),
  CONSTRAINT ck_edu_rank CHECK (level_rank > 0)
) ENGINE=InnoDB COMMENT='Lookup: jenjang pendidikan, berurutan';

CREATE TABLE company_sizes (
  company_size_id TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key ukuran perusahaan',
  size_name       VARCHAR(20) NOT NULL COMMENT 'Nama ukuran (kolom Company_Size)',
  size_rank       TINYINT UNSIGNED NOT NULL COMMENT 'Urutan ukuran: 1 terkecil',
  PRIMARY KEY (company_size_id),
  UNIQUE KEY uq_size_name (size_name),
  UNIQUE KEY uq_size_rank (size_rank),
  CONSTRAINT ck_size_rank CHECK (size_rank > 0)
) ENGINE=InnoDB COMMENT='Lookup: ukuran perusahaan, berurutan';

CREATE TABLE hiring_trends (
  hiring_trend_id TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key tren perekrutan',
  trend_name      VARCHAR(20) NOT NULL COMMENT 'Kelas target: Declining, Stable, Growing',
  PRIMARY KEY (hiring_trend_id),
  UNIQUE KEY uq_trend_name (trend_name)
) ENGINE=InnoDB COMMENT='Lookup: kelas target Hiring_Trend_2026';

CREATE TABLE skills (
  skill_id   TINYINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'Surrogate key skill',
  skill_name VARCHAR(50) NOT NULL COMMENT 'Nama skill hasil pemecahan kolom Required_Skills',
  PRIMARY KEY (skill_id),
  UNIQUE KEY uq_skill_name (skill_name)
) ENGINE=InnoDB COMMENT='Lookup: daftar skill unik';

-- ---------- Tabel utama ----------
CREATE TABLE employees (
  employee_id             CHAR(10) NOT NULL COMMENT 'ID asli dataset, format AIJ-nnnnnn',
  job_title_id            TINYINT UNSIGNED NOT NULL COMMENT 'FK ke job_titles',
  industry_id             TINYINT UNSIGNED NOT NULL COMMENT 'FK ke industries',
  country_id              TINYINT UNSIGNED NOT NULL COMMENT 'FK ke countries',
  education_level_id      TINYINT UNSIGNED NOT NULL COMMENT 'FK ke education_levels',
  company_size_id         TINYINT UNSIGNED NOT NULL COMMENT 'FK ke company_sizes',
  hiring_trend_id         TINYINT UNSIGNED NOT NULL COMMENT 'FK ke hiring_trends; ini variabel TARGET',
  years_experience        TINYINT UNSIGNED NOT NULL COMMENT 'Lama pengalaman kerja dalam tahun',
  average_salary_usd      INT UNSIGNED NOT NULL COMMENT 'Rata-rata gaji dalam USD',
  work_hours_per_week     TINYINT UNSIGNED NOT NULL COMMENT 'Jam kerja per minggu',
  ai_replacement_risk     DECIMAL(3,2) NOT NULL COMMENT 'Skor risiko digantikan AI, skala 0 sampai 1 (fitur Skenario B)',
  future_demand_score     DECIMAL(3,2) NOT NULL COMMENT 'Skor permintaan masa depan, skala 0 sampai 1 (fitur Skenario B)',
  job_growth_2030         SMALLINT NOT NULL COMMENT 'Proyeksi pertumbuhan pekerjaan 2030, satuan mengikuti dataset (fitur Skenario B)',
  performance_score       DECIMAL(3,2) NOT NULL COMMENT 'Skor kinerja; tidak dipakai di Skenario A dan B',
  job_satisfaction        DECIMAL(3,2) NOT NULL COMMENT 'Skor kepuasan kerja; tidak dipakai di Skenario A dan B',
  remote_work_possibility ENUM('No','Hybrid','Yes') NOT NULL COMMENT 'Kemungkinan kerja remote',
  automation_level        ENUM('Low','Medium','High') NOT NULL COMMENT 'Tingkat otomatisasi',
  ai_tool_usage           ENUM('Low','Moderate','High') NOT NULL COMMENT 'Tingkat penggunaan alat AI',
  upskilling_needed       ENUM('No','Yes') NOT NULL COMMENT 'Perlu peningkatan keterampilan atau tidak',
  PRIMARY KEY (employee_id),
  KEY idx_emp_job_title (job_title_id),
  KEY idx_emp_industry (industry_id),
  KEY idx_emp_country (country_id),
  KEY idx_emp_education (education_level_id),
  KEY idx_emp_company_size (company_size_id),
  KEY idx_emp_hiring_trend (hiring_trend_id),
  CONSTRAINT fk_emp_job_title FOREIGN KEY (job_title_id)
    REFERENCES job_titles (job_title_id) ON UPDATE CASCADE ON DELETE RESTRICT,
  CONSTRAINT fk_emp_industry FOREIGN KEY (industry_id)
    REFERENCES industries (industry_id) ON UPDATE CASCADE ON DELETE RESTRICT,
  CONSTRAINT fk_emp_country FOREIGN KEY (country_id)
    REFERENCES countries (country_id) ON UPDATE CASCADE ON DELETE RESTRICT,
  CONSTRAINT fk_emp_education FOREIGN KEY (education_level_id)
    REFERENCES education_levels (education_level_id) ON UPDATE CASCADE ON DELETE RESTRICT,
  CONSTRAINT fk_emp_company_size FOREIGN KEY (company_size_id)
    REFERENCES company_sizes (company_size_id) ON UPDATE CASCADE ON DELETE RESTRICT,
  CONSTRAINT fk_emp_hiring_trend FOREIGN KEY (hiring_trend_id)
    REFERENCES hiring_trends (hiring_trend_id) ON UPDATE CASCADE ON DELETE RESTRICT,
  -- Batas berikut berdasarkan logika domain dan sengaja lebih longgar dari
  -- rentang data, supaya hanya menangkap salah input dan tidak memaksa data.
  CONSTRAINT ck_emp_years_exp CHECK (years_experience BETWEEN 0 AND 60),
  CONSTRAINT ck_emp_salary CHECK (average_salary_usd > 0),
  CONSTRAINT ck_emp_hours CHECK (work_hours_per_week BETWEEN 1 AND 168),
  CONSTRAINT ck_emp_ai_risk CHECK (ai_replacement_risk BETWEEN 0 AND 1),
  CONSTRAINT ck_emp_demand CHECK (future_demand_score BETWEEN 0 AND 1),
  CONSTRAINT ck_emp_perf CHECK (performance_score BETWEEN 1 AND 5),
  CONSTRAINT ck_emp_satisf CHECK (job_satisfaction BETWEEN 1 AND 5)
) ENGINE=InnoDB COMMENT='Tabel utama: satu baris per record dataset (3.000 baris)';

-- ---------- Tabel penghubung many-to-many ----------
CREATE TABLE employee_skills (
  employee_id CHAR(10) NOT NULL COMMENT 'FK ke employees',
  skill_id    TINYINT UNSIGNED NOT NULL COMMENT 'FK ke skills',
  PRIMARY KEY (employee_id, skill_id),
  KEY idx_es_skill (skill_id),
  CONSTRAINT fk_es_employee FOREIGN KEY (employee_id)
    REFERENCES employees (employee_id) ON UPDATE CASCADE ON DELETE CASCADE,
  CONSTRAINT fk_es_skill FOREIGN KEY (skill_id)
    REFERENCES skills (skill_id) ON UPDATE CASCADE ON DELETE RESTRICT
) ENGINE=InnoDB COMMENT='Penghubung many-to-many employees dan skills';

-- ---------- Nilai awal lookup berurutan ----------
-- Lookup lain diisi dari CSV pada Tahap 2.
INSERT INTO education_levels (education_name, level_rank) VALUES
  ('High School', 1), ('Bachelor', 2), ('Master', 3), ('PhD', 4);
INSERT INTO company_sizes (size_name, size_rank) VALUES
  ('Startup', 1), ('Medium', 2), ('Enterprise', 3);
INSERT INTO hiring_trends (trend_name) VALUES
  ('Declining'), ('Stable'), ('Growing');

-- ---------- Cek setelah dijalankan (jalankan manual) ----------
-- SHOW TABLES;                          -- harus 9 tabel
-- SELECT * FROM education_levels;       -- 4 baris
-- SELECT * FROM company_sizes;          -- 3 baris
-- SELECT * FROM hiring_trends;          -- 3 baris
-- SELECT VERSION();                     -- catat versi untuk bagian Metode artikel
