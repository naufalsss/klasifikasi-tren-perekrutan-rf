# -*- coding: utf-8 -*-
"""
ui_harness.py - penghubung antara pytest dan skrip Streamlit uji (Proyek 2, P2e).

AppTest menjalankan skrip dalam proses yang sama, jadi modul ini dipakai bersama:
test mengisi ENGINE dan AMBIL_REF, skrip app_uji_ui.py membacanya.
"""
from tests.helpers import REF

ENGINE = None


def _acuan_normal():
    return REF


AMBIL_REF = _acuan_normal


def reset():
    global ENGINE, AMBIL_REF
    ENGINE = None
    AMBIL_REF = _acuan_normal
