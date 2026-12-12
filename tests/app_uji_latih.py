# -*- coding: utf-8 -*-
"""Skrip mini yang dijalankan AppTest: hanya memasang tab 7 (pelatihan ulang) pada database UJI.

Database penelitian diwakili objek kosong karena fungsi `jalankan` diganti oleh test
(pelatihan sungguhan sudah diuji di test_latih_ulang.py)."""
from observasi.ui_latih import tab_latih_ulang
from tests import ui_harness

PENELITIAN = object()


def _engine_penelitian():
    return PENELITIAN


def _engine_crud():
    return ui_harness.ENGINE


tab_latih_ulang(_engine_penelitian, _engine_crud, "figures")
