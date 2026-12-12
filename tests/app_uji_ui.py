# -*- coding: utf-8 -*-
"""Skrip mini yang dijalankan AppTest: hanya memasang tab 6 pada database UJI."""
from observasi.ui import tab_kelola_observasi
from tests import ui_harness


def _engine():
    return ui_harness.ENGINE


def _acuan():
    return ui_harness.AMBIL_REF()


tab_kelola_observasi(_engine, _acuan)
