"""The curve loaders need no data folder: the embedded snapshots equal python/data/*.csv."""
import os

import numpy as np

import curves_load as cl

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def test_embedded_di1_equals_file():
    assert cl.load_di1().equals(cl.load_di1(os.path.join(DATA, "di1_source_snapshot.csv")))


def test_embedded_h15_equals_file():
    assert cl.load_h15().equals(cl.load_h15(os.path.join(DATA, "h15_source_snapshot.csv")))


def test_curve_dates():
    tau, rate = cl.curve_on(cl.load_di1(), "2023-11-07")
    assert len(tau) == 37 and np.all(np.diff(tau) > 0)
    tau, rate = cl.curve_on(cl.load_h15(), "2023-10-11")
    assert len(tau) == 11 and rate[0] == 5.58
