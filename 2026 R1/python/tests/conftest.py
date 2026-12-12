"""Puts python/ on the import path, so the tests import coresig and shuffle as the scripts do."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
