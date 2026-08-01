"""Shared pytest setup.

Every test resolves ``knowledge/taxa.json``, ``data/classes.json``, and
``configs/default.yaml`` by relative path, exactly as the scripts and the
server do. Anchoring the working directory here lets pytest be run from
anywhere without each test having to know where it lives.

Fixtures are deliberately not defined here -- each test module declares its own,
so there is one obvious place to look when a fixture changes meaning.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, ROOT)
os.chdir(ROOT)
