# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20_sampling-strategies"))


def _expected():
    return (HERE / "expected_output.txt").read_text().strip()


def test_reference_matches_expected_file():
    out = subprocess.run([sys.executable, str(HERE / "languages/python/sample.py")],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == _expected()


def test_expected_matches_numpy_sampling_module():
    from sampling import softmax, top_k_filter, top_p_filter
    p = top_p_filter(top_k_filter(softmax([2.0, 1.0, 0.1, -1.0, 0.5, 3.0], 1.0), 4), 0.9)
    assert " ".join(f"{x:.6f}" for x in p) == _expected()


def test_installed_languages_agree():
    r = subprocess.run([sys.executable, str(HERE / "run_all.py"), "--require", "python"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
