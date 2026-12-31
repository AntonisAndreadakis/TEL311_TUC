"""Start every exercise script the way a user does: as its own process, from
a folder outside the repository.

The other tests load the scripts from inside pytest, where the repository root
is already importable, so they cannot notice a script that fails to find
``tel311_paths`` on its own.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import REPO

# These have no command line and start their full work immediately.
NO_COMMAND_LINE = {"fashion.py", "fashion_cnn.py", "plots.py",
                   "make_report.py", "svm_dual.py"}

SCRIPTS = sorted(p for p in REPO.glob("*Project/exercise*/**/*.py")
                 if p.name not in NO_COMMAND_LINE)
RUNS = {p.name: (p, ["--help"]) for p in SCRIPTS}
# This one has no options: it runs, and asks one question (answered below).
RUNS["logisticRegression.py"] = (RUNS["logisticRegression.py"][0], [])
# This one imports tel311_paths only after it has read its arguments.
RUNS["test_gmms.py (real run)"] = (
    next(p for p in SCRIPTS if p.name == "test_gmms.py"),
    ["--replicates", "1", "--max-iters", "1", "--seed", "0"])


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    cwd = tmp_path_factory.mktemp("elsewhere")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")

    def run(item):
        path, args = item
        return subprocess.run([sys.executable, str(path), *args], cwd=cwd,
                              env=env, input="0\n", capture_output=True, text=True,
                              encoding="utf-8", timeout=120)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(RUNS, pool.map(run, RUNS.values())))


@pytest.mark.parametrize("name", RUNS)
def test_script_starts_on_its_own(results, name):
    result = results[name]
    assert result.returncode == 0, result.stderr
