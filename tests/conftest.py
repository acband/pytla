import os
import shutil
import textwrap

import pytest

from pytla.tlc import find_jar


def _tlc_available() -> bool:
    if shutil.which("java") is None:
        return False
    try:
        find_jar()
    except Exception:
        return False
    return True


needs_tlc = pytest.mark.skipif(not _tlc_available(), reason="Java or tla2tools.jar not found")


@pytest.fixture
def program(tmp_path):
    """Write Python source to a file and return its path."""
    counter = [0]

    def write(source: str) -> str:
        counter[0] += 1
        path = tmp_path / f"prog{counter[0]}.py"
        path.write_text("from pytla import tla, Int, Bool, Str, List, Tuple, Set, Dict\n\n"
                        + textwrap.dedent(source))
        return str(path)
    return write


@pytest.fixture
def results_by_name():
    def index(results):
        return {r.spec.name: r for r in results}
    return index


def pytest_configure(config):
    config.addinivalue_line("markers", "tlc: needs Java and tla2tools.jar")
    os.environ.setdefault("PYTLA_TLC_JAR", os.environ.get("PYTLA_TLC_JAR", ""))
