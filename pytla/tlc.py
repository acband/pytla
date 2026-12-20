"""Finding, installing and running TLC.

The TLA+ tools jar is looked up, in order: an explicit path, $PYTLA_TLC_JAR,
~/.pytla/tla2tools.jar (where ``pytla install-tlc`` puts it), ./tla2tools.jar.
TLC needs Java 11 or newer.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass, field

from .errors import PytlaError

DEFAULT_VERSION = "v1.8.0"
DOWNLOAD_URL = "https://github.com/tlaplus/tlaplus/releases/download/{version}/tla2tools.jar"
USER_JAR = os.path.join(os.path.expanduser("~"), ".pytla", "tla2tools.jar")

_INITIAL = re.compile(r"Finished computing initial states: ([\d,]+) distinct states? generated")
_DISTINCT = re.compile(r"([\d,]+) states generated, ([\d,]+) distinct states found")


@dataclass
class TlcResult:
    ok: bool
    returncode: int
    initial_states: int | None
    distinct_states: int | None
    errors: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    output: str = ""

    @property
    def summary(self) -> str:
        return self.errors[0] if self.errors else ("no error" if self.ok else "failed")


def find_jar(explicit: str | None = None) -> str:
    for candidate in (explicit, os.environ.get("PYTLA_TLC_JAR"), USER_JAR, "tla2tools.jar"):
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise PytlaError("FileNotFoundError: TLC (tla2tools.jar) not found; run 'pytla install-tlc', "
                     "set $PYTLA_TLC_JAR, or pass --tlc-jar.")


def install_tlc(dest: str = USER_JAR, version: str = DEFAULT_VERSION) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    url = DOWNLOAD_URL.format(version=version)
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    os.replace(tmp, dest)
    return dest


def _clean(output: str) -> list[str]:
    return [line for line in output.splitlines()
            if not line.startswith(("Picked up JAVA_TOOL_OPTIONS", "Picked up _JAVA_OPTIONS"))]


def _error_block(lines: list[str]) -> tuple[list[str], list[str]]:
    """The first TLC error message and the counterexample trace after it."""
    for i, line in enumerate(lines):
        if line.startswith("Error:"):
            errors, j = [], i
            while j < len(lines) and lines[j].strip() and not lines[j].startswith("State 1:"):
                errors.append(lines[j])
                j += 1
            trace = []
            for follow in lines[j:]:
                if re.match(r"^\d+ states generated", follow) or follow.startswith("Finished in"):
                    break
                trace.append(follow)
            while trace and not trace[-1].strip():
                trace.pop()
            return errors[:20], trace
    return [], []


def run_tlc(tla_path: str, jar: str | None = None, *, workers: int = 1, timeout: float = 600,
            java: str = "java") -> TlcResult:
    """Model-check `tla_path` with the .cfg of the same name next to it."""
    tla_path = os.path.abspath(tla_path)
    folder, filename = os.path.split(tla_path)
    module = os.path.splitext(filename)[0]
    if shutil.which(java) is None and not os.path.isfile(java):
        raise PytlaError(f"FileNotFoundError: Java executable {java!r} not found (TLC needs Java 11+).")
    jar = find_jar(jar)
    with tempfile.TemporaryDirectory(prefix="pytla-tlc-") as meta:
        cmd = [java, "-XX:+UseParallelGC", "-cp", jar, "tlc2.TLC", "-workers", str(workers),
               "-metadir", meta, "-config", f"{module}.cfg", filename]
        try:
            proc = subprocess.run(cmd, cwd=folder, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            out = e.stdout if isinstance(e.stdout, str) else ""
            return TlcResult(False, -1, None, None, [f"TLC timed out after {timeout}s"], [], out or "")
    lines = _clean(proc.stdout + proc.stderr)
    out = "\n".join(lines)
    initial = _INITIAL.search(out)
    distinct = _DISTINCT.findall(out)
    errors, trace = _error_block(lines)
    ok = "No error has been found" in out and not errors
    if not ok and not errors:
        errors = [ln for ln in lines if ln.strip()][-5:]
    return TlcResult(ok, proc.returncode,
                     int(initial.group(1).replace(",", "")) if initial else None,
                     int(distinct[-1][1].replace(",", "")) if distinct else None,
                     errors, trace, out)
