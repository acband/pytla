"""Translating and model checking in one call."""
from __future__ import annotations

from dataclasses import dataclass

from .tlc import TlcResult, run_tlc
from .transpiler import SpecResult, translate_file


@dataclass
class CheckResult:
    spec: SpecResult
    tlc: TlcResult | None = None
    skipped: str | None = None

    @property
    def ok(self) -> bool:
        return self.spec.ok and self.tlc is not None and self.tlc.ok

    @property
    def violated(self) -> str | None:
        """Name of the violated invariant or property, 'deadlock', or None."""
        if self.tlc is None:
            return None
        for line in self.tlc.errors:
            if line.startswith("Error: Invariant ") and " is violated" in line:
                return line[len("Error: Invariant "):line.index(" is violated")]
            if line.startswith("Error: Temporal propert"):
                for prop in self.spec.properties:
                    if prop in line:
                        return prop
                return "Termination" if "Termination" in self.spec.properties else "property"
            if "first argument of Assert evaluated to FALSE" in line:
                return "assert"
            if line.startswith("Error: Deadlock reached"):
                return "deadlock"
        return None


def check_file(path: str, out_dir: str | None = None, only: list[str] | None = None, *,
               jar: str | None = None, workers: int = 1, timeout: float = 600) -> list[CheckResult]:
    """Translate `path`, then run TLC on each spec.

    Specs are checked callees first; a spec whose called functions failed is skipped.
    """
    results = []
    failed: set[str] = set()
    for spec in translate_file(path, out_dir, only):
        if not spec.ok:
            results.append(CheckResult(spec))
            failed.add(spec.name)
            continue
        bad = [d for d in spec.depends if d in failed]
        if bad:
            results.append(CheckResult(spec, skipped=f"called function {bad[0]} failed its check"))
            failed.add(spec.name)
            continue
        tlc = run_tlc(spec.tla_path, jar, workers=workers, timeout=timeout)
        r = CheckResult(spec, tlc)
        if not r.ok:
            failed.add(spec.name)
        results.append(r)
    return results
