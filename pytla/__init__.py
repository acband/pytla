"""pytla: translate tagged Python functions into TLA+ specifications and check them with TLC.

    from pytla import tla, Int

    @tla(a=Int(0, 12), b=Int(0, 12), standard_checks=["termination"])
    def gcd(a, b):
        while b != 0:
            a, b = b, a % b
        return a

``pytla translate file.py`` writes gcd.tla and gcd.cfg; ``pytla check file.py`` also runs TLC.
"""
from .checker import CheckResult, check_file
from .decorator import tla
from .domains import Bool, Dict, Domain, Int, List, Set, Str, Tuple
from .errors import PytlaError, TagError, TranslationError
from .transpiler import SpecResult, line_listing, translate_file

__version__ = "1.0.0"

__all__ = [
    "tla", "Int", "Bool", "Str", "List", "Tuple", "Set", "Dict", "Domain",
    "translate_file", "check_file", "line_listing", "SpecResult", "CheckResult",
    "PytlaError", "TagError", "TranslationError",
]
