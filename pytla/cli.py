"""Command line:

    pytla translate FILE.py [-o DIR] [--only NAME ...]
    pytla check     FILE.py [-o DIR] [--only NAME ...] [--tlc-jar JAR] [--workers N] [--timeout S] [-v]
    pytla lines     FILE.py [--only NAME ...]
    pytla install-tlc [--dest PATH] [--version vX.Y.Z]
"""
from __future__ import annotations

import argparse
import os
import sys

from .checker import check_file
from .errors import PytlaError
from .tlc import DEFAULT_VERSION, USER_JAR, install_tlc
from .transpiler import line_listing, translate_file


def _indent(text: str, n: int = 4) -> str:
    return "\n".join(" " * n + line for line in str(text).splitlines())


def _print_spec(spec) -> None:
    if spec.ok:
        print(f"  ok      {spec.name:28} -> {os.path.relpath(spec.tla_path)}")
    else:
        print(f"  FAILED  {spec.name}")
        print(_indent(spec.error, 10))
    for w in spec.warnings:
        print(f"          warning: {w}")


def cmd_translate(args) -> int:
    specs = translate_file(args.file, args.out, args.only)
    for spec in specs:
        _print_spec(spec)
    if not specs:
        print(f"no @tla functions found in {args.file}")
    return 0 if specs and all(s.ok for s in specs) else 1


def cmd_check(args) -> int:
    results = check_file(args.file, args.out, args.only, jar=args.tlc_jar,
                         workers=args.workers, timeout=args.timeout)
    if not results:
        print(f"no @tla functions found in {args.file}")
        return 1
    for r in results:
        spec = r.spec
        if not spec.ok:
            _print_spec(spec)
            continue
        if r.skipped:
            print(f"  SKIP    {spec.name:28} ({r.skipped})")
            continue
        tlc = r.tlc
        states = f"{tlc.distinct_states} states" if tlc.distinct_states is not None else "? states"
        init = f"{tlc.initial_states} initial" if tlc.initial_states is not None else "? initial"
        print(f"  {'PASS' if r.ok else 'FAIL':4}    {spec.name:28} {init:>14}, {states}")
        for w in spec.warnings:
            print(f"          warning: {w}")
        if not r.ok:
            print(_indent("\n".join(tlc.errors or [tlc.summary]), 10))
            trace = tlc.trace if args.verbose else tlc.trace[:60]
            if trace:
                print(_indent("\n".join(trace), 10))
                if len(tlc.trace) > len(trace):
                    print(f"          ... ({len(tlc.trace) - len(trace)} more lines; use -v)")
    return 0 if all(r.ok for r in results) else 1


def cmd_lines(args) -> int:
    for name, listing in line_listing(args.file):
        if args.only and name not in args.only:
            continue
        print(f"{name}:")
        for n, text in listing:
            print(f"  {n:>4}  {text}")
        print()
    return 0


def cmd_install_tlc(args) -> int:
    path = install_tlc(args.dest, args.version)
    print(f"installed TLA+ tools {args.version} at {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pytla", description="Translate @tla-tagged Python "
                                "functions into TLA+ specifications and check them with TLC.")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, out=True):
        sp.add_argument("file", help="Python file containing @tla functions")
        sp.add_argument("--only", action="append", metavar="NAME",
                        help="only this function (repeatable)")
        if out:
            sp.add_argument("-o", "--out", metavar="DIR",
                            help="output folder (default: tla/ next to FILE)")

    t = sub.add_parser("translate", help="write a .tla and .cfg file per tagged function")
    common(t)
    t.set_defaults(func=cmd_translate)

    c = sub.add_parser("check", help="translate, then run TLC on every spec")
    common(c)
    c.add_argument("--tlc-jar", metavar="JAR", help="path to tla2tools.jar")
    c.add_argument("--workers", type=int, default=1, help="TLC worker threads")
    c.add_argument("--timeout", type=float, default=600, help="seconds per TLC run")
    c.add_argument("-v", "--verbose", action="store_true", help="print the full counterexample")
    c.set_defaults(func=cmd_check)

    n = sub.add_parser("lines", help="show the line numbers used in checks and traces")
    common(n, out=False)
    n.set_defaults(func=cmd_lines)

    i = sub.add_parser("install-tlc", help="download tla2tools.jar")
    i.add_argument("--dest", default=USER_JAR)
    i.add_argument("--version", default=DEFAULT_VERSION)
    i.set_defaults(func=cmd_install_tlc)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except PytlaError as e:
        print(f"pytla: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
