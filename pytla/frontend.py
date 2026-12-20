"""Importing a Python file and finding its @tla functions."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import sys
import textwrap
import uuid
from dataclasses import dataclass
from types import ModuleType
from typing import Callable

from .decorator import TlaSpec, clear_registry, registered_functions
from .errors import PytlaError, SourceInfo, TranslationError
from .statements import NONLOCAL_ERROR


@dataclass
class TaggedFunction:
    name: str
    func: Callable
    node: ast.FunctionDef
    spec: TlaSpec
    source: SourceInfo
    parent: str | None = None      # enclosing function, for nested definitions


def parse_function(func: Callable) -> tuple[ast.FunctionDef, SourceInfo]:
    lines, first = inspect.getsourcelines(func)
    raw = "".join(lines)
    indent = len(lines[0]) - len(lines[0].lstrip())
    tree = ast.parse(textwrap.dedent(raw))
    ast.increment_lineno(tree, first - 1)
    node = tree.body[0]
    if not isinstance(node, ast.FunctionDef):
        raise PytlaError(f"SyntaxError: only plain 'def' functions can be translated by pytla "
                         f"({func.__name__}).")
    path = inspect.getsourcefile(func) or "<unknown>"
    return node, SourceInfo(path, first, lines, indent)


def load_module(path: str) -> ModuleType:
    """Import a Python file under a private module name."""
    path = os.path.abspath(path)
    name = f"_pytla_target_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PytlaError(f"ImportError: cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(module)
    except PytlaError:
        raise
    except Exception as e:
        raise PytlaError(f"{type(e).__name__} while importing {path}: {e}") from e
    finally:
        sys.path.pop(0)
    return module


def discover(path: str) -> tuple[ModuleType, list[TaggedFunction]]:
    """Import `path`; return the module and its top-level @tla functions in file order."""
    path = os.path.abspath(path)
    clear_registry()
    module = load_module(path)
    found = []
    for func in registered_functions():
        src = inspect.getsourcefile(func)
        if src and os.path.abspath(src) == path and "<locals>" not in func.__qualname__:
            node, source = parse_function(func)
            found.append(TaggedFunction(func.__name__, func, node, func.__tla__, source))
    found.sort(key=lambda t: t.node.lineno)
    clear_registry()
    return module, found


def nested_tagged(parent: TaggedFunction, module: ModuleType) -> list[TaggedFunction]:
    """Nested functions of `parent` that carry a @tla decorator, made callable."""
    out = []
    for node in ast.walk(parent.node):
        if node is parent.node or not isinstance(node, ast.FunctionDef):
            continue
        if not node.decorator_list:
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Nonlocal):
                raise TranslationError(NONLOCAL_ERROR, sub, parent.source)
        ns = dict(vars(module))
        bare = ast.FunctionDef(name=node.name, args=node.args, body=node.body,
                               decorator_list=[], returns=None, type_comment=None,
                               type_params=[]) if sys.version_info >= (3, 12) else \
            ast.FunctionDef(name=node.name, args=node.args, body=node.body,
                            decorator_list=[], returns=None, type_comment=None)
        ast.copy_location(bare, node)
        tree = ast.fix_missing_locations(ast.Module(body=[bare], type_ignores=[]))
        exec(compile(tree, parent.source.path, "exec"), ns)
        func = ns[node.name]
        for dec in reversed(node.decorator_list):
            decorator = eval(compile(ast.Expression(dec), parent.source.path, "eval"), ns)
            func = decorator(func)
        spec = getattr(func, "__tla__", None)
        if spec is None:
            continue
        out.append(TaggedFunction(node.name, func, node, spec, parent.source, parent.name))
    clear_registry()
    return out
