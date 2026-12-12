"""numba's disk cache (cache=True) is safe only for a kernel whose compiled
code comes from its own file.

numba 0.68 keys a cached kernel on its own bytecode and marks it stale only
when the SHA-256 of its own source file changes (numba.core.caching,
_hash_source_file). The jitted functions of other files that it calls, and
the globals of other files that it reads (numba freezes globals at compile
time), are compiled into the kernel but are not in the key. After an edit of
such a file, the kernel keeps running the old code from the cache.

The first test shows this on two small modules. The others fail when a
cache=True kernel of baillarger reaches, through the jitted functions it
calls, a jitted function, an intrinsic or a global of another file; such a
kernel has no cache (@njit, not @njit(cache=True)).
"""

import ast
import dis
import importlib
import importlib.util
import os
import pkgutil
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from numba.core.caching import NullCache
from numba.core.extending import _Intrinsic
from numba.core.registry import CPUDispatcher

import baillarger
import baillarger.mesh_checks as MC
import baillarger.surface_remesh as SR
from baillarger._jit import njit
from baillarger.topology import CONN_26_6

PKG = Path(baillarger.__file__).resolve().parent

CALLEE = "from numba import njit\n\n@njit\ndef f():\n    return {}\n"
CALLER = (
    "from numba import njit\nfrom callee import f\n\n"
    "@njit(cache=True)\ndef g():\n    return f()\n\n"
    "print(g(), len(g.stats.cache_hits))\n"
)


def test_the_cache_misses_a_change_in_another_file(tmp_path: Path) -> None:
    """g (cache=True, caller.py) calls f (callee.py). After an edit of f, a
    new process loads g from the cache, and g returns f's old value."""
    (tmp_path / "caller.py").write_text(CALLER)
    env = os.environ | {
        "PYTHONPATH": str(tmp_path),
        "NUMBA_CACHE_DIR": str(tmp_path / "cache"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    def run(value: int) -> str:
        (tmp_path / "callee.py").write_text(CALLEE.format(value))
        p = subprocess.run(
            [sys.executable, str(tmp_path / "caller.py")],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return p.stdout.strip()

    assert run(1) == "1 0"  # compiled, cache written
    assert run(22) == "1 1"  # f returns 22 now; g, from the cache, 1


# ------------------------------------------------------------ the walk


def modules() -> Iterator[types.ModuleType]:
    """Every module of baillarger (not the __main__ of a package)."""
    yield baillarger
    for m in pkgutil.walk_packages(baillarger.__path__, "baillarger."):
        if not m.name.endswith(".__main__"):
            yield importlib.import_module(m.name)


def imported_from(module: types.ModuleType) -> dict[str, Path]:
    """The names that `from X import name` binds in module: the file of X."""
    out: dict[str, Path] = {}
    for node in ast.walk(ast.parse(Path(str(module.__file__)).read_text())):
        if not isinstance(node, ast.ImportFrom):
            continue
        name = importlib.util.resolve_name(
            "." * node.level + (node.module or ""), module.__package__
        )
        src = importlib.import_module(name).__file__
        for a in node.names:
            if src is not None:
                out[a.asname or a.name] = Path(src).resolve()
    return out


def global_reads(code: types.CodeType) -> Iterator[list[str]]:
    """Each global that code (and the functions inside it) reads, with the
    attributes read off it: [name, attribute, ...]."""
    ins = list(dis.get_instructions(code))
    for i, x in enumerate(ins):
        if x.opname == "LOAD_GLOBAL":
            chain = [str(x.argval)]
            for y in ins[i + 1 :]:
                if y.opname != "LOAD_ATTR":
                    break
                chain.append(str(y.argval))
            yield chain
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from global_reads(c)


def compiled_code(obj: object) -> types.FunctionType | None:
    """The Python function that numba compiles for obj: a jitted function's
    own, an intrinsic's definition; None for anything else."""
    if isinstance(obj, CPUDispatcher):
        return cast(types.FunctionType, obj.py_func)
    if isinstance(obj, _Intrinsic):
        return cast(types.FunctionType, obj._defn)
    return None


def compiled_in(kernel: Any) -> list[str]:
    """What numba compiles into kernel from files of baillarger other than
    the kernel's own: the jitted functions and intrinsics that it reaches
    through its calls, and the globals that any of them reads."""
    home = Path(kernel.py_func.__code__.co_filename).resolve()
    out: set[str] = set()
    todo: list[object] = [kernel]
    seen: set[types.FunctionType] = set()
    while todo:
        fn = compiled_code(todo.pop())
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        module = sys.modules[fn.__module__]
        bound = imported_from(module)
        for chain in global_reads(fn.__code__):
            if chain[0] not in fn.__globals__:
                continue  # a builtin
            val = fn.__globals__[chain[0]]
            src = bound.get(chain[0], Path(str(module.__file__)).resolve())
            for attr in chain[1:]:
                if not isinstance(val, types.ModuleType):
                    break
                src, val = Path(str(val.__file__)).resolve(), getattr(val, attr)
            code = compiled_code(val)
            if code is not None:
                src = Path(code.__code__.co_filename).resolve()
                todo.append(val)
            elif isinstance(val, types.ModuleType):
                continue
            elif callable(val):  # a library's class or function (numba.prange)
                lib = getattr(sys.modules.get(val.__module__), "__file__", None)
                src = Path(str(lib)).resolve()
            if src.is_relative_to(PKG) and src != home:
                out.add(f"{'.'.join(chain)} ({src.relative_to(PKG)})")
    return sorted(out)


def cached_kernels() -> dict[str, Any]:
    """Every cache=True kernel of baillarger, by its qualified name."""
    out = {}
    for m in modules():
        for name, obj in vars(m).items():
            if (
                isinstance(obj, CPUDispatcher)
                and obj.py_func.__module__ == m.__name__
                and not isinstance(obj._cache, NullCache)  # type: ignore[attr-defined]
            ):
                out[f"{m.__name__}.{name}"] = obj
    return out


def test_the_walk_finds_what_the_uncached_kernels_compile_in() -> None:
    """The two kernels of baillarger that have no cache for this reason."""
    assert isinstance(MC._check_kernel._cache, NullCache)  # type: ignore[attr-defined]
    assert isinstance(SR._flip_next._cache, NullCache)  # type: ignore[attr-defined]
    assert "MI._tt (mesh_intersect.py)" in compiled_in(MC._check_kernel)
    assert "_fma (mesh_intersect.py)" in compiled_in(MC._check_kernel)
    assert compiled_in(SR._flip_next) == [
        "live_edge_faces (mesh_checks.py)",
        "live_faces_round (mesh_checks.py)",
        "live_neighbours (mesh_checks.py)",
    ]


@njit
def _reads_globals() -> float:
    return MC.SEG_TOL + CONN_26_6


def test_the_walk_finds_the_globals_of_another_file() -> None:
    """numba freezes them into the compiled code."""
    assert compiled_in(_reads_globals) == [
        "CONN_26_6 (topology.py)",
        "MC.SEG_TOL (mesh_checks.py)",
    ]


def test_no_cached_kernel_compiles_in_code_of_another_file() -> None:
    kernels = cached_kernels()
    assert len(kernels) > 50  # the walk sees the package
    bad = {name: c for name, k in kernels.items() if (c := compiled_in(k))}
    assert not bad, (
        "cache=True kernels that compile in code or globals of another file; "
        f"numba's cache does not see edits there, so they need @njit: {bad}"
    )
