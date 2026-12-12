"""Restricted AST + separate process, read-only SQLite, timeout and no network/files.

This is defense in depth for generated analytical programs, not a general-purpose
hostile-code isolation boundary. The Kaggle credential is never sent to workers.
"""
from __future__ import annotations

import ast
import builtins
import datetime
import json
import math
import multiprocessing as mp
import re
import sqlite3
import traceback
import os
import sys
import importlib

from .answers import format_sql, validate_answer
from .context import connect_business
from .parsers import parse_vnd, parse_vn_date, round_half_up, vn_norm

ALLOWED_IMPORTS = {"math", "re", "json", "datetime", "decimal", "collections", "statistics", "itertools", "functools", "pandas", "numpy"}
MODULE_MEMBERS = {
    "pandas": {"DataFrame", "Series", "Timestamp", "Timedelta", "DateOffset", "NA", "NaT", "read_sql_query", "to_datetime", "to_numeric", "isna", "notna", "concat", "merge", "crosstab", "date_range", "pivot_table", "cut", "qcut"},
    "numpy": {"array", "asarray", "nan", "inf", "isnan", "isfinite", "isinf", "sum", "mean", "median", "where", "select", "round", "floor", "ceil", "abs", "maximum", "minimum", "unique", "sort", "argsort", "arange", "zeros", "ones", "clip", "int64", "float64", "bool_", "number", "ndarray"},
}
FORBIDDEN_ATTRIBUTES = {
    "system", "popen", "spawn", "fork", "exec", "eval", "compile", "open", "read", "write",
    "read_csv", "read_excel", "read_json", "read_pickle", "read_parquet", "read_html", "read_xml", "read_fwf",
    "read_feather", "read_hdf", "read_orc", "load", "loads", "loadtxt", "genfromtxt", "fromfile", "memmap",
    "to_csv", "to_excel", "to_json", "to_pickle", "to_sql", "to_parquet", "to_hdf", "to_feather",
    "save", "savez", "savetxt", "dump", "dumps", "connect", "create_function", "set_authorizer", "set_progress_handler",
    "load_extension", "enable_load_extension", "backup", "deserialize", "serialize", "cursor",
    "getenv", "environ", "getattr", "setattr", "delattr", "vars", "globals", "locals", "breakpoint", "input", "help",
}
# json.loads/dumps and Decimal helpers do not access the filesystem.
FORBIDDEN_ATTRIBUTES -= {"loads", "dumps"}


def check_code(code):
    if len(code) > 100000:
        raise ValueError("Program exceeds 100 KB")
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [x.name for x in node.names]
            if any(module not in ALLOWED_IMPORTS for module in modules):
                raise ValueError("Import outside the analytical library allowlist")
            if isinstance(node, ast.ImportFrom) and any(alias.name.startswith("_") or alias.name == "*" for alias in node.names):
                raise ValueError("Private or wildcard imports are forbidden")
        if isinstance(node, ast.alias) and node.asname and node.asname.startswith("_"):
            raise ValueError("Private import aliases are forbidden")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in {"eval", "exec", "compile", "open", "getattr", "globals", "locals", "vars", "input"}):
            raise ValueError(f"Forbidden name {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES):
            raise ValueError(f"Forbidden attribute {node.attr}")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            raise ValueError("Mutating library objects is forbidden")
    return tree


def _sql_guard(code, a, b, db, trigger):
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    if code == sqlite3.SQLITE_FUNCTION and str(b).lower() in {"load_extension", "readfile", "writefile"}:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if code in allowed else sqlite3.SQLITE_DENY


class SafeModule:
    def __init__(self, name):
        self._module = importlib.import_module(name)
        self._name = name

    def __getattr__(self, member):
        if member.startswith("_") or member in FORBIDDEN_ATTRIBUTES:
            raise AttributeError("Library member is restricted")
        if self._name in MODULE_MEMBERS and member not in MODULE_MEMBERS[self._name]:
            raise AttributeError("Library member outside allowlist: " + member)
        return getattr(self._module, member)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in ALLOWED_IMPORTS:
        raise ImportError("Import rejected: " + name)
    return SafeModule(name)


def _deny_io(event, args):
    if event == "open" or event.startswith(("socket.", "subprocess.", "ctypes.", "winreg.", "urllib.", "http.client.")):
        raise PermissionError("Sandbox denies filesystem/network/process access: " + event)
    if event.startswith("os.") and event not in {"os.putenv", "os.unsetenv"}:
        raise PermissionError("Sandbox denies operating system access: " + event)
    if event.startswith("sqlite3.connect"):
        raise PermissionError("Sandbox permits only its existing read-only connection")


def execute_in_worker(code, con, q, timeout=20):
    import time
    import pandas as pd
    import numpy as np
    check_code(code)
    deadline = time.monotonic() + timeout
    con.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
    con.set_authorizer(_sql_guard)
    def sql_answer(sql, typ, precision=None):
        cursor = con.execute(sql)
        rows = cursor.fetchall()
        return format_sql([col[0] for col in cursor.description], rows, typ, precision)
    names = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len", "list", "map", "max", "min", "next", "print", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError", "TypeError", "RuntimeError"]
    environment = {"__builtins__": {**{n: getattr(builtins, n) for n in names}, "__import__": _safe_import},
                   "con": con, "pd": SafeModule("pandas"), "np": SafeModule("numpy"), "math": math, "re": re, "json": json, "datetime": datetime,
                   "parse_vnd": parse_vnd, "parse_vn_date": parse_vn_date, "vn_norm": vn_norm,
                   "round_half_up": round_half_up, "as_of_date": q["as_of_date"], "question": q["question"],
                   "sql_answer": sql_answer}
    try:
        exec(compile(code, "<generated-program>", "exec"), environment)
        return validate_answer(environment.get("result"))
    finally:
        con.set_authorizer(None)
        con.set_progress_handler(None, 0)


def _worker(pipe, cache_dir, split, business_id):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for name in ALLOWED_IMPORTS:
        importlib.import_module(name)
    con = connect_business(cache_dir, split, business_id)
    os.environ.clear()
    if sys.platform != "win32":
        import resource
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        # Limit extra address space while allowing already imported numeric
        # libraries and their thread stacks on Kaggle's Linux image.
        import psutil
        limit = psutil.Process().memory_info().vms + 3 * 1024 ** 3
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    sys.addaudithook(_deny_io)
    pipe.send({"ready": True, "pid": os.getpid(), "readonly": True, "io_audit": True})
    while True:
        try:
            payload = pipe.recv()
        except EOFError:
            break
        if payload is None:
            break
        code, q, timeout = payload
        try:
            pipe.send({"ok": True, "answer": execute_in_worker(code, con, q, timeout)})
        except BaseException:
            try:
                details = traceback.format_exc()[-6000:]
            except PermissionError:
                details = str(sys.exc_info()[1])
            pipe.send({"ok": False, "traceback": details})
    con.close()


class Sandbox:
    def __init__(self, cache_dir, split, business_id, timeout=25):
        self.cache_dir, self.split, self.business_id, self.timeout = str(cache_dir), split, business_id, timeout
        self.process = None

    def _start(self):
        context = mp.get_context("spawn")
        self.pipe, remote = context.Pipe()
        self.process = context.Process(target=_worker, args=(remote, self.cache_dir, self.split, self.business_id), daemon=True)
        self.process.start()
        remote.close()
        if not self.pipe.poll(30):
            self.close()
            raise RuntimeError("Sandbox startup timed out")
        self.worker_status = self.pipe.recv()
        if not self.worker_status.get("ready"):
            raise RuntimeError("Sandbox did not signal readiness")

    def run(self, code, q):
        try:
            check_code(code)
        except (ValueError, SyntaxError):
            return {"ok": False, "traceback": traceback.format_exc()}
        if self.process is None or not self.process.is_alive():
            self._start()
        self.pipe.send((code, q, max(0.1, self.timeout - 0.5)))
        if self.pipe.poll(self.timeout):
            try:
                return self.pipe.recv()
            except EOFError:
                return {"ok": False, "traceback": "Worker exited unexpectedly"}
        self.close()
        return {"ok": False, "traceback": f"Timeout: program exceeded {self.timeout} seconds"}

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(5)
            self.process = None
            self.pipe.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
