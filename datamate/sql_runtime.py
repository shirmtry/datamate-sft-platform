"""SQL runtime for DataMate.

Loads a business folder (XLSX / CSV / SQLite) into a single in-memory SQLite
database whose table/column names match the gold SFT convention:

    table  = "<business_id>_<file_slug>_<sheet_slug>"
    column = slug(header)          # lowercase, accents stripped, _ separator

Registers the Vietnamese helper functions used by the gold SQL:
    vn_norm(x)        -> lowercase, accent-free, whitespace-collapsed string
    vn_like(col, kw)  -> accent-insensitive substring match (kw is pure, no %)
    vn_ym(date)       -> 'YYYYMM'
    vn_ymd(date)      -> 'YYYYMMDD'

Dates are stored as TEXT 'dd/mm/yyyy' (or 'dd/mm/yyyy HH:MM:SS'); numbers as
INTEGER/REAL; everything else as TEXT. Row order is preserved (rowid) so the
forward-fill / DISTINCT patterns in the gold SQL behave identically.
"""

from __future__ import annotations

import csv
import datetime as dt
import functools
import json
import os
import re
import sqlite3
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import openpyxl

try:
    from .parsers import parse_vnd as _parse_num, parse_vn_date as _parse_date_cell
except ImportError:
    from parsers import parse_vnd as _parse_num, parse_vn_date as _parse_date_cell

_PURE_NUM_RE = re.compile(r"^[+-]?[\d.,\s]+$")
_DATE_HINT_RE = re.compile(r"(\d{1,4}[/.\-]\d{1,2}[/.\-]\d{2,4}|thg|tháng|ngay|ngày|\d{4}-\d{2}-\d{2})", re.IGNORECASE)
# 'd/m' with no year (rulebook §8: inherit the year of the sheet holding the row)
_DM_RE = re.compile(r"^(\d{1,2})/(\d{1,2})$")
_SHEET_YEAR_RE = re.compile(r"(20\d{2})")


def _to_vn_date(iso: str) -> str:
    """'YYYY-MM-DD[ HH:MM:SS]' -> 'dd/mm/yyyy[ HH:MM:SS]'."""
    if " " in iso:
        d, t = iso.split(" ", 1)
    else:
        d, t = iso, ""
    parts = d.split("-")
    if len(parts) == 3:
        out = f"{parts[2]}/{parts[1]}/{parts[0]}"
        return f"{out} {t}" if t else out
    return iso

# --------------------------------------------------------------------------- #
# Naming / normalization helpers
# --------------------------------------------------------------------------- #

def _strip_accents_lower(s: str) -> str:
    s = s.lower().replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _repair_name(s: str) -> str:
    """Repair CP437-mojibake filenames (UTF-8 bytes mis-decoded by zip extraction)."""
    try:
        return s.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def slug(s: Any) -> str:
    """lowercase, accent-free, non-alphanumeric runs -> single underscore."""
    s = _strip_accents_lower(str(s))
    s = re.sub(r"[^0-9a-z]+", "_", s)
    return s.strip("_")


def vn_norm(x: Any) -> str:
    if x is None:
        return ""
    s = _strip_accents_lower(str(x))
    return re.sub(r"\s+", " ", s).strip()


def vn_like(col: Any, kw: Any) -> bool:
    if col is None or kw is None:
        return False
    return vn_norm(kw) in vn_norm(col)


# --------------------------------------------------------------------------- #
# Date parsing (DB stores dd/mm/yyyy text; be tolerant of other formats)
# --------------------------------------------------------------------------- #

_DATE_RE = re.compile(
    r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})"
    r"(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*$")
_ISO_RE = re.compile(
    r"^\s*(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?\s*$")


def _date_parts(x: Any) -> Optional[Tuple[int, int, int, int, int, int]]:
    if x is None:
        return None
    if isinstance(x, (dt.datetime, dt.date)):
        if isinstance(x, dt.datetime):
            return (x.year, x.month, x.day, x.hour, x.minute, x.second)
        return (x.year, x.month, x.day, 0, 0, 0)
    s = str(x).strip()
    if not s:
        return None
    m = _DATE_RE.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        H = int(m.group(4) or 0); M = int(m.group(5) or 0); S = int(m.group(6) or 0)
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return (y, mo, d, H, M, S)
    m = _ISO_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        H = int(m.group(4) or 0); M = int(m.group(5) or 0); S = int(m.group(6) or 0)
        return (y, mo, d, H, M, S)
    # Excel serial date (number)
    try:
        f = float(s)
        if 20000 < f < 80000:
            base = dt.datetime(1899, 12, 30)
            d = base + dt.timedelta(days=f)
            return (d.year, d.month, d.day, d.hour, d.minute, d.second)
    except (ValueError, OverflowError):
        pass
    return None


def vn_ym(x: Any) -> Optional[str]:
    p = _date_parts(x)
    return f"{p[0]:04d}{p[1]:02d}" if p else None


def vn_ymd(x: Any) -> Optional[str]:
    p = _date_parts(x)
    return f"{p[0]:04d}{p[1]:02d}{p[2]:02d}" if p else None


def register_functions(con: sqlite3.Connection) -> None:
    con.create_function("vn_norm", 1, vn_norm, deterministic=True)
    con.create_function("vn_like", 2, vn_like, deterministic=True)
    con.create_function("vn_ym", 1, vn_ym, deterministic=True)
    con.create_function("vn_ymd", 1, vn_ymd, deterministic=True)


# --------------------------------------------------------------------------- #
# Cell value conversion (preserve the representation the gold SQL expects)
# --------------------------------------------------------------------------- #

_MONEY_RE = re.compile(r"^([+-]?[\d.,]+)\s*(đ|k|tr|vnđ|vnd|đồng|dong)$",
                       re.IGNORECASE)
# '1tr440' = 1 triệu 440 nghìn = 1_440_000; '2tr' = 2_000_000. The nghìn part is
# always exactly 3 digits in these source formats; _MONEY_RE misses it
# because 'tr' sits mid-string, so SUM(tien) would otherwise drop these cells.
_TR_MONEY_RE = re.compile(r"^([+-]?\d+)\s*tr(\d{3})?$", re.IGNORECASE)


@functools.lru_cache(maxsize=200000)
def _convert_str(s: str) -> Any:
    st = s.strip()
    if st == "":
        return None
    if _PURE_NUM_RE.fullmatch(st):
        n = _parse_num(s)
        if n is not None:
            return int(n) if float(n).is_integer() else n
        return s
    m = _TR_MONEY_RE.match(st)
    if m:
        return _parse_num(st)
    m = _MONEY_RE.match(st)
    if m:
        n = _parse_num(m.group(1))
        if n is not None:
            mult = {"k": 1000, "tr": 1000000}.get(m.group(2).lower(), 1)
            v = n * mult
            return int(v) if float(v).is_integer() else v
    if _DATE_HINT_RE.search(st):
        iso = _parse_date_cell(st, allow_serial=False)
        if iso:
            return _to_vn_date(iso)
    number = _parse_num(st)
    return number if number is not None else s


def _cell_value(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, dt.datetime):
        if v.hour == 0 and v.minute == 0 and v.second == 0:
            return v.strftime("%d/%m/%Y")
        return v.strftime("%d/%m/%Y %H:%M:%S")
    if isinstance(v, dt.date):
        return v.strftime("%d/%m/%Y")
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        if v.is_integer():
            return int(v)
        return v
    if isinstance(v, int):
        return v
    return _convert_str(str(v))


def _read_xlsx_sheet(ws) -> Tuple[List[str], List[List[Any]]]:
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        return [], []
    # Sheets may start with filter/title rows; the real header is the widest
    # row near the top.
    best_i, best_n = 0, -1
    for i, r in enumerate(rows[:10]):
        n = sum(1 for c in r if c is not None and str(c).strip() != "")
        if n > best_n:
            best_i, best_n = i, n
    header = [("" if c is None else str(c)) for c in rows[best_i]]
    while header and header[-1].strip() == "":
        header.pop()
    data = [[_cell_value(c) for c in r] for r in rows[best_i + 1:]]
    ym = _SHEET_YEAR_RE.search(ws.title)
    if ym:
        yr = int(ym.group(1))
        for row in data:
            for j, c in enumerate(row):
                if isinstance(c, str):
                    dm = _DM_RE.match(c.strip())
                    if dm:
                        d, mo = int(dm.group(1)), int(dm.group(2))
                        if 1 <= mo <= 12 and 1 <= d <= 31:
                            row[j] = f"{d:02d}/{mo:02d}/{yr}"
    return header, data


def _read_csv(path: str) -> Tuple[List[str], List[List[Any]]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(f, dialect)
        rows = list(reader)
    if not rows:
        return [], []
    header = rows[0]
    data = []
    for r in rows[1:]:
        data.append([_coerce_csv_cell(c) for c in r])
    return header, data


def _coerce_csv_cell(s: str) -> Any:
    return _convert_str(s)


# --------------------------------------------------------------------------- #
# Business -> SQLite loading (cached per business)
# --------------------------------------------------------------------------- #

_BUSINESS_CACHE: Dict[str, sqlite3.Connection] = {}
_CACHE_MAX = 6


def _serial_to_str(v: float) -> str:
    d = dt.datetime(1899, 12, 30) + dt.timedelta(days=float(v))
    if d.hour == 0 and d.minute == 0 and d.second == 0:
        return d.strftime("%d/%m/%Y")
    return d.strftime("%d/%m/%Y %H:%M:%S")


def _is_serial(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and 20000.0 < v < 80000.0


def _normalize_date_columns(header: List[str], data: List[List[Any]]) -> None:
    """Excel exports mix serial dates and text dates in one column; unify to
    dd/mm/yyyy so GROUP BY / DISTINCT see a single representation per day."""
    ncols = len(header)
    for j in range(ncols):
        sample = [r[j] for r in data[:500] if j < len(r) and r[j] is not None]
        if not sample or not any(_is_serial(v) for v in sample):
            continue
        has_text_date = any(isinstance(v, str) and _parse_date_cell(
            v, allow_serial=False) for v in sample)
        all_serial = all(_is_serial(v) for v in sample)
        h = slug(header[j])
        header_hint = any(k in h for k in ("ngay", "date", "thoi_gian", "gio"))
        if not (has_text_date or (all_serial and header_hint)):
            continue
        for r in data:
            if j < len(r) and _is_serial(r[j]):
                try:
                    r[j] = _serial_to_str(r[j])
                except (OverflowError, ValueError):
                    pass


def _create_table(con: sqlite3.Connection, table: str,
                  header: List[str], data: List[List[Any]]) -> None:
    _normalize_date_columns(header, data)
    cols = []
    seen: Dict[str, int] = {}
    for h in header:
        c = slug(h) or "col"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        cols.append(c)
    if not cols:
        return
    coldefs = ", ".join(f'"{c}"' for c in cols)
    con.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({coldefs})')
    placeholders = ", ".join("?" for _ in cols)
    ncols = len(cols)
    batch = []
    for row in data:
        row = list(row) + [None] * (ncols - len(row)) if len(row) < ncols else row[:ncols]
        batch.append(row)
        if len(batch) >= 2000:
            con.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', batch)
            batch = []
    if batch:
        con.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', batch)


def load_business(business_dir: str, business_id: str,
                  use_cache: bool = True) -> sqlite3.Connection:
    """Load all data files of a business into one SQLite connection."""
    key = os.path.abspath(business_dir)
    if use_cache and key in _BUSINESS_CACHE:
        return _BUSINESS_CACHE[key]

    con = sqlite3.connect(":memory:", check_same_thread=False)
    con.row_factory = sqlite3.Row
    register_functions(con)

    files = sorted(os.listdir(business_dir))
    for fn in files:
        path = os.path.join(business_dir, fn)
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(fn)[1].lower()
        file_slug = slug(_repair_name(os.path.splitext(fn)[0]))
        if ext in (".xlsx", ".xlsm"):
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                for ws in wb.worksheets:
                    header, data = _read_xlsx_sheet(ws)
                    if not header:
                        continue
                    table = f"{business_id}_{file_slug}_{slug(ws.title)}"
                    _create_table(con, table, header, data)
            finally:
                wb.close()
        elif ext == ".csv":
            header, data = _read_csv(path)
            if header:
                table = f"{business_id}_{file_slug}"
                _create_table(con, table, header, data)
        elif ext in (".sqlite", ".sqlite3", ".db"):
            src = sqlite3.connect(path)
            try:
                tabs = [r[0] for r in src.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' "
                    "AND name NOT LIKE 'sqlite_%'").fetchall()]
                for t in tabs:
                    cur = src.execute(f'SELECT * FROM "{t}"')
                    header = [d[0] for d in cur.description]
                    data = [[_cell_value(cell) for cell in row] for row in cur.fetchall()]
                    table = f"{business_id}_{slug(t)}"
                    _create_table(con, table, header, data)
            finally:
                src.close()
    con.commit()

    if use_cache:
        if len(_BUSINESS_CACHE) >= _CACHE_MAX:
            old_key = next(iter(_BUSINESS_CACHE))
            try:
                _BUSINESS_CACHE[old_key].close()
            except Exception:
                pass
            del _BUSINESS_CACHE[old_key]
        _BUSINESS_CACHE[key] = con
    return con


# --------------------------------------------------------------------------- #
# SQL execution + canonical results
# --------------------------------------------------------------------------- #

def execute_sql(con: sqlite3.Connection, sql: str,
                timeout_sec: float = 30.0) -> Tuple[List[str], List[Tuple]]:
    """Run a SELECT, return (column_names, rows). Caller handles errors."""
    con.execute("PRAGMA query_only = ON")
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = [tuple(r) for r in cur.fetchall()]
    return cols, rows


def canonical_result(cols: List[str], rows: List[Tuple]) -> Any:
    """Hashable, order-insensitive-for-sets canonical form for comparison."""
    def norm_cell(v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, float):
            if v.is_integer():
                return int(v)
            return round(v, 4)
        if isinstance(v, (int,)):
            return v
        return vn_norm(v)
    norm_rows = [tuple(norm_cell(c) for c in r) for r in rows]
    return tuple(norm_rows)


def results_equal(a: Tuple[List[str], List[Tuple]],
                  b: Tuple[List[str], List[Tuple]]) -> bool:
    return canonical_result(*a) == canonical_result(*b)


# --------------------------------------------------------------------------- #
# Schema rendering + inference prompt building
# --------------------------------------------------------------------------- #

_TS_RE = re.compile(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}$")
_D_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")


def _infer_col_type(con: sqlite3.Connection, table: str, col: str) -> str:
    vals = [r[0] for r in con.execute(
        f'SELECT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL LIMIT 200').fetchall()]
    if not vals:
        return "TEXT"
    has_float = False
    all_num = True
    all_ts = True
    all_d = True
    for v in vals:
        if isinstance(v, bool):
            all_num = False
        elif isinstance(v, int):
            pass
        elif isinstance(v, float):
            has_float = True
        elif isinstance(v, str):
            all_num = False
            if not _TS_RE.match(v):
                all_ts = False
            if not _D_RE.match(v):
                all_d = False
        else:
            all_num = False
            all_ts = False
            all_d = False
    if all_num:
        return "REAL" if has_float else "INTEGER"
    if all_ts:
        return "TIMESTAMP"
    if all_d:
        return "DATE"
    return "TEXT"


def build_schema_text(con: sqlite3.Connection, business_id: str) -> str:
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
    lines = ["Schema (chỉ các bảng của doanh nghiệp này):"]
    for t in tables:
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
        n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        coldefs = []
        enums = []
        for c in cols:
            typ = _infer_col_type(con, t, c)
            coldefs.append(f'"{c}" {typ}')
            if typ == "TEXT":
                dc = con.execute(
                    f'SELECT COUNT(DISTINCT "{c}") FROM "{t}" WHERE "{c}" IS NOT NULL'
                ).fetchone()[0]
                if 0 < dc <= 10:
                    vs = [r[0] for r in con.execute(
                        f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL'
                    ).fetchall()]
                    enums.append(f'    · "{c}" ∈ {{{", ".join(str(v) for v in vs)}}}')
        lines.append(f'- "{t}" ({n} dòng): ' + ", ".join(coldefs))
        lines.extend(enums)
    return "\n".join(lines)


def _fmt_d(d: dt.date) -> str:
    return d.strftime("%d/%m/%Y")


def build_time_anchors(as_of: str) -> str:
    y, m, d = (int(x) for x in as_of.split("-"))
    today = dt.date(y, m, d)
    yesterday = today - dt.timedelta(days=1)
    monday = today - dt.timedelta(days=today.weekday())
    prev_monday = monday - dt.timedelta(days=7)
    prev_sunday = monday - dt.timedelta(days=1)
    first_month = today.replace(day=1)
    prev_month_last = first_month - dt.timedelta(days=1)
    prev_month_first = prev_month_last.replace(day=1)
    # same period previous month (clamp day)
    import calendar
    day_clamped = min(today.day, calendar.monthrange(prev_month_first.year, prev_month_first.month)[1])
    same_prev = prev_month_first.replace(day=day_clamped)
    quarter_start_month = 3 * ((today.month - 1) // 3) + 1
    quarter_first = today.replace(month=quarter_start_month, day=1)
    last7 = today - dt.timedelta(days=6)
    last30 = today - dt.timedelta(days=29)
    ymd = today.strftime("%Y%m%d")
    lines = [
        "Mốc thời gian:",
        f"- Hôm nay (as_of): {_fmt_d(today)} [{ymd}]",
        f"- Hôm qua: {_fmt_d(yesterday)}",
        f"- Đầu tuần (thứ 2): {_fmt_d(monday)}",
        f"- Tuần này: {_fmt_d(monday)} -> {_fmt_d(today)}",
        f"- Tuần trước (thứ 2 -> chủ nhật): {_fmt_d(prev_monday)} -> {_fmt_d(prev_sunday)}",
        "- Ca sáng: 06:00-13:59; Ca chiều: 14:00-21:59",
        f"- Tháng này: {_fmt_d(first_month)} -> {_fmt_d(today)} [tháng {today.strftime('%Y%m')}]",
        f"- Tháng trước: {_fmt_d(prev_month_first)} -> {_fmt_d(prev_month_last)} [tháng {prev_month_first.strftime('%Y%m')}]",
        f"- Cùng kỳ tháng trước: {_fmt_d(prev_month_first)} -> {_fmt_d(same_prev)}",
        f"- Năm nay: 01/01/{today.year} -> {_fmt_d(today)}",
        f"- Quý này: {_fmt_d(quarter_first)} -> {_fmt_d(today)}",
        f"- 7 ngày gần nhất: {_fmt_d(last7)} -> {_fmt_d(today)}",
        f"- 30 ngày gần nhất: {_fmt_d(last30)} -> {_fmt_d(today)}",
    ]
    return "\n".join(lines)


def get_system_prompt() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "system_prompt.txt"), encoding="utf-8") as f:
        return f.read()


def build_user_prompt(business_id: str, question: str, as_of_date: str,
                      business_dir: str, con: Optional[sqlite3.Connection] = None) -> str:
    if con is None:
        con = load_business(business_dir, business_id)
    readme_path = os.path.join(business_dir, "README.md")
    readme = ""
    if os.path.exists(readme_path):
        with open(readme_path, encoding="utf-8") as f:
            readme = f.read().strip()
    y, m, d = (int(x) for x in as_of_date.split("-"))
    as_of_vn = f"{d:02d}/{m:02d}/{y}"
    as_of_ymd = f"{y}{m:02d}{d:02d}"
    schema = build_schema_text(con, business_id)
    parts = [
        f"Doanh nghiệp: {business_id}",
        f"Ngày hiện tại (as_of): {as_of_vn} [{as_of_ymd}]",
        "",
        build_time_anchors(as_of_date),
        "",
        "README nghiệp vụ:",
        readme,
        "",
        schema,
        "",
        f"Câu hỏi: {question}",
        "",
        "Trả về JSON theo đúng định dạng.",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# SQL extraction + answer formatting
# --------------------------------------------------------------------------- #

_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> Optional[str]:
    if not text:
        return None
    text = text.strip()
    # JSON wrapper {"sql": "..."}
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                sql = obj.get("sql")
                if sql is None or obj.get("type") == "unanswerable":
                    return None
                return str(sql).strip()
        except json.JSONDecodeError:
            m = re.search(r'"sql"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            if m:
                return m.group(1).encode().decode("unicode_escape").strip()
    fm = _SQL_FENCE_RE.search(text)
    if fm:
        return fm.group(1).strip()
    if re.match(r"(?is)^\s*(SELECT|WITH)\b", text):
        return text.rstrip(";").strip()
    if text.lower() in ("null", "none", "unanswerable"):
        return None
    return text.rstrip(";").strip() or None


def infer_answer_type(question: str, cols: List[str],
                      rows: List[Tuple]) -> str:
    """Public questions carry no `type`; infer it from question + result shape."""
    if not rows:
        return "abstain"
    q = vn_norm(question)
    ncols = len(cols)
    if len(rows) == 1 and ncols == 1:
        v = rows[0][0]
        if v is None:
            return "abstain"
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if ("phan tram" in q or "ty le" in q or "ti le" in q
                    or "ty trong" in q or "ti trong" in q
                    or re.search(r"(?<![0-9])%", question)):
                return "percent"
            if v in (0, 1):
                _count = ("bao nhieu" in q or "so luong" in q
                          or "dem giup" in q or re.search(r"\bmay\b", q))
                _yesno = ("co phai" in q or "dung khong" in q
                          or re.search(r"khong\s*\??\s*$", q))
                if _yesno and not _count:
                    return "boolean"
            return "number"
        if isinstance(v, str) and _date_parts(v):
            return "date"
        return "string"
    if ncols == 1:
        return "list"
    if len(rows) == 1:
        return "list"
    return "table"


def format_answer(cols: List[str], rows: List[Tuple], typ: str) -> Dict[str, Any]:
    if typ == "unanswerable" or not rows:
        if typ == "unanswerable":
            return {"type": "unanswerable", "reason": "không đủ dữ liệu"}
    if not rows:
        return {"type": "abstain"}
    if typ in ("number", "percent", "boolean", "date", "string"):
        v = rows[0][0] if rows[0] else None
        if v is None:
            return {"type": "abstain"}
        if typ == "boolean":
            return {"type": "boolean", "answer": bool(v)}
        if typ == "percent":
            try:
                return {"type": "percent", "answer": round(float(v), 2)}
            except (ValueError, TypeError):
                return {"type": "string", "answer": str(v)}
        if typ == "number":
            try:
                f = float(v)
                return {"type": "number", "answer": int(f + 0.5) if f >= 0 else -int(-f + 0.5)}
            except (ValueError, TypeError):
                return {"type": "string", "answer": str(v)}
        if typ == "date":
            p = _date_parts(v)
            if p:
                return {"type": "date", "answer": f"{p[0]:04d}-{p[1]:02d}-{p[2]:02d}"}
            return {"type": "string", "answer": str(v)}
        return {"type": "string", "answer": str(v)}
    if typ == "list":
        vals = list(rows[0]) if len(rows) == 1 and len(cols) > 1 \
            else [r[0] for r in rows]
        out = []
        for v in vals:
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            out.append(v)
        return {"type": "list", "answer": out}
    if typ == "table":
        clean_rows = []
        for r in rows:
            clean_rows.append([int(v) if isinstance(v, float) and v.is_integer() else v
                               for v in r])
        return {"type": "table", "answer": {"columns": list(cols), "rows": clean_rows}}
    return {"type": "abstain"}
