from __future__ import annotations

import csv
import datetime as dt
import json
import re
import sqlite3
import functools
from pathlib import Path

from .parsers import vn_norm
from .sql_runtime import build_time_anchors, register_functions, slug

SYSTEM_PROMPT = """Bạn viết chương trình Python để tính đáp án từ dữ liệu doanh nghiệp Việt Nam.
Chỉ xuất code Python sạch, không markdown, không giải thích. Gán biến result là dict:
{'type':'number|percent|date|string|boolean|list|table|unanswerable','answer':giá_trị}.
unanswerable dùng reason dạng chuỗi, không có answer. Không trả hằng số đoán mò.
Sandbox cung cấp con (SQLite chỉ đọc), pd, np, math, re, json, datetime,
parse_vnd(x), parse_vn_date(x, default_year=None), round_half_up(x, digits=0),
vn_norm(x), as_of_date, question; sql_answer(sql,type,precision=None) trả dict đáp án.
Ví dụ: result = sql_answer('SELECT SUM("tien") FROM "ten_bang"', 'number', precision=0).
Bạn có thể dùng pd.read_sql_query(sql, con), Python, hoặc con.execute(sql).fetchall().
SQL UDF: vn_norm(x), vn_like(x,kw), vn_ym(x)->YYYYMM, vn_ymd(x)->YYYYMMDD,
parse_vnd(x), parse_vn_date(x), round_half_up(x,digits).
Tên bảng/cột và 2 dòng mẫu có trong schema; không giả định schema các shop giống nhau.
Số/tiền đã chuẩn hóa khi nhập SQLite; ngày nghiệp vụ dd/mm/yyyy, calendar.date ISO.
Không import os/subprocess/socket, không mở file, không mạng, không ghi dữ liệu.
Luật: doanh thu = tổng thành tiền DÒNG HÀNG, bỏ CẢ đơn hủy hoặc có trả hàng dù trả một phần,
kể cả trả sau as_of. Vẫn tính đang giao. Không dùng tổng đơn đã trừ giảm cả đơn/VAT/phí giao.
Ô trống thông tin đơn ở dòng tiếp nối kế thừa dòng đầu NHƯNG không điền khách lẻ sang đơn khác.
Loại dòng tổng phụ; chỉ khử bản ghi giống TOÀN BỘ cột trong cùng đơn; bảng không mã đơn giữ dòng trùng.
Không nhầm 'chuyen' chứa 'huy', 'hoan thanh' với trả hàng. Đếm COUNT DISTINCT mã đơn.
Bán chạy theo số lượng ĐV cơ bản và hệ số README/danh mục. Phí phục vụ có doanh thu nhưng không xếp hạng.
Nhóm theo đúng nhãn; khách vãng lai không xếp hạng. Có mã khách thì định danh bằng mã.
Tháng này/tuần này đến hết as_of; so tháng trước cùng số ngày. Tuần bắt đầu thứ Hai.
Tháng M/Y là cả tháng; năm thiếu dùng năm nay nếu kỳ không sau as_of, ngược lại năm trước.
Lịch âm, lễ, Tết tra calendar; Tết 23 Chạp đến mùng 10 Giêng, so trước Tết cùng số ngày.
Công nợ dùng tổng phải trả cả đơn trừ các lần trả đến ngày hỏi; bỏ hủy, COD, sàn; trả hàng vẫn có thể nợ.
Tuổi nợ từ ngày đặt. Thu nợ là tiền trả SAU ngày mua của đơn ghi nợ; không phải tổng tiền khách trả.
Lãi gộp dùng giá vốn trên dòng bán; lãi ròng trừ mọi chi phí. Nhập bỏ phiếu hủy.
Tiền làm tròn half-up về đồng; phần trăm dùng đơn vị %, có thể âm hoặc hơn 100, 2 chữ số; trung bình khác 2 chữ số.
list giữ thứ tự; top giảm tiêu chí, hòa thì mã tăng. table {'columns': [...], 'rows': [[...]]}.
Không đủ cột/dữ liệu hoặc kỳ hoàn toàn ngoài dữ liệu: unanswerable, không bịa số 0.
Chỉ dùng dữ liệu; không có giá trị null/NaN/Infinity trong kết quả.
"""


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def find_split(source, split):
    parent = Path(source) / split
    candidates = [parent, parent / split, *sorted(parent.glob("*/"))]
    for candidate in candidates:
        if (candidate / "questions.jsonl").is_file() and (candidate / "calendar.csv").is_file() and (candidate / "data").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot locate {split} containing questions.jsonl, calendar.csv and data/")


def connect_business(cache_dir, split, business_id):
    path = Path(cache_dir) / split / f"{business_id}.sqlite"
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    # ORDER BY/DISTINCT/window queries must not spill to filesystem in workers.
    con.execute("PRAGMA temp_store=MEMORY")
    register_functions(con)
    from .parsers import parse_vnd, parse_vn_date, round_half_up
    con.create_function("parse_vnd", 1, parse_vnd, deterministic=True)
    con.create_function("parse_vn_date", 1, parse_vn_date, deterministic=True)
    con.create_function("round_half_up", 2, round_half_up, deterministic=True)
    con.execute("PRAGMA query_only=ON")
    return con


@functools.lru_cache(maxsize=4096)
def calendar_context(calendar_path, as_of_date):
    rows = []
    with Path(calendar_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    today = dt.date.fromisoformat(as_of_date)
    years = {str(today.year), str(today.year - 1)}
    selected = [r for r in rows if r["date"].startswith(tuple(years)) and
                ((r.get("holiday") or "").strip() or
                 (r.get("lunar_month"), r.get("lunar_day")) in {("12", "23"), ("1", "10")})]
    compact = [{"date": r["date"], "lunar": f"{r['lunar_day']}/{r['lunar_month']}/{r['lunar_year']}",
                **({"holiday": r["holiday"]} if r["holiday"] else {})} for r in selected]
    return "calendar.csv đầy đủ trong bảng calendar; các mốc tham khảo: " + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


def build_schema_context(business_dir, con, question=None, manifest=None):
    """All file/sheet/table names, README text, normalized columns and 2 samples."""
    business_dir = Path(business_dir)
    lines = ["FILES:"]
    for file in sorted(business_dir.iterdir()):
        if file.is_file():
            lines.append(file.name)
            if file.suffix.lower() == ".md":
                lines.append(file.read_text(encoding="utf-8-sig"))
    if manifest:
        lines.append("SHEETS AND SOURCE MAPPING: " + json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    lines.append("SQL SCHEMA (normalized identifiers; samples are not full tables):")
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    groups = {}
    for table in tables:
        columns = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
        group = re.sub(r"(?:t|thang)?_?\d{2}_20\d{2}$", "MONTH_YEAR", table)
        key = (group, tuple(columns))
        groups.setdefault(key, []).append(table)
    for (group, columns), names in groups.items():
        lines.append("TABLES " + ", ".join('"' + n + '"' for n in names))
        lines.append("COLUMNS " + json.dumps(columns, ensure_ascii=False, separators=(",", ":")))
        # A pair for every sheet/table is recorded; compact rendering shares column lists.
        for table in names:
            samples = [list(r) for r in con.execute(f'SELECT * FROM "{table}" LIMIT 2')]
            lines.append(table + " SAMPLE2 " + json.dumps(samples, ensure_ascii=False, separators=(",", ":"), default=str))
    return "\n".join(lines)


def relevant_rulebook(rulebook, question):
    """Quote applicable source sections verbatim; common rules also live in system."""
    text = vn_norm(question)
    sections = re.split(r"(?m)(?=^## \d+\.)", rulebook)
    selected = {2, 7, 8, 10}
    if any(w in text for w in ["no ", " no", "cong no", "tuoi no", "mua chiu"]):
        selected.add(4)
    else:
        selected.add(1)
    if any(w in text for w in ["nhat", "top", "liet ke", "khach", "ban chay", "hot", "nhieu lan", "nhan vien"]):
        selected.add(3)
    if any(w in text for w in ["ton", "nhap", "gia", "loi", "lai", "het hang", "khong ban", "e "]):
        selected.add(5)
    if any(w in text for w in ["thuoc", "han", "hoat chat", "ke don", "lo ", "size", "giao", "ly"]):
        selected.add(6)
    return "\n".join(part for part in sections if (m := re.match(r"## (\d+)\.", part)) and int(m[1]) in selected)


def relevant_schema(schema, q):
    """Keep complete table inventory; select samples/columns using question dates."""
    question = vn_norm(q["question"])
    asof = dt.date.fromisoformat(q["as_of_date"])
    pairs = {(int(y), int(m)) for m, y in re.findall(r"(\d{1,2})\s*[/.-]\s*(20\d{2})", question)}
    pairs |= {(int(y), int(m)) for m, y in re.findall(r"thang\s*(\d{1,2})\s*(?:nam\s*)?(20\d{2})", question)}
    for y, m, d in re.findall(r"(20\d{2})-(\d{2})-(\d{2})", question):
        pairs.add((int(y), int(m)))
    if not pairs:
        pairs.add((asof.year, asof.month))
    # Neighboring months cover previous-period comparisons, weeks and price effects.
    expanded = set(pairs)
    for y, m in pairs:
        serial = y * 12 + m - 1
        for offset in [-2, -1, 1]:
            yy, mm = divmod(serial + offset, 12)
            expanded.add((yy, mm + 1))
    prefix, _, body = schema.partition("SQL SCHEMA (normalized identifiers; samples are not full tables):")
    inventory = []
    blocks = re.split(r"(?m)(?=^TABLES )", body)
    kept = []
    for block in blocks:
        if not block.startswith("TABLES "):
            continue
        lines = block.splitlines()
        tables = re.findall(r'"([^"]+)"', lines[0])
        inventory.extend(tables)
        active = []
        for name in tables:
            found = re.search(r"(?:t|thang)?_?(\d{2})_(20\d{2})$", name)
            if found is None or (int(found[2]), int(found[1])) in expanded:
                active.append(name)
        if not active:
            continue
        kept.append("TABLES " + ", ".join('"' + n + '"' for n in active))
        kept.extend(line for line in lines[1:] if not " SAMPLE2 " in line or line.split(" SAMPLE2 ")[0] in active)
    # All original filenames and README are preserved; verbose sheet inventory is
    # already represented by normalized table inventory and saved source manifest.
    prefix = re.sub(r"(?m)^SHEETS AND SOURCE MAPPING:.*$", "", prefix)
    return prefix + "\nALL TABLE NAMES: " + ", ".join(inventory) + "\nRELEVANT SCHEMA:\n" + "\n".join(kept)


def build_messages(q, split_root, schema_text, extra_rulebook=""):
    split_root = Path(split_root)
    if not extra_rulebook:
        rule_path = split_root / "rulebook.md"
        if not rule_path.exists():
            candidates = list(split_root.parent.glob("train/rulebook.md"))
            rule_path = candidates[0] if candidates else rule_path
        if rule_path.exists():
            extra_rulebook = rule_path.read_text(encoding="utf-8-sig")
    content = (f"business_id={q['business_id']}\nas_of_date={q['as_of_date']}\n"
               + build_time_anchors(q["as_of_date"]) + "\n" + relevant_schema(schema_text, q) + "\n"
               + calendar_context(split_root / "calendar.csv", q["as_of_date"]) + "\n"
               + ("RULEBOOK (nguyên văn các mục áp dụng):\n" + (relevant_rulebook(extra_rulebook, q["question"]) or extra_rulebook) + "\n" if extra_rulebook else "")
               + "QUESTION: " + q["question"])
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
