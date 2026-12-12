from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import openpyxl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datamate.answers import exact_match, format_sql, validate_answer
from datamate.context import build_messages, build_schema_context, find_split
from datamate.parsers import parse_vnd, parse_vn_date, round_half_up
from datamate.sandbox import Sandbox, check_code
from datamate.sql_runtime import load_business


@pytest.mark.parametrize("text,expected", [
    ("79k", 79000), ("3tr", 3000000), ("569.000đ", 569000), ("129 000", 129000),
    ("6,8", 6.8), ("-", None), ("#VALUE!", None), ("1tr440", 1440000),
    ("-1tr440", -1440000), ("1,500.0000", 1500), ("1.500,50", 1500.5),
    ("(12.000đ)", -12000), ("2 thùng", 2), ("0,125", .125), (float("nan"), None),
])
def test_numbers(text, expected):
    assert parse_vnd(text) == expected


@pytest.mark.parametrize("text,year,expected", [
    ("2025-02-01", None, "2025-02-01"), ("01/02/2025", None, "2025-02-01"),
    ("01.01.2024", None, "2024-01-01"), ("1 thg 6 2025", None, "2025-06-01"),
    ("1 tháng 6 năm 2025", None, "2025-06-01"), ("1/1", 2026, "2026-01-01"),
    ("1/1", None, None), (45658, None, "2025-01-01"), ("31/02/2025", None, None),
    ("2025-2-1 06:01:02", None, "2025-02-01 06:01:02"),
])
def test_dates(text, year, expected):
    assert parse_vn_date(text, year) == expected


def test_rounding_and_exact_types():
    assert round_half_up(2.5) == 3
    assert round_half_up(-2.5) == -3
    assert round_half_up(1.005, 2) == 1.01
    assert format_sql(["growth"], [(-130.455,)], "percent")["answer"] == -130.46
    assert not exact_match({"type": "number", "answer": True}, {"type": "number", "answer": 1})
    assert not exact_match({"type": "number", "answer": 100000001}, {"type": "number", "answer": 100000000})
    assert not exact_match({"type": "string", "answer": "Sting dầu"}, {"type": "string", "answer": "Sting dâu"})
    assert exact_match({"type": "string", "answer": "SP001"}, {"type": "string", "answer": "Nước suối", "alias": ["SP001"]})
    with pytest.raises(ValueError):
        validate_answer({"type": "date", "answer": "2025-02-31"})
    with pytest.raises(ValueError):
        validate_answer({"type": "list", "answer": [float("nan")]})


@pytest.fixture
def business(tmp_path):
    root = tmp_path / "train/train"
    directory = root / "data/biz_fixture"
    directory.mkdir(parents=True)
    (root / "questions.jsonl").write_text('{}\n', encoding="utf-8")
    (root / "calendar.csv").write_text("date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday\n2025-01-22,3,23,12,2024,false,\n2025-02-07,5,10,1,2025,false,\n", encoding="utf-8")
    (root / "rulebook.md").write_text("Full rulebook fixture: đơn trả hàng vẫn tính nợ; bỏ cả đơn khỏi doanh thu", encoding="utf-8")
    (directory / "README.md").write_text("Ngày thiếu năm lấy năm sheet. Giá vốn ghi trên dòng.", encoding="utf-8")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Thang 01 2025"
    ws.append(["BÁO CÁO"])
    ws.append([])
    ws.append(["Mã đơn", "Ngày bán", "Tên hàng", "Số lượng", "Thành tiền", "Trạng thái"])
    ws.append(["A", "1/1", "Nước suối", 2, "79k", "Hoàn thành"])
    ws.append([None, None, "Bánh", 1, "6,8", None])
    wb.save(directory / "sales.xlsx")
    (directory / "products.csv").write_text("mã,tên\nSP1,Nước suối\n", encoding="utf-8-sig")
    with sqlite3.connect(directory / "source.sqlite") as con:
        con.execute("CREATE TABLE extra (id TEXT, amount TEXT)")
        con.execute("INSERT INTO extra VALUES ('x','129 000')")
    return tmp_path, root, directory


def test_schema_xlsx_csv_sqlite_and_context(business):
    base, root, directory = business
    assert find_split(base, "train") == root.resolve()
    con = load_business(str(directory), "biz_fixture", use_cache=False)
    rows = con.execute('SELECT * FROM "biz_fixture_sales_thang_01_2025"').fetchall()
    assert rows[0][1] == "01/01/2025" and rows[0][4] == 79000
    assert con.execute('SELECT amount FROM biz_fixture_extra').fetchone()[0] == 129000
    schema = build_schema_context(directory, con)
    assert "README.md" in schema and "SAMPLE2" in schema and "biz_fixture_products" in schema
    q = {"business_id": "biz_fixture", "as_of_date": "2025-02-07", "question": "Tết năm nay bán bao nhiêu?"}
    messages = build_messages(q, root, schema)
    assert "Full rulebook fixture" in messages[1]["content"]
    assert "2025-01-22" in messages[1]["content"] and "2025-02-07" in messages[1]["content"]
    con.close()


@pytest.fixture
def cache(tmp_path):
    directory = tmp_path / "cache/train"
    directory.mkdir(parents=True)
    path = directory / "biz_fixture.sqlite"
    with sqlite3.connect(path) as con:
        con.executescript("""
        CREATE TABLE orders(id TEXT, date TEXT, status TEXT, method TEXT, total INTEGER);
        INSERT INTO orders VALUES ('A','01/01/2025','completed','debt',110),('B','02/01/2025','returned','debt',200),
           ('C','02/01/2025','cancelled','debt',300),('D','02/01/2025','shipping','cash',400),('E','02/01/2025','completed','cod',500);
        CREATE TABLE lines(oid TEXT, amount INTEGER, qty REAL);
        INSERT INTO lines VALUES ('A',100,1),('B',200,2),('B',-50,-.5),('C',300,3),('D',400,4),('E',500,5);
        CREATE TABLE payments(oid TEXT,date TEXT,amount INTEGER);
        INSERT INTO payments VALUES ('A','01/01/2025',10),('A','03/01/2025',40),('A','05/01/2025',60),('B','02/01/2025',100);
        CREATE TABLE calendar(date TEXT,lunar_day INTEGER,lunar_month INTEGER,lunar_year INTEGER);
        INSERT INTO calendar VALUES ('2025-01-22',23,12,2024),('2025-02-07',10,1,2025);
        """)
    return tmp_path / "cache", path


QUESTION = {"as_of_date": "2025-01-03", "question": "Tổng doanh thu?"}


def test_isolation_rules_and_recovery(cache):
    root, path = cache
    with Sandbox(root, "train", "biz_fixture", timeout=1) as sandbox:
        outcome = sandbox.run("result = sql_answer('SELECT SUM(amount) FROM lines WHERE oid IN (SELECT id FROM orders WHERE status IN (\"completed\",\"shipping\"))', 'number')", QUESTION)
        assert outcome["ok"] and outcome["answer"]["answer"] == 1000, outcome
        outcome = sandbox.run("result = sql_answer('SELECT SUM(MAX(0,total - COALESCE((SELECT SUM(amount) FROM payments p WHERE p.oid=o.id AND vn_ymd(p.date)<=\"20250103\"),0))) FROM orders o WHERE status<>\"cancelled\" AND method<>\"cod\"', 'number')", QUESTION)
        assert outcome["ok"] and outcome["answer"]["answer"] == 560, outcome
        outcome = sandbox.run("result = sql_answer('SELECT date FROM calendar WHERE lunar_day=23 AND lunar_month=12 AND lunar_year=2024', 'date')", QUESTION)
        assert outcome["ok"] and outcome["answer"]["answer"] == "2025-01-22", outcome
        assert sandbox.worker_status["pid"] != __import__("os").getpid()
        assert sandbox.worker_status["readonly"] and sandbox.worker_status["io_audit"]
        for code in ["con.execute('DELETE FROM lines')", "con.execute(\"ATTACH DATABASE ':memory:' AS other\")", "con.execute('PRAGMA query_only=OFF')", "result = pd.read_csv('secret.txt')", "result = pd.io.common.os.environ", "result = np.lib.npyio.DataSource()", "result = pd.DataFrame({'x':[1]}).to_markdown('sandbox-write.txt')"]:
            outcome = sandbox.run(code, QUESTION)
            assert not outcome["ok"], code
        # Exercise the audit boundary through indirect module access as well as AST checks.
        for code in ["result = datetime.sys.modules['socket'].socket()", "result = datetime.sys.modules['pathlib'].Path('secret.txt').read_text()"]:
            outcome = sandbox.run(code, QUESTION)
            assert not outcome["ok"], code
        outcome = sandbox.run("while True: pass", QUESTION)
        assert not outcome["ok"] and "Timeout" in outcome["traceback"]
        outcome = sandbox.run("result = {'type':'number','answer':parse_vnd('3tr')}", QUESTION)
        assert outcome["ok"] and outcome["answer"]["answer"] == 3000000, outcome
    with sqlite3.connect(path) as con:
        assert con.execute("SELECT COUNT(*) FROM lines").fetchone()[0] == 6


@pytest.mark.parametrize("code", [
    "import os", "import socket", "import subprocess", "from pandas.io import common", "from math import __loader__",
    "result = con.__class__", "getattr(pd,'read_csv')('x')", "open('secret.txt')", "exec('print(1)')",
    "pd.DataFrame.to_csv = print", "import math as _math",
])
def test_ast_forbids_escape_paths(code):
    with pytest.raises(ValueError):
        check_code(code)
