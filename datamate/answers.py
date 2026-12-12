from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal

from .parsers import parse_vn_date, round_half_up

TYPES = {"number", "percent", "date", "boolean", "string", "list", "table", "unanswerable"}


def json_value(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, Decimal):
        value = float(value)
    if value is None:
        raise ValueError("Result contains None/null; inspect missing data rather than guessing zero")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Result contains NaN/Infinity")
        return int(value) if value.is_integer() else value
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, (str, bool, int)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Unsupported result type {type(value).__name__}")


def validate_answer(answer, allow_abstain=False):
    if not isinstance(answer, dict):
        raise TypeError("Assign result = {'type': ..., 'answer': ...}")
    typ = answer.get("type")
    if typ == "unanswerable":
        reason = answer.get("reason", "Dữ liệu không đủ để trả lời")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("An unanswerable response needs a nonempty reason string")
        return {"type": typ, "reason": reason}
    if allow_abstain and typ == "abstain":
        return {"type": typ}
    if typ not in TYPES:
        raise ValueError(f"Unknown answer type: {typ}")
    value = json_value(answer.get("answer"))
    if typ in {"number", "percent"} and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ValueError(f"{typ} answer must be a JSON number")
    if typ == "percent":
        value = round_half_up(value, 2)
    if typ == "boolean" and not isinstance(value, bool):
        raise ValueError("boolean answer must be true/false")
    if typ in {"string", "date"} and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{typ} answer must be a nonempty string")
    if typ == "date" and not re.fullmatch(r"\d{4}-\d{2}(?:-\d{2})?", value):
        raise ValueError("Date answer must be YYYY-MM or YYYY-MM-DD")
    if typ == "date" and parse_vn_date(value + "-01" if len(value) == 7 else value) is None:
        raise ValueError("Date answer is not a valid calendar date")
    if typ == "list" and not isinstance(value, list):
        raise ValueError("list answer must be an array")
    if typ == "table":
        if not isinstance(value, dict) or not isinstance(value.get("columns"), list) or not isinstance(value.get("rows"), list):
            raise ValueError("table answer requires columns and rows")
        if not value["columns"] or not all(isinstance(c, str) and c.strip() for c in value["columns"]):
            raise ValueError("Table columns must be nonempty strings")
        if not all(isinstance(row, list) and len(row) == len(value["columns"]) for row in value["rows"]):
            raise ValueError("Table row width does not match columns")
    return {"type": typ, "answer": value}


def format_sql(columns, rows, typ, precision=None):
    if typ == "unanswerable":
        return validate_answer({"type": typ})
    if typ in {"number", "percent", "boolean", "date", "string"}:
        if not rows or not rows[0] or rows[0][0] is None:
            raise ValueError("SQL returned an empty/null scalar")
        value = rows[0][0]
        if typ == "percent":
            value = round_half_up(value, 2)
        elif typ == "number" and precision is not None:
            value = round_half_up(value, precision)
        elif typ == "boolean":
            if value not in (0, 1, True, False):
                raise ValueError("Boolean SQL result must be 0/1")
            value = bool(value)
        elif typ == "date":
            if re.fullmatch(r"\d{4}-\d{2}", str(value)):
                value = str(value)
            elif re.fullmatch(r"\d{6}", str(value)):
                value = str(value)[:4] + "-" + str(value)[4:]
            else:
                value = (parse_vn_date(value) or "")[:10]
        elif typ == "string":
            value = str(value)
    elif typ == "list":
        value = list(rows[0]) if len(rows) == 1 and len(columns) > 1 else [r[0] for r in rows]
    elif typ == "table":
        value = {"columns": list(columns), "rows": [list(r) for r in rows]}
    else:
        raise ValueError(f"Unsupported type: {typ}")
    return validate_answer({"type": typ, "answer": value})


def _text(value):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFC", str(value)).casefold())


def _equal(value, gold, aliases=()):
    if isinstance(gold, bool):
        return isinstance(value, bool) and value == gold
    if isinstance(gold, (int, float)):
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isclose(value, gold, rel_tol=0, abs_tol=1e-6)
    if isinstance(gold, str):
        return isinstance(value, str) and any(_text(value) == _text(x) for x in [gold, *aliases] if isinstance(x, str))
    if isinstance(gold, list):
        return isinstance(value, list) and len(value) == len(gold) and all(
            _equal(v, g, aliases[i] if i < len(aliases) and isinstance(aliases[i], list) else []) for i, (v, g) in enumerate(zip(value, gold)))
    return value == gold


def exact_match(prediction, gold):
    try:
        prediction = validate_answer(prediction)
    except (ValueError, TypeError):
        return False
    if prediction["type"] != gold["type"]:
        return False
    if gold["type"] == "unanswerable":
        return True
    if gold["type"] == "table":
        got, target = prediction["answer"], gold["answer"]
        if len(got["columns"]) != len(target["columns"]) or len(got["rows"]) != len(target["rows"]):
            return False
        indexes = []
        for index, col in enumerate(target["columns"]):
            indexes.append(next((j for j, c in enumerate(got["columns"]) if _text(c) == _text(col)), index))
        remaining = list(range(len(got["rows"])))
        for i, row in enumerate(target["rows"]):
            aliases = gold.get("alias", [])
            found = next((j for j in remaining if all(_equal(got["rows"][j][indexes[k]], v,
                         aliases[i] if k == 0 and i < len(aliases) else []) for k, v in enumerate(row))), None)
            if found is None:
                return False
            remaining.remove(found)
        return True
    return _equal(prediction["answer"], gold["answer"], gold.get("alias", []))
