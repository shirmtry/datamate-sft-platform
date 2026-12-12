from __future__ import annotations

import datetime as dt
import math
import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP


def vn_norm(value):
    text = unicodedata.normalize("NFD", ("" if value is None else str(value)).lower().replace("đ", "d"))
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


def _decimal(text):
    text = re.sub(r"[\s\u00a0\u202f]", "", text)
    if "," in text and "." in text:
        mark = "," if text.rfind(",") > text.rfind(".") else "."
        pos = text.rfind(mark)
        text = re.sub(r"[.,]", "", text[:pos]) + "." + text[pos + 1:]
    elif "," in text or "." in text:
        mark = "," if "," in text else "."
        pieces = text.split(mark)
        if len(pieces) > 2 or (len(pieces[-1]) == 3 and pieces[0].lstrip("+-") != "0"):
            text = "".join(pieces)
        else:
            text = text.replace(mark, ".")
    return Decimal(text)


def parse_vnd(value):
    """Parse Vietnamese money AND quantities. Invalid/missing cells stay missing."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        return float(value) if math.isfinite(float(value)) else None
    text = unicodedata.normalize("NFC", str(value)).strip().lower().replace("−", "-")
    if text in {"", "-", "--", "n/a", "na", "nan", "null", "none"} or text.startswith("#"):
        return None
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    text = re.sub(r"\s*(?:vnd|vnđ|đồng|dong|đ|₫|%)\s*$", "", text).strip()
    try:
        mixed = re.fullmatch(r"([+-]?\d+)\s*(?:tr|triệu|trieu)\s*(\d{1,3})", text)
        if mixed:
            sign = -1 if mixed[1].startswith("-") else 1
            number = sign * (abs(int(mixed[1])) * 1_000_000 + int(mixed[2]) * 1_000)
        else:
            suffix = re.fullmatch(r"([+-]?[\d.,\s\u00a0\u202f]+)\s*(k|nghìn|nghin|ngàn|ngan|tr|triệu|trieu|tỷ|ty)?", text)
            if suffix:
                multiplier = {"k": 1000, "nghìn": 1000, "nghin": 1000, "ngàn": 1000, "ngan": 1000,
                              "tr": 1_000_000, "triệu": 1_000_000, "trieu": 1_000_000,
                              "tỷ": 1_000_000_000, "ty": 1_000_000_000}.get(suffix[2], 1)
                number = _decimal(suffix[1]) * multiplier
            else:
                quantity = re.fullmatch(r"([+-]?[\d.,]+)\s+[^\d\W][\w\s]*", text, re.UNICODE)
                if not quantity:
                    return None
                number = _decimal(quantity[1])
        number = float(number)
        if negative:
            number = -abs(number)
        return number if math.isfinite(number) else None
    except (ValueError, ArithmeticError):
        return None


def parse_vn_date(value, default_year=None, allow_serial=True):
    """Return ISO date/time, including Vietnamese dates, Excel serials, sheet year."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ", timespec="seconds") if value.time() != dt.time() else value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, (int, float)):
        if allow_serial and math.isfinite(value) and 20_000 < value < 80_000:
            return parse_vn_date(dt.datetime(1899, 12, 30) + dt.timedelta(days=float(value)))
        return None
    text = vn_norm(value).strip().rstrip(".")
    if not text or text in {"nat", "nan", "none"}:
        return None
    text = re.sub(r"^(?:ngay)\s+", "", text)
    text = re.sub(r"\s*(?:thang|thg)\s*", "/", text)
    text = re.sub(r"\s*(?:nam)\s*", "/", text)
    text = re.sub(r"(/\d{1,2})\s+(20\d{2})", r"\1/\2", text)
    try:
        if re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", text):
            match = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:[ t](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?)?", text)
            if not match:
                return None
            return parse_vn_date(dt.datetime(int(match[1]), int(match[2]), int(match[3]), int(match[4] or 0), int(match[5] or 0), int(match[6] or 0)))
        match = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?(?:[ t](\d{1,2}):(\d{2})(?::(\d{2}))?)?", text)
        if not match:
            return None
        day, month = int(match[1]), int(match[2])
        year = int(match[3]) if match[3] else default_year
        if year is None:
            return None
        if year < 100:
            year += 2000
        return parse_vn_date(dt.datetime(year, month, day, int(match[4] or 0), int(match[5] or 0), int(match[6] or 0)))
    except (ValueError, OverflowError):
        return None


def round_half_up(value, digits=0):
    number = Decimal(str(value)).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP)
    return int(number) if digits == 0 else float(number)


parse_num = parse_vnd
parse_date_cell = parse_vn_date
