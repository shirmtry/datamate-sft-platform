"""Deterministic context compaction without dropping business rules or columns."""
import json
import re
import csv
import datetime as dt

CONTEXT_POLICY = "complete-rules-compact-schema-v1"
SYSTEM = """Write only executable Python, without markdown. Assign result={'type':TYPE,'answer':VALUE} (unanswerable uses reason). Compute from read-only SQLite con; never guess constants. Available: sql_answer(sql,type,precision=None), con.execute, pd.read_sql_query, pd, np, math, re, json, datetime, parse_vnd, parse_vn_date, round_half_up, vn_norm, as_of_date, question. SQL UDF vn_ymd(date) returns YYYYMMDD, vn_ym(date) returns YYYYMM, vn_norm(x) removes accents/case. Stored dates are dd/mm/yyyy, not ISO; use vn_ymd for comparisons. Money is normalized numeric. Types: number,percent,date,string,boolean,list,table,unanswerable. All business rules below are authoritative; questions can override defaults. No filesystem, network or process access."""


def plain_markdown(text):
    lines = []
    for line in text.splitlines():
        if re.fullmatch(r"\s*\|?\s*[-:]+\s*(?:\|\s*[-:]+\s*)+\|?\s*", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = line.replace("**", "").replace("`", "")
        if line.lstrip().startswith("|"):
            line = " : ".join(x.strip() for x in line.strip().strip("|").split("|"))
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


def complete_schema(schema):
    """Keep README rules, every table name, every column; omit data samples."""
    prefix, marker, body = schema.partition("SQL SCHEMA (normalized identifiers; samples are not full tables):")
    if not marker:
        return plain_markdown(schema)
    prefix = re.sub(r"(?m)^SHEETS AND SOURCE MAPPING:.*$", "", prefix)
    # Filename inventory is duplicated by README. Preserve all README text.
    readme = prefix.find("# ")
    prefix = prefix[readme:] if readme >= 0 else prefix
    # Drop repeated file inventories while keeping every descriptive/rule line.
    prefix = re.sub(r"(?ms)^## File\s*\n.*?(?=^## |\Z)", "", prefix)
    seen = set()
    readme = []
    for line in plain_markdown(prefix).splitlines():
        if line.startswith("- ") and ":" in line:
            left,right = line[2:].split(":",1)
            from .parsers import vn_norm
            left_norm,right_norm = vn_norm(left),vn_norm(right.strip())
            # Omit only definitions repeating exactly the column label.
            if left_norm == right_norm:
                continue
            line=left+"="+right.strip()
        line=re.sub(r'^Cột trong [\"\']?(.+?)[\"\']?$',r'FILE \1:',line)
        if line in seen and line.startswith("- "):
            continue
        seen.add(line)
        readme.append(line)
    lines = ["\n".join(readme), "SQL TABLES AND COLUMNS (all tables; SQLite names are exact):"]
    for line in body.splitlines():
        if line.startswith("TABLES "):
            names = re.findall(r'"([^"]+)"', line)
            matches = [re.fullmatch(r"(.+?)(\d{2}_20\d{2})", name) for name in names]
            if len(names)>2 and all(matches) and len({m[1] for m in matches})==1:
                lines.append("TABLE NAME = " + matches[0][1] + " + SUFFIX; SUFFIXES " + ",".join(m[2] for m in matches))
            else:
                lines.append(line)
        elif line.startswith("COLUMNS "):
            columns = json.loads(line[len("COLUMNS "):])
            lines.append("COLUMNS " + ",".join(columns))
    return "\n".join(lines)


def complete_messages(q, split_root, schema_text, rulebook):
    day=dt.date.fromisoformat(q['as_of_date'])
    monday=day-dt.timedelta(days=day.weekday())
    previous=day.replace(day=1)-dt.timedelta(days=1)
    anchors=f"today={day};yesterday={day-dt.timedelta(days=1)};week_start={monday};previous_week={monday-dt.timedelta(days=7)}..{monday-dt.timedelta(days=1)};previous_month_to_date={previous.replace(day=1)}..{previous.replace(day=min(day.day,previous.day))}"
    content = (f"business_id={q['business_id']}\nas_of_date={q['as_of_date']}\n"
               + anchors + "\n" + complete_schema(schema_text) + "\n"
               + compact_calendar(split_root / "calendar.csv",day) + "\n"
               + "ORIGINAL RULEBOOK (all rules; redundant format examples omitted):\n" + compact_rules(rulebook) + "\nQUESTION: " + q["question"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def compact_calendar(path,day):
    rows=[]
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            if r['date'][:4] in {str(day.year),str(day.year-1)} and (r.get('lunar_month'),r.get('lunar_day')) in {('12','23'),('1','10')}:
                rows.append(r['date']+'='+r['lunar_day']+'/'+r['lunar_month']+'/'+r['lunar_year'])
    return 'Complete lunar calendar and holidays in SQLite calendar; Tet anchors Gregorian=lunar: '+','.join(rows)


def compact_rules(rulebook):
    lines = []
    for line in rulebook.splitlines():
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if line.startswith("| type |"):
            continue
        if line.startswith("|") and cells[0] in {"number","percent","date","boolean","string","list","table","unanswerable"} and len(cells)>=3:
            # Retain the authoritative format; only correct/incorrect examples go.
            line = cells[0] + " : " + cells[1]
        lines.append(line)
    return plain_markdown("\n".join(lines))
