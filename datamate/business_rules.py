"""Reusable primitives implementing the original TRAIN rulebook's exceptions."""
from __future__ import annotations

import calendar
import datetime as dt
from decimal import Decimal
from .parsers import round_half_up,vn_norm


def revenue_order(status,returned_quantity=0):
    status=vn_norm(status)
    return status not in {'cancelled','canceled','huy','da huy','returned','tra hang','da tra hang'} and returned_quantity<=0


def outstanding_debt(total,paid,status,method,channel=''):
    if vn_norm(status) in {'cancelled','canceled','huy','da huy'} or vn_norm(method)=='cod' or vn_norm(channel) in {'marketplace','san tmdt'}:
        return 0
    return max(0,total-paid)


def debt_age(order_date,as_of):
    return (dt.date.fromisoformat(as_of)-dt.date.fromisoformat(order_date)).days


def debt_collection(order_date,payment_date,amount,period_start,period_end,method,status):
    return amount if vn_norm(method) in {'debt','ghi no'} and vn_norm(status) not in {'cancelled','huy'} and order_date<payment_date and period_start<=payment_date<=period_end else 0


def previous_month_to_date(as_of):
    day=dt.date.fromisoformat(as_of)
    previous=day.replace(day=1)-dt.timedelta(days=1)
    return previous.replace(day=1),previous.replace(day=min(day.day,previous.day))


def week_period(as_of,previous=False):
    day=dt.date.fromisoformat(as_of);monday=day-dt.timedelta(days=day.weekday())
    return (monday-dt.timedelta(days=7),monday-dt.timedelta(days=1)) if previous else (monday,day)


def implicit_period_year(as_of,month,quarter=False):
    day=dt.date.fromisoformat(as_of)
    start=(month-1)*3+1 if quarter else month
    return day.year if start<=day.month else day.year-1


def tet_period(calendar_rows,year):
    starts=[r['date'] for r in calendar_rows if int(r['lunar_day'])==23 and int(r['lunar_month'])==12 and int(r['lunar_year'])==year-1]
    ends=[r['date'] for r in calendar_rows if int(r['lunar_day'])==10 and int(r['lunar_month'])==1 and int(r['lunar_year'])==year]
    if len(starts)!=1 or len(ends)!=1:raise ValueError('Unique official calendar anchors required')
    start,end=dt.date.fromisoformat(starts[0]),dt.date.fromisoformat(ends[0]);n=(end-start).days+1
    return (start,end),(start-dt.timedelta(days=n),start-dt.timedelta(days=1))


def shift(hour):
    return 'morning' if 6<=hour<14 else 'afternoon' if 14<=hour<22 else None


def percentage_change(current,previous):
    if previous==0:raise ValueError('Undefined percentage with zero denominator')
    return round_half_up((Decimal(str(current))-Decimal(str(previous)))*100/Decimal(str(previous)),2)


def weighted_price(lines):
    quantity=sum(Decimal(str(q)) for q,p in lines)
    if quantity==0:raise ValueError('No purchase quantity')
    return sum(Decimal(str(q))*Decimal(str(p)) for q,p in lines)/quantity


def large_unit_stock(quantity,factor):
    if factor<=0 or quantity<0:raise ValueError('Positive factor and nonnegative stock required')
    return [int(quantity//factor),quantity%factor]


def expiry_inclusive(expiry,as_of,n,remaining):
    day=dt.date.fromisoformat(as_of)
    return remaining>0 and day<=dt.date.fromisoformat(expiry)<=day+dt.timedelta(days=n)


def deduplicate_order_lines(rows,order_key):
    if not order_key:return list(rows)
    seen=set();result=[]
    for row in rows:
        key=tuple(sorted(row.items()))
        if key not in seen:result.append(row);seen.add(key)
    return result
