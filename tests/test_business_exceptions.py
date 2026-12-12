import datetime as dt
from decimal import Decimal
import pytest

from datamate.business_rules import (debt_age,debt_collection,deduplicate_order_lines,expiry_inclusive,implicit_period_year,large_unit_stock,outstanding_debt,percentage_change,previous_month_to_date,revenue_order,shift,tet_period,week_period,weighted_price)
from datamate.answers import exact_match,format_sql
from datamate.parsers import round_half_up


@pytest.mark.parametrize('status,returned,expected',[('completed',0,True),('shipping',0,True),('returned',1,False),('completed',.1,False),('cancelled',0,False)])
def test_entire_partial_return_excluded_and_shipping_retained(status,returned,expected):assert revenue_order(status,returned)==expected

@pytest.mark.parametrize('status,method,channel,expected',[('returned','debt','shop',70),('completed','cod','shop',0),('completed','debt','marketplace',0),('cancelled','debt','shop',0),('completed','debt','shop',70)])
def test_returned_debt_remains_cod_marketplace_cancelled_excluded(status,method,channel,expected):assert outstanding_debt(100,30,status,method,channel)==expected


def test_overpayment_never_negative_debt_and_today_age_zero():
    assert outstanding_debt(100,120,'completed','debt')==0
    assert debt_age('2025-02-03','2025-02-03')==0
    assert debt_age('2025-02-02','2025-02-03')==1


def test_collection_after_purchase_only_and_returned_included():
    assert debt_collection('2025-01-01','2025-02-02',30,'2025-02-01','2025-02-28','debt','returned')==30
    assert debt_collection('2025-02-02','2025-02-02',30,'2025-02-01','2025-02-28','debt','completed')==0


def test_month_comparison_caps_at_previous_last_day():
    assert previous_month_to_date('2024-03-31')==(dt.date(2024,2,1),dt.date(2024,2,29))
    assert previous_month_to_date('2025-01-15')==(dt.date(2024,12,1),dt.date(2024,12,15))


def test_week_monday_to_today_and_full_previous_week():
    assert week_period('2025-02-05')==(dt.date(2025,2,3),dt.date(2025,2,5))
    assert week_period('2025-02-05',True)==(dt.date(2025,1,27),dt.date(2025,2,2))


def test_implicit_month_and_quarter_roll_back_future_period():
    assert implicit_period_year('2025-02-05',3)==2024
    assert implicit_period_year('2025-02-05',1,True)==2025
    assert implicit_period_year('2025-02-05',2,True)==2024


def test_tet_uses_official_calendar_and_equal_previous_window():
    rows=[{'date':'2025-01-22','lunar_day':23,'lunar_month':12,'lunar_year':2024},{'date':'2025-02-07','lunar_day':10,'lunar_month':1,'lunar_year':2025}]
    actual,previous=tet_period(rows,2025)
    assert actual==(dt.date(2025,1,22),dt.date(2025,2,7))
    assert previous==(dt.date(2025,1,5),dt.date(2025,1,21))


@pytest.mark.parametrize('hour,expected',[(5,None),(6,'morning'),(13,'morning'),(14,'afternoon'),(21,'afternoon'),(22,None)])
def test_shift_boundaries(hour,expected):assert shift(hour)==expected


def test_negative_growth_and_half_up_money_and_percent():
    assert percentage_change(80,100)==-20
    assert round_half_up(Decimal('10.5'),0)==11
    assert round_half_up(Decimal('-10.5'),0)==-11
    assert format_sql(['growth'],[(Decimal('1.005'),)],'percent')['answer']==1.01


def test_weighted_import_price_and_base_unit_remainder():
    assert weighted_price([(1,100),(3,200)])==Decimal('175')
    assert large_unit_stock(29,12)==[2,5]
    assert large_unit_stock(24,12)==[2,0]


def test_expiry_includes_today_and_last_day_only_remaining_lots():
    assert expiry_inclusive('2025-02-01','2025-02-01',7,1)
    assert expiry_inclusive('2025-02-08','2025-02-01',7,1)
    assert not expiry_inclusive('2025-02-09','2025-02-01',7,1)
    assert not expiry_inclusive('2025-02-08','2025-02-01',7,0)


def test_duplicate_same_order_only_all_cells_equal():
    rows=[{'order':'a','amount':1},{'order':'a','amount':1},{'order':'b','amount':1}]
    assert len(deduplicate_order_lines(rows,'order'))==2
    assert len(deduplicate_order_lines(rows,None))==3


def test_table_order_independent_but_list_order_and_accents_strict():
    g={'type':'table','answer':{'columns':['name','value'],'rows':[['A',1],['B',2]]}}
    p={'type':'table','answer':{'columns':['value','name'],'rows':[[2,'B'],[1,'A']]}}
    assert exact_match(p,g)
    assert not exact_match({'type':'list','answer':['B','A']},{'type':'list','answer':['A','B']})
    assert not exact_match({'type':'string','answer':'dau'},{'type':'string','answer':'dâu'})
