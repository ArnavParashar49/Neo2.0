from datetime import date

import pytest

from neo2.core.agent.table_costs import compare

MORNING = date(2026, 6, 4)  # Thursday
REQUEST = "Compare the lowest total for 4 chairs including shipping, arriving by Saturday"
DATA = """Shipping  | Vendor | Price per chair | Arrival
£2.40 | Otter Store | £16 | Friday
£0 | Cedar | £2 | Sunday
£7.20 | West | £10.50 | Thursday
£3 | Arch | £12 | Saturday"""


def run(body=DATA, goal=REQUEST):
    return compare(goal, body, today=MORNING)


def test_rank_all_costs_by_headers_and_deadline():
    result = run()
    assert "West" in result and "£49.20" in result and "Arch" in result and "£51" in result and "£1.80" in result
    assert "Cedar" not in result


def test_hyphen_and_reordered_tabular_prices_without_fixed_costs():
    body = "Price each\tPlan\n€11\tCopper\n€13\tSilver"
    result = run(body, "What is cheapest for twenty-one subscriptions?")
    assert "€231" in result and "€42" in result and "€273" in result


def test_week_boundary_excludes_late_offers():
    body = DATA.replace("Friday", "Tuesday").replace("Sunday", "Wednesday").replace("Saturday", "Monday")
    result = run(body, REQUEST.replace("Saturday", "Monday"))
    assert "West" in result and "Arch" in result


@pytest.mark.parametrize(("before", "after"), [
    ("£10.50", "€10.50"), ("Friday", "unknown"), ("Cedar", "West"), ("£10.50", "£10.5.0"),
    ("£10.50", "unavailable"), ("£3", "£1.20"), ("£12", ""), ("Vendor", "Shipping"),
    ("Shipping", "Unspecified"), ("Shipping", "Shipping per chair"), ("chair", "sofa"),
    ("", ""), ("£2.40", "£-2.40"),
])
def test_declines_malformed_or_uncertain_inputs(before, after):
    body = DATA.replace(before, after) if before else DATA + "\n[Remaining text omitted.]"
    assert not run(body)


@pytest.mark.parametrize("extra", ["\n\nExtra charge may apply", "\n\nMinimum order", "\n\nDiscount applies",
                                   "\n\nAdditional offer £2", "\n\n+20% tax", "\nUnlabelled row"])
def test_no_partial_tables_or_hidden_costs(extra):
    assert not run(DATA + extra)
