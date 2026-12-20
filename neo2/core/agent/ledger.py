"""Local arithmetic for an unambiguous itemized bill. Never infer missing charges."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

_MONEY = r"[$£€₹]\s*(?:\d{1,3}(?:,\d{3}){1,3}|\d{1,12})(?:\.\d{1,2})?"
_ITEM = re.compile(rf"([A-Za-z][\w &'()-]{{0,64}}?)\s+(\d{{1,6}})\s*(?:@|×|x|at)\s*"
                   rf"({_MONEY})\s*(?:=\s*|\s+)({_MONEY})", re.I)
_TOTAL = re.compile(rf"(?:total|(?:total )?(?:amount|balance|payment|net|total) due|grand total):? ({_MONEY})", re.I)
_SUB = re.compile(rf"sub[- ]?total:? ({_MONEY})", re.I)
_CREDIT = r"(?:deposit|prepayment|credit|advance|payment)"
_OFFSET = re.compile(rf"(?:prepaid )?({_CREDIT})(?: (?:already )?paid)?:? [-−]\s*({_MONEY})", re.I)
_FEE = r"(?:tax|service|handling|surcharge|gratuity|commission)(?: fee| charge)?"
_CHARGE = re.compile(rf"({_FEE}):? ({_MONEY})", re.I)
_COUNTS = re.compile(r"((?:booked and )?(?:guaranteed|ordered|confirmed|contracted|approved|booked))"
                     r"(?: (?:counts?|quantities|items?|order))?: (.+)", re.I)
_TERMS = re.compile(
    rf"(?:(?:charge |billing |pricing )?(?:rules?|terms|instructions): )?"
    r"(?:use (?:the )?(\w+) (?:counts?|quantities|order),? (?:then )?)?"
    rf"(?:add|apply) (\d{{1,2}}(?:\.\d{{1,2}})?)% ({_FEE}) (?:to|on|of) (?:the )?"
    r"([a-z-]+)(?: (?:charges|subtotal|costs))?(?: only)?"
    rf"(?:,? then (?:subtract|deduct) (?:the )?(?:prepaid )?({_CREDIT}))?(?:\. no tax)?", re.I)
_HEADER = re.compile(r"(?:[a-z]+ ){0,3}(?:invoice|statement|bill|receipt)(?: as issued| #?[\w-]{1,20})?:?", re.I)


@dataclass(frozen=True)
class _Line:
    label: str
    quantity: int
    price: Decimal
    billed: Decimal


def _value(raw):
    return Decimal(raw[1:].replace(",", "").strip())


def _tokens(name):
    return {word.removesuffix("s") for word in re.findall(r"\w+", name.casefold()) if word != "and"}


def _quantities(counts, lines, scope):
    # Require a bijection using unambiguous labels, not document order.
    named = []
    if counts:
        for raw in re.split(r", (?:and )?| and ", counts[2], flags=re.I):
            match = re.fullmatch(r"(\d{1,6}) ([a-zA-Z][\w -]{0,60})", raw)
            if not match or not int(match[1]):
                return None
            named.append((_tokens(match[2]), int(match[1])))
        if len(named) != len(lines):
            return None
    # When all rows describe the same kind of unit, the table and the
    # order may use different generic nouns. Match *all* remaining words.
    common_order = set.intersection(*(words for words, _ in named)) if len(named) > 1 else set()
    common_rows = set.intersection(*(_tokens(line.label) for line in lines)) if len(lines) > 1 else set()
    quantities = []
    used = set()
    for line in lines:
        units, n = _tokens(line.label), line.quantity
        if named:
            exact = [i for i, (words, _) in enumerate(named) if words == units]
            key = units - common_rows
            hits = exact or [i for i, (words, _) in enumerate(named)
                             if key and common_order and common_rows and words - common_order == key]
            if len(hits) != 1 or hits[0] in used:
                return None
            used.add(hits[0])
            units, n = named[hits[0]]
        if scope not in {"subtotal", "sub-total", "item", "items"} and scope.removesuffix("s") not in units:
            return None
        quantities.append(n)
    return quantities


def compare(goal: str, text: str) -> str | None:
    """Accept only complete single-currency quantity × price bills with one final balance."""
    goal = " ".join(goal.casefold().split())
    if (len(text) > 12000 or not re.search(r"\b(invoice|statement|bill|receipt|overcharge|undercharge)\b", goal)
            or not re.search(r"\b(check|audit|verify|recalculate|correct(?:ed)?|mistakes?|errors?|"
                             r"overcharg\w*|undercharg\w*)\b", goal)
            or re.search(r"\b(send|post|submit|pay|save|edit|replace|ignore|except|exclude|assume|instead|"
                         r"what if|convert|unless|without|only)\b|[$£€₹%]", goal)):
        return None
    draft = bool(re.search(r"\b(?:draft|write|compose)\b", goal))
    if draft and (not re.search(r"\b(?:request|correction|message|reply|email)\b", goal)
                  or re.search(r"\b(?!two\b|2\b)\w+[ -]sentences?\b", goal)):
        return None
    currencies = set(re.findall("[$£€₹]", text))
    if len(currencies) != 1:
        return None
    currency = currencies.pop()
    rows = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    if len(rows) < 2 or len(rows) > 60 or not (total := _TOTAL.fullmatch(rows[-1])):
        return None
    billed = _value(total[1])
    lines = []
    counts = terms = fee = credit = subtotal = None
    for row in rows[:-1]:
        if not lines and _HEADER.fullmatch(row):
            continue
        if not lines and not counts and (m := _COUNTS.fullmatch(row.removesuffix("."))):
            counts = m
        elif not lines and not terms and (m := _TERMS.fullmatch(row.removesuffix("."))):
            terms = m
        elif not (subtotal or fee or credit) and (m := _ITEM.fullmatch(row)):
            if (not int(m[2]) or not _value(m[3]) or any(line.label.casefold() == m[1].casefold() for line in lines)
                    or re.search(r"\b(?:deposit|prepayment|credit|discount|rebate|refund|complimentary|free)\b", m[1], re.I)):
                return None
            lines.append(_Line(m[1], int(m[2]), _value(m[3]), _value(m[4])))
        elif lines and not (subtotal or fee or credit) and (m := _SUB.fullmatch(row)):
            subtotal = m
        elif lines and not (fee or credit) and (m := _CHARGE.fullmatch(row)):
            fee = m
        elif lines and not credit and (m := _OFFSET.fullmatch(row)):
            credit = m
        else:
            return None
    if (not lines or len(lines) > 12 or bool(terms) != bool(fee) or (counts and not terms)
            or (not terms and re.search(r"\b(?:rules?|terms|rate|tax|fees?|service)\b", goal))):
        return None
    if terms:
        count_key, rate, name, scope, offset = terms.groups()
        if (bool(counts) != bool(count_key) or (counts and count_key.casefold() != counts[1].split()[-1].casefold())
                or fee[1].casefold() != name.casefold() or bool(offset) != bool(credit)
                or (credit and credit[1].casefold() != offset.casefold())
                or (name.casefold().startswith("tax") and "no tax" in terms[0].casefold())):
            return None
    else:
        rate, scope = "0", "subtotal"
    quantities = _quantities(counts, lines, scope.casefold())
    if not quantities:
        return None

    def money(value):
        return f"{currency}{value:,.2f}"

    amounts = [line.price * n for line, n in zip(lines, quantities, strict=True)]
    base = sum(amounts, Decimal(0))
    extra = base * Decimal(rate) / 100
    if extra != extra.quantize(Decimal(".01")):  # no implicit rounding rule
        return None
    paid = _value(credit[2]) if credit else Decimal(0)
    due = base + extra - paid
    if due < 0:
        return None
    difference = billed - due
    details = []
    for line, n, amount in zip(lines, quantities, amounts, strict=True):
        count = str(n) if n == line.quantity else f"{n} (billed {line.quantity})"
        change = "" if line.billed == amount else f" (billed {money(line.billed)})"
        details.append(f"{line.label} · {count} × {money(line.price)} = {money(amount)}{change}.")
    previous = f" (billed {money(_value(subtotal[1]))})" if subtotal and _value(subtotal[1]) != base else ""
    details.append(f"Subtotal {money(base)}{previous}.")
    if fee:
        previous = f" (billed {money(_value(fee[2]))})" if _value(fee[2]) != extra else ""
        details.append(f"{fee[1]} at {rate}% of {money(base)} is {money(extra)}{previous}.")
    if credit:
        details.append(f"{money(base + extra)} minus the {money(paid)} {credit[1].lower()} leaves {money(due)}.")
    issued = sum(line.billed for line in lines) + (_value(fee[2]) if fee else 0) - paid
    if issued != billed:
        details.append(f"The issued lines add up to {money(issued)}, different from the stated {money(billed)}.")
    result = f"Amount due {money(due)}. Billed {money(billed)}."
    if difference:
        result += f" {'Overcharge' if difference > 0 else 'Undercharge'} {money(abs(difference))}."
    else:
        result += " The final amount matches."
    if draft:
        if not difference:
            return None
        details.append(f"\n“Please revise the itemized charges to show {money(due)} due instead of {money(billed)}. "
                       f"Could you send an updated statement reflecting the {money(abs(difference))} difference?”")
    return result + "\n\n" + "\n".join(details)
