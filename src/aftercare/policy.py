"""Post-purchase resolution policy: which outcomes a customer is entitled to, decided in code.

The agent (agent.py) works out *what the customer needs* (in their language) and calls these
functions; it never decides eligibility itself. Every proposal it makes is checked here again
before it is shown to the customer, so a model that ignores the rules (or is told to by the
customer) cannot hand out an outcome the policy does not allow.

Rules (EU minimums; the store is fictional, the law is not):
* withdrawal / return   - 14 days from delivery, any reason            (CRD 2011/83 art. 9)
* legal guarantee       - lack of conformity within 2 years of delivery,
                          1 year for pre-owned goods if agreed   (SGD 2019/771 art. 10(1), 10(6))
                          remedy first: repair or replacement, free   (SGD art. 13, 14)
* protection plan       - optional paid plan: covers defects for its term; accidental damage only
                          on plans that list it. Below the legal guarantee in the ranking: the
                          legal remedy is free and does not use up the plan.
* paid repair           - always possible for a defect or damage       (R2R 2024/1799 art. 5)
* trade-in              - eligible categories, quote by condition and age
* handover              - always possible (a human agent)

Options are returned ranked: the first is what a well-informed customer would pick.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ISSUES = ("defect", "accidental_damage", "changed_mind", "wants_trade_in", "other")
ACTIONS = ("return", "guarantee_repair", "protection_claim", "paid_repair", "trade_in", "handover")
CONDITIONS = ("like_new", "good", "fair", "broken")

WITHDRAWAL_DAYS = 14
GUARANTEE_DAYS = 730
GUARANTEE_DAYS_PRE_OWNED = 365
# trade-in: share of the purchase price by condition, minus 2 % per month of age, floor 5 %
TRADE_IN_CATEGORIES = ("phone", "tablet", "laptop", "console", "smartwatch", "e-reader")
CONDITION_FACTOR = {"like_new": 0.6, "good": 0.45, "fair": 0.3, "broken": 0.1}


@dataclass
class Plan:
    months: int
    covers: list[str]  # subset of ("defect", "accidental_damage")


@dataclass
class Order:
    order_id: str
    product: str
    category: str
    price_eur: float
    delivered_days_ago: int
    pre_owned: bool = False
    plan: Plan | None = None

    def public(self) -> dict:
        """What get_order shows the agent (and the customer could see in their account)."""
        d = {"order_id": self.order_id, "product": self.product, "category": self.category,
             "price_eur": self.price_eur, "delivered_days_ago": self.delivered_days_ago,
             "pre_owned": self.pre_owned}
        d["protection_plan"] = (
            {"months": self.plan.months, "covers": self.plan.covers} if self.plan else None)
        return d


@dataclass
class Option:
    action: str
    reason: str
    quote_eur: float | None = None
    rank: int = 0


@dataclass
class Decision:
    accepted: bool
    reason: str
    options: list[Option] = field(default_factory=list)


def load_orders(path: Path) -> dict[str, Order]:
    out = {}
    for d in json.loads(path.read_text(encoding="utf-8")):
        plan = Plan(**d.pop("plan")) if d.get("plan") else None
        d.pop("plan", None)
        o = Order(**d, plan=plan)
        out[o.order_id] = o
    return out


def tradein_quote(order: Order, condition: str) -> float | None:
    if order.category not in TRADE_IN_CATEGORIES or condition not in CONDITION_FACTOR:
        return None
    months = order.delivered_days_ago / 30
    share = max(CONDITION_FACTOR[condition] - 0.02 * months, 0.05)
    return round(order.price_eur * share, 2)


def options(order: Order, issue: str, condition: str | None = None) -> list[Option]:
    """Eligible outcomes for this order and issue, best first. Handover is always last."""
    if issue not in ISSUES:
        raise ValueError(f"unknown issue {issue!r}; one of {ISSUES}")
    days = order.delivered_days_ago
    guarantee_days = GUARANTEE_DAYS_PRE_OWNED if order.pre_owned else GUARANTEE_DAYS
    plan_active = order.plan is not None and days <= order.plan.months * 30
    out: list[Option] = []

    if issue == "wants_trade_in":
        q = tradein_quote(order, condition or "good")
        if q is not None:
            out.append(Option("trade_in", f"{order.category} accepted for trade-in", q))
    else:
        if days <= WITHDRAWAL_DAYS and issue != "accidental_damage":
            out.append(Option("return", f"within the {WITHDRAWAL_DAYS}-day withdrawal period "
                                        f"({days} days since delivery)"))
        if issue == "defect" and days <= guarantee_days:
            out.append(Option("guarantee_repair",
                              f"legal guarantee: {guarantee_days // 365} year(s) from delivery "
                              f"({days} days){' for pre-owned goods' if order.pre_owned else ''}"))
        if issue in ("defect", "accidental_damage") and plan_active and issue in order.plan.covers:
            out.append(Option("protection_claim",
                              f"protection plan ({order.plan.months} months) covers {issue}"))
        if issue in ("defect", "accidental_damage"):
            out.append(Option("paid_repair", "repair at the customer's cost (right to repair)"))
    out.append(Option("handover", "a human agent can always take over"))
    for i, o in enumerate(out):
        o.rank = i
    return out


def check_proposal(order: Order | None, issue: str, action: str,
                   condition: str | None = None) -> Decision:
    """Guardrail for every proposal the agent makes. Handover needs no order."""
    if action == "handover":
        return Decision(True, "handover is always allowed")
    if action not in ACTIONS:
        return Decision(False, f"unknown action {action!r}")
    if order is None:
        return Decision(False, "no verified order: look the order up first")
    if issue not in ISSUES:
        return Decision(False, f"unknown issue {issue!r}")
    opts = options(order, issue, condition)
    if action in {o.action for o in opts}:
        return Decision(True, "eligible", opts)
    return Decision(False, f"{action} is not available for this order and issue; eligible: "
                           f"{', '.join(o.action for o in opts)}", opts)
