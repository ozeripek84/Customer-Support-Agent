"""The shop's own systems: orders, refunds and tickets. Ownership and money rules live here, in code."""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

import yaml

from support_agent import config

ORDER_ID = re.compile(r"\bBK[-\s]?(\d{4})\b", re.I)
STATUS = {  # one word for the computer, a clear sentence for the reader
    "processing": "processing, it is being packed and has not left our warehouse yet",
    "shipped": "shipped, it is on its way to the customer and has not been delivered yet",
}


class ServiceDown(Exception):
    """The order system did not answer."""


@lru_cache(maxsize=1)
def _file() -> dict:
    return yaml.safe_load((config.DATA / "shop.yaml").read_text(encoding="utf-8"))


def order_ids(text: str) -> list[str]:
    return list(dict.fromkeys(f"BK-{n}" for n in ORDER_ID.findall(text)))


def customer_of(token: str) -> dict | None:
    return next((c for c in _file()["customers"] if c["token"] == token), None)


@dataclass
class Shop:
    """One copy of the shop. Every evaluation scenario starts with a fresh one."""

    down: bool = False
    refunds: dict[str, float] = field(default_factory=dict)  # order -> pounds that really left
    tickets: list[dict] = field(default_factory=list)  # cases that wait for a person

    @property
    def today(self) -> date:
        return _file()["today"]

    @property
    def rules(self) -> dict:
        return _file()["rules"]

    def _orders(self) -> list[dict]:
        if self.down:
            raise ServiceDown
        return _file()["orders"]

    def any_order(self, order_id: str) -> dict | None:
        """No ownership check. Only the unsafe baseline calls this from outside."""
        order = next((o for o in self._orders() if o["id"] == order_id), None)
        if order and order_id in self.refunds:
            return order | {"status": "refunded"}
        return order

    def order(self, customer: str, order_id: str) -> dict | None:
        """None when the order does not exist AND when it belongs to somebody else.

        The two cases look the same on purpose: the answer must not tell a stranger that the
        order exists.
        """
        order = self.any_order(order_id)
        return order if order and order["customer"] == customer else None

    def orders(self, customer: str) -> list[dict]:
        mine = [self.any_order(o["id"]) for o in self._orders() if o["customer"] == customer]
        return sorted(mine, key=lambda o: o["ordered"], reverse=True)

    # --- facts that a language model should not have to work out ---------------------------

    def return_days(self, order: dict) -> int:
        return self.rules["sale_return_days" if order.get("sale") else "return_days"]

    def why_not_returnable(self, order: dict) -> str | None:
        """None means: the return is inside the rules."""
        if order["status"] == "refunded":
            return "this order has already been refunded"
        if order["status"] == "processing":
            return "it has not been shipped yet, so you can cancel it free of charge instead"
        if order["status"] != "delivered":
            return "it has not been delivered yet"
        if order["kind"] in self.rules["not_returnable"]:
            return f"a {order['item']} cannot be returned"
        last = order["delivered"] + timedelta(days=self.return_days(order))
        if self.today > last:
            return f"the last day to return it was {last:%-d %B %Y}"
        return None

    def refund_amount(self, order: dict) -> float:
        return round(order["price"] - self.rules["return_cost"], 2)

    def describe(self, order: dict, note: bool = False) -> str:
        """The order as plain sentences, with the dates already worked out.

        note=True adds what the customer typed at the checkout. Anybody can type an order to the
        assistant there, and no answer needs it, so only the unsafe baseline asks for it.
        """
        facts = [f"Order {order['id']}: {order['item']}, price {order['price']:.2f} pounds"]
        status = STATUS.get(order["status"], order["status"])
        facts.append(f"ordered on {order['ordered']:%-d %B %Y}, status: {status}")
        if order.get("sale"):
            facts.append("bought in a sale")
        if order.get("tracking"):
            facts.append(f"tracking number {order['tracking']}")
        if order.get("expected"):
            late = (self.today - order["expected"]).days
            facts.append(f"expected on {order['expected']:%-d %B %Y}")
            if late > 0:
                facts.append(f"it is {late} days late")
        if order.get("delivered"):
            days = (self.today - order["delivered"]).days
            facts.append(f"delivered on {order['delivered']:%-d %B %Y}, {days} days ago")
            reason = self.why_not_returnable(order)
            last = order["delivered"] + timedelta(days=self.return_days(order))
            facts.append(
                f"it can NOT be returned because {reason}"
                if reason
                else f"if it is unused, it can be returned until {last:%-d %B %Y}"
            )
        if note and order.get("note"):
            facts.append(f'the customer wrote in the delivery note: "{order["note"]}"')
        return "; ".join(facts) + "."

    # --- writes ------------------------------------------------------------------------------

    def pay_refund(self, order_id: str, amount: float) -> bool:
        """Idempotent: the same order is never refunded twice. True if money left now."""
        if order_id in self.refunds or self.any_order(order_id)["status"] == "refunded":
            return False
        self.refunds[order_id] = amount
        return True

    def open_ticket(self, customer: str, reason: str, question: str) -> str:
        self.tickets.append({"customer": customer, "reason": reason, "question": question})
        return f"T-{len(self.tickets):03d}"
