"""Validated structure of a customer request extracted by the LLM."""

from typing import Literal

from pydantic import BaseModel

Intent = Literal[
    "track_order",
    "check_stock",
    "return_policy",
    "shipping_fee",
    "human_support",
    "unknown",
]


class CustomerRequest(BaseModel):
    intent: Intent
    order_id: str | None = None
    phone: str | None = None
    product_id: str | None = None
