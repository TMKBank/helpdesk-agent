"""Look up orders and inventory in the store's sample data."""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


def _lookup(filename: str, code: str) -> dict[str, str | int]:
    with (DATA_DIR / filename).open(encoding="utf-8") as data_file:
        records = json.load(data_file)
    return records.get(code.strip().upper(), {"error": "not_found"})


def track_order(order_id: str) -> dict[str, str | int]:
    return _lookup("orders.json", order_id)


def check_stock(product_id: str) -> dict[str, str | int]:
    return _lookup("inventory.json", product_id)
