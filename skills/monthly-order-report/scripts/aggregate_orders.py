"""Helper script for monthly-order-report skill: summarizes catalog.csv inside /workspace."""
import csv
import json
from collections import defaultdict
from pathlib import Path


def summarize_catalog(csv_path: str = "catalog.csv") -> dict[str, object]:
    totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {"sku_count": 0, "zero_stock_skus": 0, "inventory_value_inr": 0.0}
    )
    with Path(csv_path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = str(row.get("category") or "Uncategorized")
            price = float(row.get("unit_price") or row.get("price") or 0.0)
            stock = int(float(row.get("stock_qty") or row.get("stock") or 0))
            totals[cat]["sku_count"] += 1
            if stock <= 0:
                totals[cat]["zero_stock_skus"] += 1
            totals[cat]["inventory_value_inr"] = round(
                totals[cat]["inventory_value_inr"] + price * stock, 2
            )
    return {"ok": True, "categories": dict(sorted(totals.items()))}


if __name__ == "__main__":
    print(json.dumps(summarize_catalog(), indent=2))