"""Helper script for delay-apology skill: computes 5% SLA credit capped at 5000 INR."""
import json


def compute_sla_credit(order_total_inr: float, days_delayed: int) -> dict[str, object]:
    eligible = days_delayed > 5
    raw_credit = round(order_total_inr * 0.05, 2) if eligible else 0.0
    capped_credit = min(raw_credit, 5000.0)
    return {
        "eligible": eligible,
        "days_delayed": days_delayed,
        "raw_5pct_inr": raw_credit,
        "approved_sla_credit_inr": capped_credit,
        "approval_tier": "auto_under_5000" if capped_credit <= 5000.0 else "ops_manager",
    }


if __name__ == "__main__":
    print(json.dumps(compute_sla_credit(44300.0, 16)))