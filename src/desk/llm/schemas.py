from __future__ import annotations
import re
from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IntentType = Literal["order", "status", "complaint", "return", "other"]
UrgencyType = Literal["low", "medium", "high"]

ORDER_ID_PATTERN = re.compile(r"^MS-\d{5}$", re.IGNORECASE)

class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str | None = Field(
        default=None,
        description=(
            "Exact Meridian product SKU (e.g., MS-VLV-0200) if explicitly written in the email; "
            "null if the product is only described in words. Never put order IDs like MS-10422 here."
        ),
    )
    description: str = Field(
        description="Concise product name or verbal item description from the email."
    )
    quantity: float = Field(
        description="Numeric quantity requested, returned, or reported damaged (must be positive)."
    )
    unit: str = Field(
        description="Unit of measure such as units, boxes, packs, drums, sacks, or lengths."
    )

    @field_validator("sku")
    @classmethod
    def validate_sku(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().upper()
        if not cleaned or cleaned in {"NONE", "NULL", "N/A", "UNKNOWN"}:
            return None
        if ORDER_ID_PATTERN.match(cleaned):
            raise ValueError(
                f"'{cleaned}' is an Order ID (MS-10xxx), not a product SKU (MS-CAT-0000)."
            )
        return cleaned

    @field_validator("description", "unit")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty.")
        return cleaned

    @field_validator("quantity")
    @classmethod
    def validate_positive_quantity(cls, value: float) -> float:
        if value <= 0:
            raise ValueError(f"quantity must be greater than 0, got {value}.")
        return value

class OrderRequest(BaseModel):
    """Structured operational payload extracted from a customer email."""

    model_config = ConfigDict(extra="forbid")

    customer: str = Field(
        description="B2B customer company name sending the email."
    )
    intent: IntentType = Field(
        description="Primary operational intent of the email (must match intents[0])."
    )
    intents: list[IntentType] = Field(
        description=(
            "Ordered list of all distinct intents present in the email "
            "(1 item for single-intent emails; 2+ items for multi-intent emails, primary first)."
        )
    )
    line_items: list[LineItem] = Field(
        description=(
            "Physical products ordered, returned, or reported damaged. "
            "Empty list [] if the email only asks about an order status, credit terms, or certificates."
        )
    )
    requested_date: str | None = Field(
        default=None,
        description="Requested delivery date in ISO YYYY-MM-DD format if stated, otherwise null.",
    )
    urgency: UrgencyType = Field(
        description=(
            "Operational urgency: 'high' for urgent/emergency/line-down/overdue/damaged/complaint; "
            "'medium' for standard dated orders or replacements; 'low' for routine checks/certificates/non-urgent returns."
        )
    )
    confidence: float = Field(
        description="Extraction confidence score between 0.0 and 1.0."
    )

    @field_validator("customer")
    @classmethod
    def validate_customer(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer cannot be empty.")
        return cleaned

    @field_validator("requested_date")
    @classmethod
    def validate_iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"none", "null", "n/a"}:
            return None
        try:
            date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"requested_date '{cleaned}' must be valid ISO format YYYY-MM-DD or null."
            ) from exc
        return cleaned

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {value}.")
        return round(value, 4)

    @model_validator(mode="after")
    def validate_multi_intent_consistency(self) -> OrderRequest:
        if not self.intents:
            raise ValueError("intents list must contain at least one intent.")
        deduped: list[IntentType] = []
        for item in self.intents:
            if item not in deduped:
                deduped.append(item)
        self.intents = deduped
        if self.intent != self.intents[0]:
            raise ValueError(
                f"Primary intent '{self.intent}' must match intents[0] ('{self.intents[0]}')."
            )
        return self