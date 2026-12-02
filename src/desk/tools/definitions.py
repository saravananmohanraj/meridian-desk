from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1)


class ListOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer: str | None = None
    status: str | None = None
    limit: int = Field(default=20, ge=1, le=50)


class CatalogFilterModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: str | None = None
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    in_stock_only: bool = False


class SearchCatalogArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    filters: CatalogFilterModel | None = None


class CheckStockArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(min_length=1)


class CalculateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expression: str = Field(min_length=1)


class SearchPoliciesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1)


class DraftEmailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "get_order": GetOrderArgs,
    "list_orders": ListOrdersArgs,
    "search_catalog": SearchCatalogArgs,
    "check_stock": CheckStockArgs,
    "calculate": CalculateArgs,
    "search_policies": SearchPoliciesArgs,
    "draft_email": DraftEmailArgs,
}


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_order",
        "description": (
            "Fetch complete live order details from Meridian's SQLite operations database (orders.db) "
            "for a single exact order ID such as 'MS-10422'. Returns customer name, current fulfilment status "
            "('processing', 'shipped', 'delivered', 'delayed', 'cancelled'), order_date, promised_date, "
            "shipped_date, days_past_promised, freight carrier, order total in INR, warehouse notes, and "
            "every line item (SKU, product_name, quantity, billed_unit_price_inr, line_total_inr). "
            "NOTE: Does NOT return current warehouse inventory; call check_stock(sku) to check live stock."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Exact Meridian order identifier in format MS-10xxx (for example 'MS-10422').",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_orders",
        "description": (
            "Search and list order summary headers in orders.db filtered by B2B customer company name "
            "(case-insensitive substring, e.g. 'Apex Industries') and/or fulfilment status "
            "('processing', 'shipped', 'delivered', 'delayed', 'cancelled'). Returns order_id, customer, "
            "status, promised_date, days_past_promised, carrier, total_inr, and notes. "
            "Does NOT include line-item SKUs; call get_order(order_id) afterward to inspect an order's SKUs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer": {
                    "type": "string",
                    "description": "Optional customer company name filter, e.g. 'Apex Industries'.",
                },
                "status": {
                    "type": "string",
                    "description": "Optional exact order status filter: 'processing', 'shipped', 'delivered', 'delayed', or 'cancelled'.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of matching order summaries to return (1 to 50, default 20).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_catalog",
        "description": (
            "Search Meridian Supply Co.'s 200-SKU industrial product catalog (catalog.csv) by keyword, "
            "product description, material, specification, or SKU, with optional structured filters for "
            "category, INR unit price range, and in-stock availability. Use this tool to map verbal product "
            "descriptions (such as '2-inch brass ball valve') to official SKUs and list prices."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, specs, or SKU to match (pass '' or '*' to list all items matching filters).",
                },
                "filters": {
                    "type": "object",
                    "description": "Optional structured filters applied before ranking catalog matches.",
                    "properties": {
                        "category": {
                            "type": "string",
                            "description": "Category name: 'Valves', 'Pumps', 'Fasteners', 'PPE', 'Hazardous Goods', 'Electrical', 'Sensors', or 'Piping'.",
                        },
                        "min_price": {
                            "type": "number",
                            "description": "Minimum catalog unit price in INR.",
                        },
                        "max_price": {
                            "type": "number",
                            "description": "Maximum catalog unit price in INR.",
                        },
                        "in_stock_only": {
                            "type": "boolean",
                            "description": "When true, exclude products with stock == 0.",
                        },
                    },
                    "additionalProperties": False,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_stock",
        "description": (
            "Check live warehouse stock quantity, availability boolean (in_stock), and catalog unit price "
            "for a single exact Meridian SKU (format MS-XXX-0000, such as 'MS-VLV-0200' or 'MS-VLV-0150'). "
            "If you only have a verbal description rather than an exact SKU, call search_catalog first."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sku": {
                    "type": "string",
                    "description": "Exact Meridian product SKU in format MS-XXX-0000 (for example 'MS-VLV-0200').",
                }
            },
            "required": ["sku"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate deterministic mathematical arithmetic for quotes, bulk discounts, SLA credits, "
            "surcharges, and GST totals. ALWAYS call this tool for any multiplication, percentage discount, "
            "or invoice arithmetic instead of computing numbers mentally. Supports +, -, *, /, //, %, **, "
            "parentheses, and functions round(x, n), min(...), max(...), abs(x). Pass plain numbers ONLY "
            "(no '₹' currency symbols and no thousand-separator commas, e.g. '32400 * 0.05')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Valid arithmetic expression using plain numbers, e.g. 'min(54125 * 0.05, 5000)'.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_policies",
        "description": (
            "Agentic RAG policy search over Meridian Supply Co.'s official Markdown operating policies "
            "(returns, restocking fees, bulk pricing discount tiers, shipping & >5-day delay SLA credits, "
            "hazardous goods carrier rules, warranty coverage, refund approval thresholds, credit terms, "
            "and cancellations). Automatically resolves superseded policy dates and returns chunk citations "
            "like [shipping_and_delays.md#3]. You may call this tool again with a refined query if initial "
            "chunks do not cover a secondary rule. Always cite the returned [filename.md#chunk] ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Standalone natural-language query describing the policy topic or clause needed.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "draft_email",
        "description": (
            "Save a customer or internal operations email draft to Meridian's local outbox/ folder "
            "for review. Sends NOTHING over the network. Always verify all order IDs, live SKU stock "
            "counts, calculated credits, and governing policy clauses BEFORE calling draft_email."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Recipient email address or customer contact identifier (e.g. 'procurement@apexindustries.in').",
                },
                "subject": {
                    "type": "string",
                    "description": "Clear, specific email subject line referencing relevant order ID(s).",
                },
                "body": {
                    "type": "string",
                    "description": "Complete professional email body citing verified order IDs, SKU stock statuses, credits, and policy clauses.",
                },
            },
            "required": ["to", "subject", "body"],
            "additionalProperties": False,
        },
    },
]