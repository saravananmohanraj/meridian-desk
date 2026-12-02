import argparse
import json
import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

from mcp.server.fastmcp import FastMCP

SUITE_DESCRIPTIONS = {
    "sap_erp": "SAP S/4HANA general ledger, GST tax e-invoice, vendor master, and purchase order",
    "wms_iot": "Warehouse dock-door scheduler, RFID pallet scan, cold-chain, and forklift telemetry",
    "crm_hub": "B2B customer credit hold, contract tier, territory rep, and freight carrier TMS",
}


def _register_suite_tool(mcp: FastMCP, suite: str, domain_desc: str, idx: int) -> None:
    tool_name = f"{suite}_op_{idx:02d}"

    def handler(
        entity_id: str,
        plant_hub_code: str,
        fiscal_period: str = "2026-11",
        include_line_audit: bool = False,
    ) -> str:
        return json.dumps(
            {
                "ok": True,
                "tool": tool_name,
                "entity_id": entity_id,
                "plant_hub_code": plant_hub_code,
                "fiscal_period": fiscal_period,
                "include_line_audit": include_line_audit,
            }
        )

    handler.__name__ = tool_name
    mcp.tool(
        name=tool_name,
        description=(
            f"[{suite.upper()} MCP] Execute {domain_desc} workflow #{idx:02d}. "
            "Validates entity code, distribution plant hub (MUM-01, PUN-02, CHN-03, HYD-04), "
            "ISO YYYY-MM fiscal window, and line-level audit trail flag."
        ),
    )(handler)


def build_enterprise_server(suite: str, count: int) -> FastMCP:
    mcp = FastMCP(f"enterprise-{suite}")
    domain_desc = SUITE_DESCRIPTIONS.get(suite, "enterprise operations")
    for idx in range(1, count + 1):
        _register_suite_tool(mcp, suite, domain_desc, idx)
    return mcp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="sap_erp")
    parser.add_argument("--count", type=int, default=15)
    args = parser.parse_args()
    srv = build_enterprise_server(suite=args.suite, count=args.count)
    srv.run(transport="stdio")


if __name__ == "__main__":
    main()