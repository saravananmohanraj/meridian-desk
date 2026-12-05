from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from desk.config import DeskConfig
from desk.llm.client import DeskLLMClient
from desk.workflows.refund_graph import RefundWorkflowRunner


def create_workflow_webhook_app(
    cfg: DeskConfig | None = None,
    client: DeskLLMClient | None = None,
    workflows_db_path: Path | None = None,
    data_dir: Path | None = None,
) -> Starlette:
    active_cfg = cfg or DeskConfig.from_env()
    runner = RefundWorkflowRunner(
        cfg=active_cfg,
        client=client,
        workflows_db_path=workflows_db_path,
        data_dir=data_dir,
    )

    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "service": "meridian-refund-workflows"})

    async def get_workflow(request: Request) -> JSONResponse:
        wf_id = str(request.path_params["workflow_id"])
        snap = runner.engine.get_snapshot(wf_id)
        if snap is None:
            return JSONResponse({"ok": False, "error": f"Workflow '{wf_id}' not found."}, status_code=404)
        return JSONResponse(
            {
                "ok": True,
                "workflow_id": snap.workflow_id,
                "status": snap.status,
                "current_node": snap.current_node,
                "step_sequence": snap.step_sequence,
                "state": snap.state,
                "timeline": runner.engine.format_timeline(wf_id),
            }
        )

    async def post_decision(request: Request) -> JSONResponse:
        wf_id = str(request.path_params["workflow_id"])
        try:
            body: dict[str, Any] = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)

        action = str(body.get("action", "")).strip().lower()
        amt_raw = body.get("amount_inr")
        edited_amt = float(amt_raw) if amt_raw is not None else None
        actor = str(body.get("actor", "ops.manager@meridian.in"))
        note = str(body.get("note", ""))

        try:
            snap = runner.decide(
                workflow_id=wf_id,
                action=action,  # type: ignore[arg-type]
                edited_amount_inr=edited_amt,
                actor=actor,
                note=note,
            )
            return JSONResponse(
                {
                    "ok": True,
                    "workflow_id": snap.workflow_id,
                    "status": snap.status,
                    "decision_outcome": snap.state.get("decision_outcome"),
                    "effective_amount_inr": snap.state.get("effective_amount_inr"),
                    "refund_id": snap.state.get("refund_id"),
                    "outbox_file": snap.state.get("outbox_file"),
                    "step_sequence": snap.step_sequence,
                }
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    return Starlette(
        routes=[
            Route("/healthz", endpoint=healthz, methods=["GET"]),
            Route("/workflows/{workflow_id}", endpoint=get_workflow, methods=["GET"]),
            Route("/webhooks/workflows/{workflow_id}/decision", endpoint=post_decision, methods=["POST"]),
        ]
    )