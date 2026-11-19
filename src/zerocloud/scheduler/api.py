"""FastAPI REST service for the Zero-Cloud Phase-Aware Residency Scheduler."""

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from zerocloud.scheduler.cost_model import SwapCostModel
from zerocloud.scheduler.gating import AdaptiveGatingClassifier
from zerocloud.scheduler.policies import PolicyType, ResidencyScheduler
from zerocloud.scheduler.state import ManagedModel

app = FastAPI(
    title="Zero-Cloud RAG Scheduler",
    description="Phase-Aware Residency Scheduler for Multimodal Document QA on 4 GB Edge Devices",
    version="0.1.0",
)


def _init_default_scheduler() -> ResidencyScheduler:
    parser = ManagedModel(
        model_id="florence-2-large",
        model_kind="parser",
        weight_size_mb=1540.0,
        vram_footprint_mb=2355.71,
    )
    generator = ManagedModel(
        model_id="qwen2.5-1.5b",
        model_kind="generator",
        weight_size_mb=1065.56,
        vram_footprint_mb=1742.39,
    )
    cost_model = SwapCostModel()
    classifier = AdaptiveGatingClassifier()
    return ResidencyScheduler(
        parser_model=parser,
        generator_model=generator,
        cost_model=cost_model,
        gating_classifier=classifier,
        initial_policy=PolicyType.P2_PER_REQUEST_SWAP,
    )


# Module-level live scheduler instance
scheduler: ResidencyScheduler = _init_default_scheduler()


class IngestRequest(BaseModel):
    doc_id: str = Field(..., description="Unique document identifier")
    file_path: str = Field(..., description="Path to PDF or document file")
    policy: Optional[str] = Field(
        None, description="Residency policy (P0-P5); defaults to active policy"
    )


class QueryRequest(BaseModel):
    query: str = Field(..., description="User question in Bangla or English")
    doc_ids: List[str] = Field(
        default_factory=list, description="Target document IDs for retrieval"
    )
    policy: Optional[str] = Field(
        None, description="Residency policy (P0-P5); defaults to active policy"
    )


class PolicyChangeRequest(BaseModel):
    policy: str = Field(..., description="Target policy to activate (P0, P1, P2, P3, P4, P5)")


@app.post("/ingest", status_code=status.HTTP_200_OK)
async def ingest_document(req: IngestRequest) -> Dict[str, Any]:
    """Accepts a doc_id, file_path, and policy; ingests and indexes pages."""
    path = Path(req.file_path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document file not found at: {req.file_path}",
        )

    target_policy = PolicyType(req.policy) if req.policy else None
    res = scheduler.ingest_page(path, policy=target_policy)

    return {
        "status": "success",
        "doc_id": req.doc_id,
        "file_path": str(path),
        "policy": res["policy"],
        "routed_device": res["routed_device"],
        "swap_time_s": res["swap_time_s"],
        "wall_time_s": res["wall_time_s"],
        "result": res["result"],
        "gating_decision": res.get("gating_decision"),
    }


@app.post("/query", status_code=status.HTTP_200_OK)
async def query_rag(req: QueryRequest) -> Dict[str, Any]:
    """Accepts a query, doc_ids, and policy; retrieves context and generates an answer."""
    target_policy = PolicyType(req.policy) if req.policy else None
    res = scheduler.generate_response(req.query, policy=target_policy)

    return {
        "status": "success",
        "query": req.query,
        "doc_ids": req.doc_ids,
        "policy": res["policy"],
        "routed_device": res["routed_device"],
        "swap_time_s": res["swap_time_s"],
        "wall_time_s": res["wall_time_s"],
        "answer": res["answer"],
    }


@app.get("/status", status_code=status.HTTP_200_OK)
async def get_scheduler_status() -> Dict[str, Any]:
    """Returns VRAM, RAM, per-model state, and active policy."""
    return scheduler.get_status()


@app.post("/policy", status_code=status.HTTP_200_OK)
async def switch_policy(req: PolicyChangeRequest) -> Dict[str, Any]:
    """Switches the active residency policy without restarting the server."""
    try:
        target_policy = PolicyType(req.policy)
    except ValueError:
        valid_policies = [p.value for p in PolicyType]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(f"Invalid policy '{req.policy}'. Valid options:" f" {valid_policies}"),
        )

    new_policy = scheduler.set_policy(target_policy)
    return {
        "status": "success",
        "active_policy": new_policy.value,
    }


@app.get("/policy/state", status_code=status.HTTP_200_OK)
async def get_policy_state() -> Dict[str, Any]:
    """Returns current P5 classifier statistics and confidence distribution."""
    return {
        "active_policy": scheduler.active_policy.value,
        "classifier": {
            "min_text_chars": scheduler.gating_classifier.min_text_chars,
            "table_score_threshold": (scheduler.gating_classifier.table_score_threshold),
            "h_line_threshold": scheduler.gating_classifier.h_line_threshold,
            "v_line_threshold": scheduler.gating_classifier.v_line_threshold,
        },
        "telemetry": {
            "total_swaps": scheduler.total_swaps,
            "total_swap_time_s": scheduler.total_swap_time_s,
            "pages_processed": scheduler.pages_processed,
            "queries_processed": scheduler.queries_processed,
        },
    }
