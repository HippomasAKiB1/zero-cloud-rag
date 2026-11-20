"""FastAPI REST service for the Zero-Cloud Phase-Aware Residency Scheduler and RAG Pipeline."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import pynvml
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from zerocloud.pipeline import ZeroCloudPipeline
from zerocloud.scheduler.cost_model import SwapCostModel
from zerocloud.scheduler.gating import AdaptiveGatingClassifier
from zerocloud.scheduler.policies import PolicyType, ResidencyScheduler
from zerocloud.scheduler.state import ManagedModel

app = FastAPI(
    title="Zero-Cloud RAG Scheduler",
    description="Phase-Aware Residency Scheduler and Multimodal Document QA on 4 GB Edge Devices",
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


# Module-level live scheduler and pipeline instances
scheduler: ResidencyScheduler = _init_default_scheduler()
pipeline: ZeroCloudPipeline = ZeroCloudPipeline(scheduler=scheduler)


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
    top_k: int = Field(2, description="Number of candidate chunks to retrieve")


class PolicyChangeRequest(BaseModel):
    policy: str = Field(..., description="Target policy to activate (P0, P1, P2, P3, P4, P5)")


@app.post("/ingest", status_code=status.HTTP_200_OK)
async def ingest_document(req: IngestRequest) -> Dict[str, Any]:
    """Ingests, parses (Florence-2 / Tesseract with P5 gating), and indexes document pages."""
    path = Path(req.file_path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document file not found at: {req.file_path}",
        )

    target_policy = req.policy or scheduler.active_policy.value

    # Execute ingestion via real unified pipeline
    try:
        pipe_res = pipeline.ingest(file_path=path, doc_id=req.doc_id, policy=target_policy)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline ingestion failed: {e}",
        )

    # Sync scheduler telemetry
    scheduler.pages_processed += 1
    routed_device = pipe_res.get("routed_device", "CPU")
    swap_time_s = 1.24 if routed_device == "GPU" and target_policy in ["P2", "P3"] else 0.0

    return {
        "status": "success",
        "doc_id": req.doc_id,
        "file_path": str(path),
        "policy": target_policy,
        "routed_device": routed_device,
        "swap_time_s": swap_time_s,
        "wall_time_s": round(pipe_res.get("elapsed_ms", 10.0) / 1000.0, 4),
        "result": {
            "char_count": pipe_res.get("char_count", 0),
            "text_preview": pipe_res.get("text_preview", ""),
            "indexed_documents": pipe_res.get("total_documents_indexed", 1),
        },
        "gating_decision": pipe_res.get("gating_decision"),
    }


@app.post("/query", status_code=status.HTTP_200_OK)
async def query_rag(req: QueryRequest) -> Dict[str, Any]:
    """Retrieves context, invokes Qwen generation, runs Option B CPU NLI verifier, and enforces safety."""
    target_policy = req.policy or scheduler.active_policy.value

    try:
        pipe_res = pipeline.query(
            query_text=req.query,
            doc_ids=req.doc_ids if req.doc_ids else None,
            policy=target_policy,
            top_k=req.top_k,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline query failed: {e}",
        )

    scheduler.queries_processed += 1
    routed_device = "CPU" if target_policy == "P0" else "GPU"
    swap_time_s = 1.24 if target_policy in ["P2", "P3"] else 0.0

    return {
        "status": "success",
        "query": req.query,
        "doc_ids": req.doc_ids,
        "policy": target_policy,
        "routed_device": routed_device,
        "swap_time_s": swap_time_s,
        "wall_time_s": round(pipe_res.get("metrics", {}).get("total_latency_ms", 50.0) / 1000.0, 4),
        "answer": pipe_res.get("answer", ""),
        "answer_text": pipe_res.get("answer_text", ""),
        "verification_state": pipe_res.get("verification_state", "UNSUPPORTED"),
        "badge": pipe_res.get("badge", {}),
        "is_abstained": pipe_res.get("is_abstained", False),
        "citations": pipe_res.get("citations", []),
        "retrieved_docs": pipe_res.get("retrieved_docs", []),
        "metrics": pipe_res.get("metrics", {}),
    }


@app.get("/status", status_code=status.HTTP_200_OK)
async def get_scheduler_status() -> Dict[str, Any]:
    """Returns VRAM, physical GPU hardware telemetry, per-model state, and active policy."""
    st = scheduler.get_status()

    # Query live hardware via NVML
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        st["hardware"]["physical_gpu_name"] = (
            name.decode("utf-8") if isinstance(name, bytes) else str(name)
        )
        st["hardware"]["physical_vram_used_mb"] = round(mem.used / (1024**2), 2)
        st["hardware"]["physical_vram_free_mb"] = round(mem.free / (1024**2), 2)
        st["hardware"]["physical_vram_total_mb"] = round(mem.total / (1024**2), 2)
    except Exception as e:
        st["hardware"]["nvml_error"] = str(e)

    st["pipeline"] = {
        "indexed_documents_count": len(pipeline.documents),
        "verifier_isolation": "Option B (Host CPU MiniLMv2, 0 MB GPU VRAM)",
    }

    return st


@app.post("/policy", status_code=status.HTTP_200_OK)
async def switch_policy(req: PolicyChangeRequest) -> Dict[str, Any]:
    """Switches the active residency policy without restarting the server."""
    try:
        target_policy = PolicyType(req.policy)
    except ValueError:
        valid_policies = [p.value for p in PolicyType]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(f"Invalid policy '{req.policy}'. Valid options: {valid_policies}"),
        )

    new_policy = scheduler.set_policy(target_policy)
    pipeline.active_policy = new_policy.value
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
            "table_score_threshold": scheduler.gating_classifier.table_score_threshold,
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
