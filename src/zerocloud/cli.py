"""Command-line interface for the Zero-Cloud RAG system.

Supports:
  zerocloud ingest <file> [--doc-id <id>] [--policy <pol>]
  zerocloud query "<text>" [--doc-ids <ids>] [--policy <pol>] [--top-k <k>]
  zerocloud status
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from zerocloud.pipeline import ZeroCloudPipeline


def build_parser() -> argparse.ArgumentParser:
    """Constructs the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="zerocloud",
        description="Zero-Cloud RAG: Residency-Aware Multimodal Document QA on 4 GB Edge Devices",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON instead of human-readable text.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run in mock/lightweight mode without loading heavy weights into VRAM.",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Ingest subcommand
    ingest_parser = subparsers.add_parser("ingest", help="Ingest and index a document (PDF/Image/Text)")
    ingest_parser.add_argument("file", type=str, help="Path to document file to ingest")
    ingest_parser.add_argument("--doc-id", type=str, default=None, help="Custom document ID")
    ingest_parser.add_argument(
        "--policy",
        type=str,
        default="P5",
        choices=["P0", "P1", "P2", "P3", "P4", "P5"],
        help="Residency policy for ingestion (defaults to P5 adaptive gating)",
    )

    # Query subcommand
    query_parser = subparsers.add_parser("query", help="Query the local RAG pipeline")
    query_parser.add_argument("query_text", type=str, help="Question in Bangla or English")
    query_parser.add_argument(
        "--doc-ids",
        type=str,
        nargs="*",
        default=None,
        help="Optional list of document IDs to restrict search",
    )
    query_parser.add_argument(
        "--policy",
        type=str,
        default="P5",
        choices=["P0", "P1", "P2", "P3", "P4", "P5"],
        help="Residency policy for generation (defaults to P5)",
    )
    query_parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of chunks/documents to retrieve (default: 2)",
    )

    # Status subcommand
    subparsers.add_parser("status", help="Display edge device VRAM, active policy, and system health")

    return parser


def handle_ingest(args: argparse.Namespace, pipeline: ZeroCloudPipeline) -> int:
    """Executes document ingestion."""
    try:
        res = pipeline.ingest(file_path=args.file, doc_id=args.doc_id, policy=args.policy)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print("=== Document Ingestion Successful ===")
            print(f"Document ID   : {res['doc_id']}")
            print(f"File Path     : {res['file_path']}")
            print(f"Policy        : {res['policy']}")
            print(f"Routed Device : {res['routed_device']}")
            print(f"Ingest Time   : {res['elapsed_ms']} ms")
            print(f"Characters    : {res['char_count']}")
            print(f"Preview       : {res['text_preview']}")
        return 0
    except Exception as e:
        if args.json:
            print(json.dumps({"status": "error", "error": str(e)}, indent=2))
        else:
            print(f"Error ingesting document: {e}", file=sys.stderr)
        return 1


def handle_query(args: argparse.Namespace, pipeline: ZeroCloudPipeline) -> int:
    """Executes RAG query with verification and citation anchoring."""
    try:
        res = pipeline.query(
            query_text=args.query_text,
            doc_ids=args.doc_ids,
            policy=args.policy,
            top_k=args.top_k,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            badge = res.get("badge", {})
            print("=== Zero-Cloud RAG Query Result ===")
            print(f"Query         : {res['query']}")
            print(f"Active Policy : {res['active_policy']}")
            print(f"State         : [{badge.get('label', 'UNKNOWN')}] ({badge.get('color', '#000000')})")
            print(f"Notice        : {badge.get('message_bn', '')}")
            print(f"Answer        : {res['answer']}")
            print(f"Abstained     : {res['is_abstained']}")
            metrics = res.get("metrics", {})
            print(f"Min Entailment: {metrics.get('min_entailment_prob', 0.0)}")
            print(f"Latency       : {metrics.get('total_latency_ms', 0.0)} ms")
        return 0
    except Exception as e:
        if args.json:
            print(json.dumps({"status": "error", "error": str(e)}, indent=2))
        else:
            print(f"Error running query: {e}", file=sys.stderr)
        return 1


def handle_status(args: argparse.Namespace, pipeline: ZeroCloudPipeline) -> int:
    """Displays hardware and model status."""
    try:
        res = pipeline.get_status()
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            gpu = res.get("gpu", {})
            print("=== Zero-Cloud Edge Hardware & Runtime Status ===")
            print(f"Status        : {res.get('status', 'unknown').upper()}")
            print(f"Active Policy : {res.get('active_policy', 'unknown')}")
            print(f"Indexed Docs  : {res.get('indexed_documents_count', 0)}")
            print(f"GPU Device    : {gpu.get('device_name', 'None')}")
            print(f"GPU VRAM Used : {gpu.get('used_vram_mb', 0.0)} MB / {gpu.get('total_vram_mb', 0.0)} MB ({gpu.get('utilization_pct', 0.0)}%)")
            print(f"Verifier VRAM : {res.get('verifier_resident_vram_mb', 0.0)} MB (Host CPU Isolated)")
            models = res.get("models", {})
            print("Models Active :")
            for role, mid in models.items():
                print(f"  - {role:<10}: {mid}")
        return 0
    except Exception as e:
        if args.json:
            print(json.dumps({"status": "error", "error": str(e)}, indent=2))
        else:
            print(f"Error querying status: {e}", file=sys.stderr)
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 0

    pipeline = ZeroCloudPipeline(mock_mode=args.mock)

    if args.command == "ingest":
        return handle_ingest(args, pipeline)
    elif args.command == "query":
        return handle_query(args, pipeline)
    elif args.command == "status":
        return handle_status(args, pipeline)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
