"""
Evaluation Schema and Programmatic Citation Anchoring Guard.

Verbatim implementation from Zero-Cloud RAG PRD v3.1 §7.3.3.
Enforces that generated answers are architecturally blocked from emission
unless non-empty verbatim evidence citation spans with valid bounding-box
coordinates are present.
"""

from typing import Any, List, Optional

from pydantic import BaseModel, Field, model_validator


class CitationSpan(BaseModel):
    doc_id: str
    page_number: int
    span_text: str
    relevance_score: float = 1.0
    bbox: Optional[List[float]] = Field(
        None, description="[x1, y1, x2, y2] normalized to [0.0, 1.0]"
    )


class ValidatedQueryResponse(BaseModel):
    """Pydantic query response model with mandatory evidence coordinate enforcement.

    Verbatim port from v3.1 §7.3.3.
    """

    answer: str
    is_abstained: bool = False
    citations: List[Any] = Field(default_factory=list)

    @model_validator(mode="after")
    def verify_evidence_coordinates(self):
        if not self.is_abstained:
            if not self.citations:
                self.answer = "তথ্য নথিতে পাওয়া যায়নি (উত্তর প্রদানে বিরত থাকা হলো)"
                self.is_abstained = True
                return self
            for cit in self.citations:
                bbox = getattr(cit, "bbox", None)
                if isinstance(cit, dict):
                    bbox = cit.get("bbox")
                if not bbox or len(bbox) != 4:
                    # Bounding box missing or corrupt: force complete refusal
                    self.answer = "তথ্য নথিতে পাওয়া যায়নি (উত্তর প্রদানে বিরত থাকা হলো)"
                    self.is_abstained = True
                    return self
        return self
