from pydantic import BaseModel, Field
from typing import List, Literal

class RouteDecision(BaseModel):
    next_agent: Literal["extract", "risk", "qa", "redline"] = Field(
        description=(
            "Choose 'extract' to list key contract terms/clauses, "
            "'risk' to score risks/red flags, "
            "'redline' to suggest safer rewritten clauses, "
            "or 'qa' to answer specific questions about the contract."
        )
    )

class ExtractedClause(BaseModel):
    category: Literal[
        "Rent/Fee",
        "Security Deposit",
        "Lock-in Period",
        "Termination & Notice",
        "Indemnity/Liability",
        "Auto-Renewal",
        "Entry & Inspection",
        "Other",
    ]
    clause_text: str = Field(description="Exact verbatim quote from the contract")
    page_number: int

class ClauseList(BaseModel):
    clauses: List[ExtractedClause]

class ClauseRiskAssessment(BaseModel):
    category: str
    clause_text: str
    page_number: int
    risk_score: int = Field(ge=1, le=5, description="1 = Standard/Safe, 5 = High Risk/Predatory")
    reason: str = Field(description="Plain-English explanation of why this clause is risky")

class RiskReport(BaseModel):
    assessments: List[ClauseRiskAssessment]

class RedlineSuggestion(BaseModel):
    category: str
    original_clause: str
    suggested_clause: str
    negotiation_note: str

class RedlineList(BaseModel):
    redlines: List[RedlineSuggestion]
