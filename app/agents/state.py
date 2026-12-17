from typing import TypedDict, List, Optional, Literal

class ContractState(TypedDict):
    session_id: str
    user_query: str
    raw_text_pages: List[dict]       # [{"page": 1, "text": "..."}]
    extracted_clauses: Optional[list]
    risk_report: Optional[list]
    redline_suggestions: Optional[list]
    citations: Optional[List[str]]
    next_agent: Literal["extract", "risk", "qa", "redline", "end"]
    final_response: str
