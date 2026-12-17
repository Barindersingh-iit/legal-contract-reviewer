from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from app.agents.state import ContractState
from app.config import get_fast_llm, get_reasoning_llm
from app.schemas import RouteDecision, ClauseList, RiskReport, RedlineList
from app.ingestion.vector_store import load_index

def _format_pages(pages: list) -> str:
    return "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)

# 1. Supervisor Node (Intent Router)
def supervisor_node(state: ContractState) -> dict:
    # If caller explicitly asked for a specific agent, skip LLM routing
    if state.get("next_agent") in ("extract", "risk", "qa", "redline"):
        return {"next_agent": state["next_agent"]}

    llm = get_fast_llm().with_structured_output(RouteDecision)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a supervisor routing legal contract queries to one specialist agent:\n"
         "- 'extract': extract/list key clauses and terms\n"
         "- 'risk': identify red flags, score risks 1-5, find unfair clauses\n"
         "- 'redline': rewrite or suggest safer alternatives for risky clauses\n"
         "- 'qa': answer specific questions grounded in the contract"),
        ("human", "{query}")
    ])
    decision = (prompt | llm).invoke({"query": state["user_query"]})
    return {"next_agent": decision.next_agent}

# 2. Clause Extraction Agent
def extract_node(state: ContractState) -> dict:
    llm = get_reasoning_llm().with_structured_output(ClauseList)
    full_text = _format_pages(state["raw_text_pages"])
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Extract all key clauses from the contract. Quote exact text verbatim "
         "and include the accurate page number from the [Page X] markers."),
        ("human", "{contract_text}")
    ])
    result = (prompt | llm).invoke({"contract_text": full_text})
    clauses = [c.model_dump() for c in result.clauses]
    summary = "\n".join(
        f"- **{c['category']}** (Page {c['page_number']}): {c['clause_text']}"
        for c in clauses
    )
    return {"extracted_clauses": clauses, "final_response": summary}

# 3. Risk Triage Agent
def risk_node(state: ContractState) -> dict:
    llm = get_reasoning_llm().with_structured_output(RiskReport)
    full_text = _format_pages(state["raw_text_pages"])
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a tenant/consumer contract risk analyst. Review the contract, "
         "identify important clauses, and score each from 1 (standard/safe) to "
         "5 (highly risky/one-sided). Explain clearly in plain English."),
        ("human", "{contract_text}")
    ])
    result = (prompt | llm).invoke({"contract_text": full_text})
    assessments = [a.model_dump() for a in result.assessments]
    summary = "\n\n".join(
        f"**[{a['risk_score']}/5] {a['category']} (Page {a['page_number']})**\n"
        f"> \"{a['clause_text']}\"\n"
        f"Why it's risky: {a['reason']}"
        for a in sorted(assessments, key=lambda x: x["risk_score"], reverse=True)
    )
    return {"risk_report": assessments, "final_response": summary}

# 4. Redline Suggestion Agent
def redline_node(state: ContractState) -> dict:
    llm = get_reasoning_llm().with_structured_output(RedlineList)
    full_text = _format_pages(state["raw_text_pages"])
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Identify risky or one-sided clauses (score 4-5 level risk) in the contract "
         "and draft balanced, fair replacement clauses along with a short negotiation note."),
        ("human", "{contract_text}")
    ])
    result = (prompt | llm).invoke({"contract_text": full_text})
    redlines = [r.model_dump() for r in result.redlines]
    summary = "\n\n".join(
        f"**{r['category']}**\n"
        f"- Original: \"{r['original_clause']}\"\n"
        f"- Suggested: \"{r['suggested_clause']}\"\n"
        f"- Negotiation note: {r['negotiation_note']}"
        for r in redlines
    )
    return {"redline_suggestions": redlines, "final_response": summary}

# 5. Grounded RAG Q&A Agent
def qa_node(state: ContractState) -> dict:
    vs = load_index(state["session_id"])
    docs = vs.similarity_search(state["user_query"], k=4)
    context = "\n\n".join(
        f"[Page {d.metadata['page']}] {d.page_content}" for d in docs
    )
    citations = sorted({f"Page {d.metadata['page']}" for d in docs})

    llm = get_reasoning_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer the user's question ONLY using the provided contract excerpts. "
         "Always cite page numbers like [Page X]. If the answer is not in the excerpts, "
         "say clearly that the contract does not specify this."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    answer = (prompt | llm).invoke({"context": context, "question": state["user_query"]}).content
    return {"final_response": answer, "citations": citations}

# Build & Compile Graph
def build_graph():
    workflow = StateGraph(ContractState)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("extract", extract_node)
    workflow.add_node("risk", risk_node)
    workflow.add_node("redline", redline_node)
    workflow.add_node("qa", qa_node)

    workflow.set_entry_point("supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state["next_agent"],
        {
            "extract": "extract",
            "risk": "risk",
            "redline": "redline",
            "qa": "qa",
        },
    )
    workflow.add_edge("extract", END)
    workflow.add_edge("risk", END)
    workflow.add_edge("redline", END)
    workflow.add_edge("qa", END)

    return workflow.compile()

contract_graph = build_graph()
