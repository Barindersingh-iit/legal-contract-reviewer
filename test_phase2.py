from app.ingestion.pdf_parser import extract_pages_from_pdf
from app.agents.graph import contract_graph

pages = extract_pages_from_pdf("eval/sample_contracts/sample.pdf")

# Test 1: Risk Triage via Supervisor routing
print("=== TEST 1: RISK TRIAGE ===")
res1 = contract_graph.invoke({
    "session_id": "test_contract_01",
    "user_query": "Find all red flags and score the risks in this lease.",
    "raw_text_pages": pages,
})
print(f"Routed to: {res1['next_agent']}\n")
print(res1["final_response"])

# Test 2: Grounded RAG Q&A
print("\n=== TEST 2: RAG Q&A ===")
res2 = contract_graph.invoke({
    "session_id": "test_contract_01",
    "user_query": "How much notice do I need to give before moving out?",
    "raw_text_pages": pages,
})
print(f"Routed to: {res2['next_agent']}\n")
print(res2["final_response"])
