import time
from app.ingestion.pdf_parser import extract_pages_from_pdf
from app.agents.graph import contract_graph

EXPECTED_RED_FLAGS = [
    "lock-in",
    "7 days",
    "indemnify",
    "without prior notice",
    "1,000 per day",
    "non-refundable",
    "auto-renewal",
]

pages = extract_pages_from_pdf("eval/sample_contracts/sample.pdf")

start = time.time()
result = contract_graph.invoke({
    "session_id": "eval_run_01",
    "user_query": "Identify all red flags and score their risks.",
    "raw_text_pages": pages,
    "next_agent": "risk",
})
latency = time.time() - start
output_lower = result["final_response"].lower().replace("\u2011", "-").replace("\u2013", "-")

# output_lower = result["final_response"].lower()
caught = [flag for flag in EXPECTED_RED_FLAGS if flag in output_lower]
recall = len(caught) / len(EXPECTED_RED_FLAGS) * 100

print(f"Latency: {latency:.2f} seconds")
print(f"Red Flags Caught: {len(caught)}/{len(EXPECTED_RED_FLAGS)} ({recall:.1f}% recall)")
print(f"Caught: {caught}")
missing = set(EXPECTED_RED_FLAGS) - set(caught)
if missing:
    print(f"Missed: {missing}")
