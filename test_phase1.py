from app.ingestion.pdf_parser import extract_pages_from_pdf
from app.ingestion.vector_store import build_and_save_index, load_index

pdf_path = "eval/sample_contracts/sample.pdf"
session_id = "test_contract_01"

print("1. Extracting text...")
pages = extract_pages_from_pdf(pdf_path)
print(f"   Extracted {len(pages)} pages.")

print("2. Building FAISS index with FastEmbed...")
build_and_save_index(session_id, pages)

print("3. Testing semantic search...")
vs = load_index(session_id)
results = vs.similarity_search("notice period or termination", k=2)
for i, doc in enumerate(results, 1):
    print(f"\n--- Result {i} (Page {doc.metadata['page']}) ---")
    print(doc.page_content[:300])
