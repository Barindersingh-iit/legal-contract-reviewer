import os
from typing import List, Dict
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

VECTORSTORE_DIR = "vectorstores"
_embeddings = None

class LocalFastEmbed(Embeddings):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [vec.tolist() for vec in self.model.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return next(iter(self.model.embed([text]))).tolist()

def get_embeddings() -> Embeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = LocalFastEmbed(model_name="BAAI/bge-small-en-v1.5")
    return _embeddings

def build_and_save_index(session_id: str, pages_data: List[Dict]) -> str:
    """
    Chunks extracted pages while preserving page metadata, builds a FAISS index,
    and saves it under vectorstores/{session_id}.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    documents: List[Document] = []
    for item in pages_data:
        page_num = item["page"]
        chunks = splitter.split_text(item["text"])
        for chunk in chunks:
            documents.append(
                Document(page_content=chunk, metadata={"page": page_num})
            )

    if not documents:
        raise ValueError("No readable text found in the PDF.")

    vectorstore = FAISS.from_documents(documents, get_embeddings())
    save_path = os.path.join(VECTORSTORE_DIR, session_id)
    os.makedirs(save_path, exist_ok=True)
    vectorstore.save_local(save_path)
    return save_path

def load_index(session_id: str) -> FAISS:
    save_path = os.path.join(VECTORSTORE_DIR, session_id)
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"No vector index found for session: {session_id}")
    return FAISS.load_local(
        save_path,
        get_embeddings(),
        allow_dangerous_deserialization=True
    )
