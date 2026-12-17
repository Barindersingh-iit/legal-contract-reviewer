import sqlite3
import json
import os
from datetime import datetime
from typing import List, Dict, Optional

DB_PATH = "contracts.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS contracts (
            session_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            pages_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            query TEXT NOT NULL,
            agent_used TEXT NOT NULL,
            response TEXT NOT NULL,
            citations_json TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES contracts(session_id)
        )
    """)
    conn.commit()
    conn.close()

def save_contract(session_id: str, filename: str, pages_data: List[Dict]):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO contracts (session_id, filename, pages_json, created_at) VALUES (?, ?, ?, ?)",
        (session_id, filename, json.dumps(pages_data), datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()

def get_contract_pages(session_id: str) -> Optional[List[Dict]]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT pages_json FROM contracts WHERE session_id = ?", (session_id,))
    row = cur.fetchone()
    conn.close()
    return json.loads(row[0]) if row else None

def save_analysis(session_id: str, query: str, agent_used: str, response: str, citations: Optional[List[str]] = None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO analyses (session_id, query, agent_used, response, citations_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (session_id, query, agent_used, response, json.dumps(citations or []), datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()
