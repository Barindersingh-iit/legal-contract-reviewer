import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Agentic Legal Contract Reviewer", layout="wide")
st.title("⚖️ Agentic Legal Contract & Lease Reviewer")
st.caption("Powered by LangGraph Multi-Agent System + FastEmbed + FAISS + Groq")

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Upload Contract (PDF)")
    uploaded_file = st.file_uploader("Choose a lease, NDA, or contract PDF", type=["pdf"])
    if uploaded_file and st.button("Process & Index Contract"):
        with st.spinner("Extracting text & building FAISS vector index..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            res = requests.post(f"{API_URL}/upload", files=files)
            if res.status_code == 200:
                data = res.json()
                st.session_state.session_id = data["session_id"]
                st.session_state.messages = []
                st.success(f"Ready! Session ID: `{data['session_id']}` ({data['pages_extracted']} pages)")
            else:
                st.error(f"Upload failed: {res.text}")

    if st.session_state.session_id:
        st.divider()
        st.header("2. Quick Actions")
        if st.button("🚨 Run Full Risk + Redline Report"):
            with st.spinner("Running Risk Triage & Redline Agents..."):
                res = requests.post(f"{API_URL}/analyze/{st.session_state.session_id}")
                if res.status_code == 200:
                    data = res.json()
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"### Risk Assessment\n{data['risk_report']}\n\n---\n### Suggested Redlines\n{data['redlines']}",
                        "agent": "risk + redline"
                    })
                else:
                    st.error(f"Analysis failed: {res.text}")

if not st.session_state.session_id:
    st.info("Upload a PDF contract in the left sidebar to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("agent"):
                st.caption(f"Routed to: `{msg['agent']}`")
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask anything (e.g., 'What is my notice period?', 'Extract key clauses', 'Suggest safer redlines')")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                res = requests.post(
                    f"{API_URL}/chat",
                    json={"session_id": st.session_state.session_id, "query": user_input}
                )
                if res.status_code == 200:
                    data = res.json()
                    st.caption(f"Routed to: `{data['routed_to']}`")
                    st.markdown(data["response"])
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["response"],
                        "agent": data["routed_to"]
                    })
                else:
                    st.error(f"Error: {res.text}")
