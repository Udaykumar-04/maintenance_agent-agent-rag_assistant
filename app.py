"""Streamlit UI:  streamlit run app.py"""
import streamlit as st

from common import config
from common.ollama_client import LLMUnavailableError
from task1_maintenance_agent import database
from task1_maintenance_agent.agent import process_complaint
from task4_rag_assistant.rag_pipeline import RagAssistant

st.set_page_config(page_title="Industrial Maintenance Assistant", layout="wide")
st.title("Industrial Maintenance Assistant")
if config.MODE == "offline":
    st.warning("Offline demo mode: keyword rules and word-match search, no LLM.")


@st.cache_resource(show_spinner="Indexing documents...")
def get_assistant() -> RagAssistant:
    return RagAssistant()


submit_tab, history_tab, ask_tab = st.tabs(
    ["Submit complaint", "Complaint history", "Ask the documents"])

with submit_tab:
    with st.form("complaint"):
        text = st.text_area("Describe the problem", max_chars=2000)
        if st.form_submit_button("Analyse and save"):
            try:
                result = process_complaint(text)
                st.json(result.model_dump(mode="json"))
                if result.needs_review:
                    st.info("Flagged for manual review.")
            except (ValueError, LLMUnavailableError) as exc:
                st.error(str(exc))

with history_tab:
    rows = database.history()
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.write("No complaints stored yet.")

with ask_tab:
    with st.form("question"):
        question = st.text_input("Maintenance question")
        asked = st.form_submit_button("Ask")
    if asked:
        try:
            response = get_assistant().ask(question)
            st.write(response["answer"])
            if response["sources"]:
                st.caption("Sources used: " + ", ".join(response["sources"]))
            with st.expander("Retrieved chunks"):
                for chunk in response["retrieved_chunks"]:
                    st.markdown(f"**{chunk['id']}** (similarity {chunk['similarity']})")
                    st.text(chunk["text"])
        except (ValueError, LLMUnavailableError) as exc:
            st.error(str(exc))
