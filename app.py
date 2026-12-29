"""Part E4: the care console. Run from the repository root: streamlit run app.py"""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ChunkStore, answer


@st.cache_resource
def load_assistant():
    """Read the selected configuration and embed the articles once, not on every click."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    return ChunkStore(choice["strategy"]), choice["k"], choice["threshold"]


st.title("Airtel care desk")
st.caption("Answers come only from the help-centre articles. All data is synthetic.")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
def clear_question():
    """Empty the question box. The history stays."""
    st.session_state.question = ""


ask_col, clear_col, _ = st.columns([1, 1, 6])
clear_col.button("Clear", key="clear", on_click=clear_question)
if ask_col.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        store, k, threshold = load_assistant()
        outcome = answer(store, question, k, threshold)
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in reversed(st.session_state.history):
    st.sidebar.divider()
    st.sidebar.markdown("**%s**" % (item["question"].strip() or "(empty)"))
    st.sidebar.markdown(item["outcome"])
