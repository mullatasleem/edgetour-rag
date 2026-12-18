"""EdgeTour Streamlit app. Run from repo root: streamlit run app.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import streamlit as st
from rag_chain import EdgeTourRAG

st.set_page_config(page_title="EdgeTour-RAG", page_icon="🌴")
st.title("🌴 EdgeTour-RAG")
st.caption("Jeju tourism + civic hazards · hybrid retrieval · LLMLingua-2 compression · local Llama 3.2 1B · no cloud")
st.caption("Try: Where is the best place to watch the sunrise? · Is the Hallasan trail closed? · Is there a typhoon warning? · What is the capital of France?")

@st.cache_resource
def load_rag():
    return EdgeTourRAG()

rag = load_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])
        if m.get("sources"):
            with st.expander("Sources used"):
                for s in m["sources"]:
                    st.write("-", s)

question = st.chat_input("Ask about Jeju")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching Jeju knowledge and generating locally..."):
            r = rag.answer(question)
        st.write(r["answer"])
        meta = (f"route: {r['route']} · retrieval {r['retrieval_ms']:.0f} ms · "
                f"compression {r['compression_ms']:.0f} ms · "
                f"generation {r['generation_s']:.1f} s · prompt {r['prompt_tokens']} tok")
        st.caption(meta)
        with st.expander("Sources used"):
            for s in r["sources"]:
                st.write("-", s)
    st.session_state.messages.append({
        "role": "assistant", "content": r["answer"],
        "meta": meta, "sources": r["sources"],
    })