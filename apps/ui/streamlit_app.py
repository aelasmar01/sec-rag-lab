import streamlit as st

st.set_page_config(page_title="SecRAG Lab", layout="wide")

st.title("SecRAG Lab")
st.caption("Adaptive RAG for security engineering knowledge")

st.subheader("MVP Status")
st.write("UI scaffold is ready. Retrieval and trace panels will be connected in later issues.")

left, right = st.columns(2)

with left:
    st.markdown("### Query input")
    st.text_area(
        "Security question",
        placeholder="What does NIST recommend for privileged access reviews?",
    )
    st.button("Run (placeholder)", disabled=True)

with right:
    st.markdown("### Pipeline trace")
    st.info("Trace, rerank movement, and routing details will appear here.")

st.markdown("### Evidence panel")
st.warning("Evidence rendering is planned after retrieval pipeline implementation.")
