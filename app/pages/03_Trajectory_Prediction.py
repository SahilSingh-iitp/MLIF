import streamlit as st
if not st.session_state.get('result') or 'context' not in st.session_state:
    st.info('Run MLIF Analysis first.')
    st.stop()
from app.results import results
results()

