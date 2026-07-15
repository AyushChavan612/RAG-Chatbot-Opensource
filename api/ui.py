import streamlit as st
import requests
import os

BACKEND_HOST = os.environ.get("BACKEND_HOST", "127.0.0.1")
API_URL = f"http://{BACKEND_HOST}:8000/ask"

st.set_page_config(page_title="VirtueByte Assistant", page_icon="🤖", layout="centered")
st.title("VirtueByte Internal Knowledge Base 🤖")
st.markdown("Ask questions based on the ingested company documentation.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about the company..."):
    
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching vector database..."):
            try:
                response = requests.post(API_URL, json={"question": prompt})
                
                if response.status_code == 200:
                    answer = response.text
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    st.error(f"API Error: {response.status_code} - {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("🚨 Could not connect to backend. Ensure FastAPI is running on port 8000.")