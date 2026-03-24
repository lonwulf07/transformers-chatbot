import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000/chat")

st.set_page_config(page_title="My Llama Assistant", page_icon="🦙", layout="centered")

# --- CUSTOM CSS FOR CHAT BUBBLES ---
st.markdown("""
<style>
/* User Message Bubble (Right Side, Blue) */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
    text-align: right;
    background-color: #0b93f6;
    border-radius: 20px 20px 0px 20px;
    color: white;
    padding: 10px 20px;
    margin-bottom: 15px;
    width: fit-content;
    margin-left: auto;
}

/* Bot Message Bubble (Left Side, Dark Gray) */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: #2b2b2b;
    border-radius: 20px 20px 20px 0px;
    color: white;
    padding: 10px 20px;
    margin-bottom: 15px;
    width: fit-content;
    margin-right: auto;
}

/* Hide the default Streamlit avatars so the bubbles look cleaner */
[data-testid="stChatMessageAvatarUser"], 
[data-testid="stChatMessageAvatarAssistant"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)
# -----------------------------------

st.title("🦙 TinyLlama Custom Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("🗑️ Clear Conversation"):
    st.session_state.messages = []
    st.rerun()

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("What's on your mind?"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        # We use stream=True to keep the connection open
        payload = {"messages": st.session_state.messages}
        response = requests.post(API_URL, json=payload, stream=True)
        response.raise_for_status()
        
        # Create a generator to read chunks from the backend API
        def generate_chunks():
            for chunk in response.iter_content(chunk_size=1024, decode_unicode=True):
                if chunk:
                    yield chunk

        # Streamlit natively handles the typing effect from the generator!
        with st.chat_message("assistant"):
            bot_response = st.write_stream(generate_chunks())
            
        # Save the fully generated response to history
        st.session_state.messages.append({"role": "assistant", "content": bot_response})
        
    except Exception as e:
        st.error(f"Backend connection error: {e}")