import streamlit as st
import tempfile
import os
from base import BaseHandler

# Page configuration
st.set_page_config(
    page_title="📚 RAG Chat App",
    page_icon="📚",
    layout="wide"
)

st.title("📚 PDF Chat with RAG")
st.markdown("Upload PDFs and chat with your documents using AI")

# Sidebar configuration
with st.sidebar:
    st.header("🔧 Configuration")
    
    # Model selection
    model_options = [
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "mixtral-8x7b-32768",
        "gemma-7b-it"
    ]
    selected_model = st.selectbox("Select Model", model_options)
    
    # Temperature slider
    temperature = st.slider("Temperature", 0.0, 2.0, 0.6, 0.1)
    
    # Display current settings
    st.info(f"Model: {selected_model}\nTemperature: {temperature}")

# Initialize handler
@st.cache_resource
def get_handler(model, temp):
    return BaseHandler(chat_model=model, temperature=temp)

handler = get_handler(selected_model, temperature)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📁 Document Upload")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a PDF document to chat with"
    )
    
    if uploaded_file is not None:
        # Display file info
        st.info(f"File: {uploaded_file.name} ({uploaded_file.size} bytes)")
        
        # Process file
        if st.button("🔄 Process Document", type="primary"):
            with st.spinner("Processing document..."):
                try:
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        tmp_path = tmp_file.name
                    
                    # Load and ingest
                    docs = handler.load_data(tmp_path)
                    handler.ingest_data(docs)
                    
                    # Clean up
                    os.unlink(tmp_path)
                    
                    st.success("✅ Document processed successfully!")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Processing failed: {str(e)}")

with col2:
    st.subheader("💬 Chat Interface")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your document..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Format chat history for handler
                    history_pairs = []
                    msgs = st.session_state.messages[:-1]  # Exclude current message
                    for i in range(0, len(msgs) - 1, 2):
                        if (msgs[i]["role"] == "user" and 
                            i + 1 < len(msgs) and 
                            msgs[i + 1]["role"] == "assistant"):
                            history_pairs.append((msgs[i]["content"], msgs[i + 1]["content"]))
                    
                    # Get response
                    result = handler.chat(query=prompt, chat_history=history_pairs)
                    response = result.get('answer', str(result))
                    
                    st.markdown(response)
                    
                    # Add assistant response
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

with col2:
    st.markdown("**Status:** Ready")

with col3:
    st.markdown(f"**Messages:** {len(st.session_state.messages)}")