"""
Streamlit Chat Interface for Company Policy Q&A Bot
====================================================
A simple chat UI that lets employees ask policy questions
and get answers grounded in actual company documents.
"""

import sys
import os
import streamlit as st

# Add parent directory to path so we can import from src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_pipeline import answer_question


def setup_page():
    """Configure the Streamlit page layout and title."""
    st.set_page_config(
        page_title="Company Policy Q&A Bot",
        page_icon="🤖",
        layout="centered",
    )
    st.title("📋 Company Policy Q&A Bot")
    
    # One sentence at the top stating the business value
    st.markdown(
        "*This assistant answers employee policy questions instantly, "
        "with every answer grounded in an actual company document.*"
    )
    st.divider()


def display_sources(sources: list):
    """Display the source documents used for the answer."""
    if sources:
        with st.expander("📄 Sources", expanded=False):
            for source in sources:
                st.markdown(f"- **{source}**")


def main():
    """Main Streamlit app: chat interface with history."""
    setup_page()
    
    # Initialize chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Display example questions as clickable buttons
    st.markdown("**Try asking:**")
    example_questions = [
        "How many leave days do I get per year?",
        "What is the reimbursement process for travel?",
        "What are the password requirements?",
        "How do I report a workplace harassment incident?",
    ]
    
    # Create a row of buttons for example questions
    cols = st.columns(len(example_questions))
    for idx, (col, question) in enumerate(zip(cols, example_questions)):
        with col:
            if st.button(
                question,
                key=f"example_{idx}",
                use_container_width=True,
            ):
                st.session_state.chat_history.append({"role": "user", "content": question})
                st.rerun()
    
    st.divider()
    
    # Display existing chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                display_sources(message["sources"])
    
    # Chat input box
    user_question = st.chat_input("Ask a policy question...")
    
    if user_question:
        # Display user's question
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question,
        })
        with st.chat_message("user"):
            st.markdown(user_question)
        
        # Get answer from RAG pipeline
        with st.chat_message("assistant"):
            with st.spinner("Searching policy documents..."):
                try:
                    result = answer_question(user_question)
                    answer = result["answer"]
                    sources = result["sources"]
                except Exception as e:
                    answer = f"Sorry, an error occurred: {str(e)}"
                    sources = []
            
            st.markdown(answer)
            display_sources(sources)
        
        # Save assistant's response to chat history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })


if __name__ == "__main__":
    main()
