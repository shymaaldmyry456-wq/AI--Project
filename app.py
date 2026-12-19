
import streamlit as st

from rag_chatbot import ingest_pdf
from tools_agent import run_agent as run_tool_agent
from planning_agent import run_planning_agent
from agent import run_agent as run_routing_agent


# 1. Page Configuration
st.set_page_config(
    page_title="AI Lecture Assistant",
    page_icon="📚",
    layout="centered"
)


# 2. Page Title
st.title("📚 AI Lecture Assistant")

st.write(
    "Upload your lecture PDF and ask questions about its content."
)


# 3. PDF Upload Section
st.subheader("Upload Your Lecture")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)


if uploaded_file is not None:

    st.info(f"Selected file: {uploaded_file.name}")

    st.write(
        "File size:",
        round(uploaded_file.size / 1024, 2),
        "KB"
    )

    if st.button("Process PDF"):

        with st.spinner("Processing your PDF..."):

            try:
                result = ingest_pdf(uploaded_file)

                if result.startswith("PDF uploaded successfully"):
                    st.success(result)

                elif result.startswith("This PDF has already"):
                    st.info(result)

                else:
                    st.error(result)

            except Exception as e:
                st.error(f"PDF processing error: {e}")


st.divider()


# 4. Initialize Conversation Memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# 5. Select Agent
st.subheader("Choose Agent")

agent_mode = st.radio(
    "How should I answer your question?",
    [
        "Tool Calling Agent",
        "Planning Agent",
        "Routing Agent"
    ]
)


st.divider()


# 6. Display Previous Messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# 7. User Input
question = st.chat_input(
    "Ask a question about your lecture..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Agent is thinking..."):

            try:

                # ---------------------------------
                # Tool Calling Agent
                # ---------------------------------
                if agent_mode == "Tool Calling Agent":

                    answer, selected_tool, search_query, docs = run_tool_agent(
                        question,
                        st.session_state.chat_history
                    )

                    st.markdown(answer)

                    st.caption(
                        f"Selected Tool: {selected_tool}"
                    )

                    if selected_tool == "search_lecture":

                        with st.expander("View Retrieved Sources"):

                            st.write(
                                "**Search Query:**",
                                search_query
                            )

                            if not docs:
                                st.write("No sources retrieved.")

                            for doc in docs:

                                page = doc.metadata.get("page")

                                if page is not None:
                                    page += 1
                                else:
                                    page = doc.metadata.get(
                                        "page_label",
                                        "Unknown"
                                    )

                                source = doc.metadata.get(
                                    "source",
                                    "Unknown document"
                                )

                                st.write(f"**Source:** {source}")
                                st.write(f"**Page:** {page}")
                                st.write(doc.page_content)
                                st.divider()


                # ---------------------------------
                # Planning Agent
                # ---------------------------------
                elif agent_mode == "Planning Agent":

                    answer, plan, docs = run_planning_agent(question)

                    st.markdown(answer)

                    st.caption(
                        "Selected Agent: Planning Agent"
                    )

                    with st.expander("View Generated Plan"):
                        st.markdown(plan)

                    with st.expander("View Retrieved Sources"):

                        if not docs:
                            st.write("No sources retrieved.")

                        for doc in docs:

                            page = doc.metadata.get("page")

                            if page is not None:
                                page += 1
                            else:
                                page = doc.metadata.get(
                                    "page_label",
                                    "Unknown"
                                )

                            source = doc.metadata.get(
                                "source",
                                "Unknown document"
                            )

                            st.write(f"**Source:** {source}")
                            st.write(f"**Page:** {page}")
                            st.write(doc.page_content)
                            st.divider()

                    st.session_state.chat_history.append(
                        (question, answer)
                    )


                # ---------------------------------
                # Routing Agent
                # ---------------------------------
                else:

                    route, answer, search_query, docs = run_routing_agent(
                        question,
                        st.session_state.chat_history
                    )

                    st.markdown(answer)

                    st.caption(
                        f"Routing Decision: {route}"
                    )

                    if route == "RAG":

                        with st.expander("View Retrieved Sources"):

                            st.write(
                                "**Search Query:**",
                                search_query
                            )

                            for doc in docs:

                                page = doc.metadata.get("page")

                                if page is not None:
                                    page += 1
                                else:
                                    page = doc.metadata.get(
                                        "page_label",
                                        "Unknown"
                                    )

                                source = doc.metadata.get(
                                    "source",
                                    "Unknown document"
                                )

                                st.write(f"**Source:** {source}")
                                st.write(f"**Page:** {page}")
                                st.write(doc.page_content)
                                st.divider()


                # Save Assistant Answer
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })


            except Exception as e:

                st.error(f"An error occurred: {e}")


# 8. Clear Conversation
if st.button("Clear Conversation"):

    st.session_state.chat_history = []
    st.session_state.messages = []

    st.rerun()
