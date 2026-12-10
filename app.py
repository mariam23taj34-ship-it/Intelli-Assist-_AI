import re
import numpy as np
import streamlit as st
import ollama
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
from document_processor import (extract_text, split_text, preprocess_text)
from embeddings import create_embeddings, build_faiss_index, search_similar_chunks

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None

def generate_answer(question, relevant_chunks):

    context = "\n\n".join(
        [f"[Source {i+1}]\n{chunk}"
         for i, chunk in enumerate(relevant_chunks)]
    )

    prompt = f"""
You are IntelliAssist AI, a document-based AI assistant.

Your task is to answer questions using ONLY the provided document context.

STRICT INSTRUCTIONS:
1. Carefully read the document context before answering.
2. Use only information directly supported by the context.
3. Do not use general knowledge to fill missing information.
4. Do not invent facts, examples, names, dates, or section numbers.
5. If the context does not contain the answer, respond:
   "This information was not found in the uploaded document."
   Only use this response when no relevant information is available.
   Never add this statement after already providing an answer.
6. If only part of the answer is available, explain what is available
   and clearly mention what is missing.
7. Keep answers clear, relevant and well organised.
8. Cite supporting information using [Source 1], [Source 2], etc.
9. Do not create citations that are not present in the context.

DOCUMENT CONTEXT:
{context if context else "No relevant document information found."}

USER QUESTION:
{question}

Provide your answer based strictly on the document context.
    """
    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]

def summarize_document(chunks):

    batch_size = 1
    partial_summaries = []

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i + batch_size]
        context = "\n\n".join(batch)

        prompt = f"""
Create a detailed and complete summary of the following document.

IMPORTANT INSTRUCTIONS:
1. Follow the original order of the document.
2. Include every main heading and subheading.
3. Preserve important explanations, facts, names, dates and examples.
4. Do not omit sections simply to make the summary shorter.
5. Use headings and bullet points.
6. Summarise only the information provided.
7. If a section contains several points, include all important points.

DOCUMENT TEXT:
{context}
"""

        response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={"num_predict": 2500}
        )

        partial_summaries.append(
            response["message"]["content"]
        )

        partial_text = "\n\n".join(partial_summaries)
        original_text = "\n\n".join(chunks)

    final_prompt = f"""
    Create one complete and well-organised summary using
    the following partial summaries.

    INSTRUCTIONS:
    1. Preserve every main heading and important subheading.
    2. Include all important facts, names, dates and activities.
    3. Preserve the original order of the document.
    4. Do not invent information.
    5. Avoid unnecessary repetition.
    6. Do not remove important details while combining sections.
    7. Use clear headings and bullet points.

    PARTIAL SUMMARIES:
    {partial_text}
    {original_text}

    """

    final_response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "user", "content": final_prompt}
        ],
        options={"num_predict": 2500}
    )

    return final_response["message"]["content"]
# Page configuration
st.set_page_config(
    page_title="IntelliAssist AI",
    page_icon="🤖",
    layout="wide"
)
st.markdown("""
<style>

/* Main background */
.stApp,
[data-testid="stAppViewContainer"] {
    background: linear-gradient(
        135deg,
        #C7D9E2,
        #B9CFDA,
        #D5E2E8
    ) !important;
    color: #263746;
}

/* Main content */
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Headings */
/* Headings */
h1, h2, h3 {
    color: #F1F7FC !important;
    font-weight: 700;
}

/* Normal text */
p, label, .stMarkdown {
    color: #D5E4EF !important;
}

/* Dark dashboard content cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #172B40 !important;
    border: 1px solid #32718A !important;
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
}

/* Buttons */
.stButton > button {
    background-color: #287D83;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #205F66;
    color: white;
}

/* Text inputs */
.stTextInput input,
.stTextArea textarea {
    background-color: white;
    color: #263746;
    border: 1px solid #B8CDD5;
    border-radius: 8px;
}

/* File uploader */
/* File uploader */
div[data-testid="stFileUploader"] {
    background: #172B40 !important;
    border: 1px solid #32718A !important;
    border-radius: 14px;
    padding: 15px;
}

/* Upload dropzone */
section[data-testid="stFileUploaderDropzone"] {
    background: #203B52 !important;
    border: 1px dashed #55AFC2 !important;
    border-radius: 10px;
}

/* Upload dropzone text */
section[data-testid="stFileUploaderDropzone"] * {
    color: #EAF4FA !important;
}

/* Success and information message boxes */
div[data-testid="stAlert"] {
    background: #172B40 !important;
    background-color: #172B40 !important;
    border: 1px solid #32718A !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

/* Keep inner alert background transparent */
div[data-testid="stAlert"] > div {
    background: transparent !important;
}

/* Message text */
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #EAF4FA !important;
}

/* General spacing */
hr {
    border-color: #C5D5DC;
}

/* IntelliAssist dark dashboard background */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background: #0B1728 !important;
    color: #EAF4FF !important;
}

/* Main content text */
h1, h2, h3, p, label {
    color: #EAF4FF !important;
}

/* Remove default header background */
[data-testid="stHeader"] {
    background: transparent !important;
}

/* Question input box */
.stTextInput input {
    background-color: #172B40 !important;
    color: #F8FAFC !important;
    border: 1px solid #32718A !important;
    border-radius: 10px !important;
    padding: 12px !important;
}

.stTextInput input::placeholder {
    color: #B9DDEB !important;
}


</style>
""", unsafe_allow_html=True)

# Application heading
# Dashboard navigation header
st.markdown("""
<div style="
    background: linear-gradient(110deg, #101D32, #19364B);
    padding: 22px 28px;
    border: 1px solid #28566B;
    border-radius: 14px;
    margin-bottom: 25px;
">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px;">
        <div style="color:#EAF8FF; font-size:25px; font-weight:700;">
            ✧ IntelliAssist AI
        </div>
        <div style="color:#B9DDEB; font-size:14px;">
            ▦ Dashboard &nbsp;&nbsp; ▤ Document Hub &nbsp;&nbsp; ◈ AI Chatbot &nbsp;&nbsp; ◷ History
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<h2 style="color:#EAF8FF;">
    Smart Document AI Assistant
</h2>
<p style="color:#B9C9D8; font-size:16px;">
    Upload, analyse, and extract insights from your documents with AI.
</p>
""", unsafe_allow_html=True)

# Document uploader
uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "docx", "txt"]
)

# Process uploaded document.
if uploaded_file is not None:
    if uploaded_file.name != st.session_state.document_name:
        st.session_state.pop("document_summary", None)

        st.success("Document uploaded successfully!")
        st.write("File name:", uploaded_file.name)

        extracted_text = preprocess_text(extract_text(uploaded_file))
        

        if extracted_text.strip():
            chunks = split_text(extracted_text)

            if chunks:
                embeddings = create_embeddings(chunks)
                index = build_faiss_index(embeddings)

                # Save processed document in session state
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.document_name = uploaded_file.name

                st.success("Document processed successfully!")
            else:
                st.warning("No text chunks could be created.")
        else:
            st.warning("No readable text found in this document.")

# Display saved document and allow multiple questions
if st.session_state.index is not None:

    st.success(
        f"Active document: {st.session_state.document_name}"
    )

    st.subheader("Document Summarisation")

    if st.button("Summarise Document"):
        with st.spinner("Generating document summary..."):
            try:
                st.write("Total document chunks:", len(st.session_state.chunks))
                summary = summarize_document(st.session_state.chunks)
                st.session_state.document_summary = summary
            except Exception as exc:
                st.error(f"Unable to summarise document: {exc}")

    if "document_summary" in st.session_state:
        with st.container(border=True):
            st.markdown("""
            <div style="
                background: linear-gradient(110deg, #101D32, #19364B);
                padding: 16px 20px;
                border: 1px solid #32718A;
                border-radius: 12px;
                margin-bottom: 18px;
            ">
                <h3 style="color: #EAF4FF; margin: 0;">
                    📄 Document Summary
                </h3>
                <p style="color: #55AFC2; margin: 5px 0 0 0;">
                    AI-generated document insights
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(st.session_state.document_summary)

    st.markdown("""
<div style="
    background: linear-gradient(110deg, #101D32, #19364B);
    padding: 18px 22px;
    border: 1px solid #32718A;
    border-radius: 12px;
    margin-top: 25px;
    margin-bottom: 18px;
">
    <h3 style="color: #EAF4FF; margin: 0;">
        💬 Ask Questions About Your Document
    </h3>
    <p style="color: #55AFC2; margin: 6px 0 0 0;">
        Get answers based on your uploaded document.
    </p>
</div>
""", unsafe_allow_html=True)

    question = st.text_input(
        "Enter your question here:",
        placeholder="Ask something about your uploaded document..."
    )
    if st.button("Ask IntelliAssist"):
        if question.strip():

            relevant_chunks = search_similar_chunks(
                question,
                st.session_state.index,
                st.session_state.chunks,
                top_k=6
            )

            if relevant_chunks:
                st.subheader("Relevant Information")

                for i, result in enumerate(relevant_chunks):
                    st.write(f"Source {i + 1}")
                    st.info(result)

                st.subheader("AI Generated Answer")

                with st.spinner("Qwen is generating your answer..."):
                    try:
                        answer = generate_answer(question, relevant_chunks)
                        st.write(answer)

                        st.session_state.chat_history.append({
                            "question": question,
                            "answer": answer
                        })

                    except Exception as exc:
                        st.error(f"Unable to generate an answer: {exc}")

            else:
                st.warning(
                    "This information was not found in the uploaded document. "
                    "Please try asking another question."
                )

if uploaded_file is None:
    st.info("Please upload a document to get started.")

# Conversation History
st.markdown("""
<div style="
    background: linear-gradient(110deg, #101D32, #19364B);
    padding: 16px 22px;
    border: 1px solid #32718A;
    border-radius: 12px;
    margin-top: 20px;
    margin-bottom: 18px;
">
    <h3 style="color: #EAF4FF; margin: 0;">
        🕘 Conversation History
    </h3>
    <p style="color: #55AFC2; margin: 5px 0 0 0;">
        Review your previous questions and AI responses.
    </p>
</div>
""", unsafe_allow_html=True)

for chat in st.session_state.chat_history:
    with st.container(border=True):
        st.markdown("*You:*")
        st.markdown(chat["question"])

        st.markdown("*IntelliAssist AI:*")
        st.markdown(chat["answer"])

    st.divider()

