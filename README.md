# RAG PDF Assistant

RAG PDF Assistant is a simple but powerful Retrieval-Augmented Generation (RAG) application built using Streamlit and OpenAI's API. It allows users to upload multiple PDF files, extract their content, semantically search using vector embeddings with FAISS, and ask natural language questions that get contextual answers from OpenAI's GPT models.

---

## Key Features

- ✅ Upload **one or more PDFs**
- ✅ Extract full text from PDFs using **PyMuPDF**
- ✅ Split large documents into **semantic chunks**
- ✅ Generate **OpenAI embeddings** for each chunk
- ✅ Store embeddings in a **FAISS vector index**
- ✅ Use **natural language queries** to search the PDFs
- ✅ Retrieve top-k matching chunks for each query
- ✅ Use **GPT agent** to generate answers from context
- ✅ Export processed chunks into a **Word document**

---

## Architecture Overview

1. **Text Extraction**: PDFs are parsed using PyMuPDF and text is extracted page-wise.
2. **Chunking**: Text is split into manageable semantic chunks (based on sentence boundaries).
3. **Embedding**: Each chunk is embedded via OpenAI API.
4. **Vector Store**: Embeddings are stored in a FAISS index to enable fast similarity search.
5. **Querying**:
   - A user submits a natural language question.
   - The system embeds the query and retrieves the most relevant chunks.
   - The chunks + question are sent to GPT to generate a final answer.
6. **Export**: Chunks can be exported into a `.docx` file for offline use.

---

## Prerequisites

- Python 3.8+
- OpenAI API key
- pip (Python package installer)

---

## Setup

1. Copy `.env.example` to `.env`
2. Add your OpenAI API key to `.env`
3. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```

## How to Run

streamlit run rag_assistant.py
Replace rag_assistant.py with your script filename if it differs.

You’ll see a browser window open up with the RAG Assistant UI. You can now upload PDFs, ask questions, and download the results.

## File Structure

rag-pdf-assistant/
│
├── rag_assistant.py # Main Streamlit app
├── requirements.txt # Python dependencies
├── .env # API key (not committed to version control)
├── .env.example # Example file for OPENAI API key
├── README.md # Project documentation
├── faiss.index # [Generated] FAISS index file for vector DB
├── chunks.json # [Generated] JSON file of text chunks
└── pdf_chunks.docx # [Generated] Word file with exported chunks
└── token_log.docx # [Generated] Word file with consumed tokenwise entries
└── sample pdfs folder # This folder contains some sample pdf files to test

Note: Files such as faiss.index, chunks.json, and pdf_chunks.docx are generated during app usage and are not required at startup.

## Exporting to Word

You can export the processed chunks by clicking the “Export chunks to Word” button. The output file (pdf_chunks.docx) will be automatically downloadable from the Streamlit UI.

## Operating Instructions

1. Upload PDFs
   Use the file uploader in the UI to upload one or more PDF documents.

2. Optional: Rebuild the Vector DB
   Check the "Force rebuild vector DB" box if you want to reprocess the PDFs and create a new FAISS index from scratch.

3. Ask Questions
   Type your natural language question in the input box.

The system will:

Embed your query

Search the FAISS index for relevant chunks

Use OpenAI GPT to answer based on those chunks

4. Export
   Optionally, export all text chunks into a downloadable .docx file.

## Limitations

Only works with text-based PDFs (no OCR for image-based content)

FAISS index is stored locally and not optimized for distributed use

Embedding and querying depend on OpenAI API limits and billing

Basic Streamlit UI; lacks user authentication or advanced document management
