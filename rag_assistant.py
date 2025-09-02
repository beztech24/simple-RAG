import os
import fitz  # PyMuPDF
import faiss
import json
import numpy as np
import streamlit as st
import openai
from dotenv import load_dotenv
from docx import Document
from typing import List, Tuple
from datetime import datetime

load_dotenv()

class RAGPDFAssistant:
    def __init__(self):
        """
        Initializes the RAGPDFAssistant instance by setting up the OpenAI API client
        using the API key from the environment variables.
        """
        self.client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def extract_text_from_pdf(self, uploaded_file) -> str:
        """
        Extracts textual content from a PDF file using PyMuPDF.

        Parameters:
            uploaded_file (UploadedFile): A file-like object uploaded via Streamlit.

        Returns:
            str: Combined text extracted from all pages in the PDF.
        """
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        # print("pagewise text", "\n".join([page.get_text() for page in doc if page.get_text()]))
        return "\n".join([page.get_text() for page in doc if page.get_text()])

    def split_text(self, text: str, max_length: int = 300) -> List[str]:
        """
        Splits the extracted text into smaller chunks suitable for embedding and retrieval.

        Parameters:
            text (str): The full extracted text to split.
            max_length (int): Maximum length (in characters) for each chunk.

        Returns:
            List[str]: A list of chunked text strings.
        """
        sentences = text.split(". ")
        chunks, chunk = [], ""

        for sentence in sentences:
            # print("sentence>>>>>", sentence)
            if len(chunk) + len(sentence) <= max_length:
                chunk += sentence + ". "
            else:
                chunks.append(chunk.strip())
                chunk = sentence + ". "
        if chunk:
            chunks.append(chunk.strip())
        return chunks

    def get_embedding(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a given text using OpenAI's embedding API.

        Parameters:
            text (str): The input text to embed.

        Returns:
            List[float]: A list of floating-point numbers representing the embedding.
        """
        response = openai.embeddings.create(
            # model="text-embedding-ada-002",
            model="text-embedding-3-small",
            input=text,
            dimensions=1536
        )
        # print("returned embaddings from openAI>>>", response.data[0].embedding)
        return response.data[0].embedding

    def save_chunks(self, chunks: List[str], filename: str = "chunks.json") -> None:
        """
        Saves the text chunks into a JSON file for persistent storage.

        Parameters:
            chunks (List[str]): The list of text chunks to save.
            filename (str): The filename to save the chunks in.
        """
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(chunks, f)

    def load_chunks(self, filename: str = "chunks.json") -> List[str]:
        """
        Loads previously saved chunks from a JSON file.

        Parameters:
            filename (str): The name of the file containing saved chunks.

        Returns:
            List[str]: A list of loaded chunks, or an empty list if the file does not exist.
        """
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def build_faiss_index(self, chunks: List[str], index_file: str = "faiss.index", chunk_file: str = "chunks.json") -> Tuple[faiss.Index, List[str]]:
        """
        Builds a FAISS vector index from text chunks, or loads a previously saved one if available.

        Parameters:
            chunks (List[str]): Text chunks to build embeddings for.
            index_file (str): File path for saving/loading the FAISS index.
            chunk_file (str): File path for saving/loading the chunks.

        Returns:
            Tuple[faiss.Index, List[str]]: The FAISS index and the list of text chunks.
        """
        if os.path.exists(index_file) and os.path.exists(chunk_file):
            index = faiss.read_index(index_file)
            chunks = self.load_chunks(chunk_file)
            print("Index in faiss>>>>>", index)
            return index, chunks

        index = faiss.IndexFlatL2(1536)
        embeddings = [self.get_embedding(chunk) for chunk in chunks]
        print("embeddings>>>>>", len(embeddings))
        index.add(np.array(embeddings).astype("float32"))
        # print('index>>>>>>>>>>>>', index)
        # print('chunks>>>>>>>>>>>>>>', chunks)
        # Save index and chunks
        faiss.write_index(index, index_file)
        self.save_chunks(chunks, chunk_file)

        return index, chunks

    def retrieve_relevant_chunks(self, query: str, index: faiss.Index, chunks: List[str], top_k: int = 3) -> List[str]:
        """
        Searches the FAISS index to find the top-k most relevant chunks for a given query based on embedding similarity.

        Parameters:
            query (str): The user's question or query.
            index (faiss.Index): The FAISS index containing document embeddings.
            chunks (List[str]): The original chunks corresponding to the index.
            top_k (int): Number of top results to return.

        Returns:
            List[str]: The most relevant chunks corresponding to the query.
        """
        query_emb = np.array([self.get_embedding(query)]).astype("float32")
        distances, indices = index.search(query_emb, top_k)
        print('distances>>>>>>>>>>>>', distances)
        print('indices>>>>>>>>>>>>>>', indices)
        print('return chunks', [chunks[i] for i in indices[0]])
        return [chunks[i] for i in indices[0]]

    def build_contextual_query(self, current_query: str, history: List[dict], max_turns: int = 3) -> str:
        """
        Combines recent chat history with the current query to build a contextual query.

        Parameters:
            current_query (str): The user's current input.
            history (List[dict]): List of past Q&A exchanges.
            max_turns (int): How many past exchanges to include.

        Returns:
            str: A combined context-aware query.
        """
        recent = history[-max_turns*2:]  # user+assistant turns
        history_text = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent])
        return f"{history_text}\nUser: {current_query}" if history_text else current_query
    
    def ask_gpt(self, query: str, context: str) -> str:
        """
        Uses OpenAI's GPT to answer the query using the provided context chunks and logs token usage.

        Parameters:
            query (str): The user's natural language question.
            context (str): Text context retrieved from the document.

        Returns:
            str: The answer generated by the language model.
        """
        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        response = self.client.responses.create(
            # model="gpt-4o",
            model="gpt-4.1-mini",
            input=[
                {"role": "system", "content": "You are a helpful assistant for document Q&A."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
        )

        # Log to text file (single line log)
        log_entry = f"{datetime.now()} | Total Tokens: {response.usage.total_tokens} | Input Tokens: {response.usage.input_tokens} | Output Tokens: {response.usage.output_tokens} | Query: {query} | \n"
        
        with open("token_log.txt", "a", encoding="utf-8") as log_file:
            log_file.write(log_entry)

        return "".join([c.text for c in response.output[0].content])

    def export_chunks_to_word(self, chunks: List[str], filename: str = "pdf_chunks.docx") -> str:
        """
        Exports the text chunks into a formatted Word document using python-docx.

        Parameters:
            chunks (List[str]): List of text chunks to export.
            filename (str): Output file name.

        Returns:
            str: The path to the saved Word document.
        """
        doc = Document()
        doc.add_heading("Extracted Text Chunks", level=1)
        for i, chunk in enumerate(chunks, 1):
            doc.add_paragraph(f"Chunk {i}", style='Heading2')
            doc.add_paragraph(chunk)
        doc.save(filename)
        return filename

    def process_func(self) -> None:
        """
        Launches the Streamlit-based user interface. Handles PDF upload, chunking, embedding,
        search, question answering, and export functionality.

        Features:
        - Allows multiple PDF uploads
        - Optionally rebuilds the vector index
        - Accepts natural language queries
        - Displays generated answers and compare them as with RAG and without RAG
        - Allows exporting text chunks as a Word document
        """
        st.title("RAG Demo: Upload Multiple PDFs")

        # Initialize session memory
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
        rebuild = st.checkbox("Force rebuild vector DB", value=False)

        if uploaded_files:
            st.success(f"{len(uploaded_files)} PDF(s) uploaded successfully.")

            # Extract and combine text from all PDFs
            full_text = ""
            for file in uploaded_files:
                full_text += self.extract_text_from_pdf(file) + "\n"

            # Split into chunks
            chunks = self.split_text(full_text)

            # Rebuild logic
            if rebuild:
                if os.path.exists("faiss.index"): os.remove("faiss.index")
                if os.path.exists("chunks.json"): os.remove("chunks.json")

            index, stored_chunks = self.build_faiss_index(chunks)
            # print('index>>>>>>>>>>>>', index)
            # print('stored_chunks>>>>>>>>>>>>>>', stored_chunks)
            # Export to Word
            if st.button("Export chunks to Word"):
                word_path = self.export_chunks_to_word(stored_chunks)
                with open(word_path, "rb") as f:
                    st.download_button(
                        label="Download Chunks as Word Document",
                        data=f,
                        file_name=word_path,
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                    )

            # Query input
            query = st.text_input("Ask something from the uploaded PDFs:")
            if query:
                # RAG mode: use FAISS to get relevant chunks
                # Build contextual query using memory
                contextual_query = self.build_contextual_query(query, st.session_state.chat_history)

                # Store user input to memory
                st.session_state.chat_history.append({"role": "user", "content": query})

                # RAG context with memory-aware query
                relevant_chunks = self.retrieve_relevant_chunks(contextual_query, index, stored_chunks)
                rag_context = "\n\n".join(relevant_chunks)

                # RAG answer
                rag_answer = self.ask_gpt(query, rag_context)
                st.session_state.chat_history.append({"role": "assistant", "content": rag_answer})  # Save to memory

                # Non-RAG answer (no context)
                nonrag_answer = self.ask_gpt(query, context="")

                # Show answers side-by-side
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 🔍 With RAG")
                    st.markdown("#### Retrieved Context:")
                    st.code(rag_context, language="text")
                    st.markdown("#### Answer:")
                    st.write(rag_answer)
                
                with col2:
                    st.markdown("### ❌ Without RAG")
                    st.markdown("#### No context used")
                    st.markdown("#### Answer:")
                    st.write(nonrag_answer)

                # Optional: Show chat history
                with st.expander("Chat History"):
                    for msg in st.session_state.chat_history:
                        st.markdown(f"**{msg['role'].capitalize()}**: {msg['content']}")

if __name__ == "__main__":
    assistant = RAGPDFAssistant()
    assistant.process_func()
