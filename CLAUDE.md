# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-based chatbot project that implements both a LangGraph agent and a multi-modal RAG (Retrieval Augmented Generation) system. The project demonstrates conversational AI capabilities with web search integration and advanced document processing with vision support.

## Architecture

### Core Components

1. **LangGraph Agent (`server.py`)**
   - Conversational agent using OpenAI GPT-4o
   - Integrated with Tavily search for real-time web information
   - Memory persistence using MemorySaver
   - Async implementation with tool routing

2. **Multi-Modal RAG System (`multi-model-rag.ipynb`)**
   - Document processing using Unstructured.io
   - Handles PDFs with text, tables, and images
   - AI-enhanced content summarization
   - ChromaDB vector storage
   - OpenAI embeddings for semantic search

3. **Streamlit RAG Application (`streamlit_app.py`)**
   - Interactive web interface for multi-format RAG
   - Upload multiple document files simultaneously (PDF, DOCX, PPTX, TXT, MD, HTML)
   - Real-time document processing with progress tracking
   - Chat interface with conversation history
   - Session state management for persistent data
   - Smart file type detection and processing

### Data Flow

- **LangGraph**: User message → Model processing → Tool routing → Web search (if needed) → Response
- **RAG**: PDF input → Unstructured parsing → Smart chunking → AI summarization → Vector embedding → Searchable database
- **Streamlit RAG**: Multiple PDF uploads → Batch processing → Vector store updates → Interactive chat → Multimodal responses

## Key Dependencies

- **LangGraph/LangChain**: Agent framework and document processing
- **OpenAI**: LLM (GPT-4o) and embeddings (text-embedding-3-small)
- **Tavily**: Web search integration
- **Unstructured.io**: Advanced PDF parsing with multimodal support
- **ChromaDB**: Vector database for RAG
- **Streamlit**: Web interface framework
- **System dependencies**: poppler, tesseract, libmagic (for document processing)

## Running the Code

### LangGraph Agent
```bash
python server.py
```

### RAG System (Jupyter Notebook)
- Open `multi-model-rag.ipynb` in Jupyter
- Install system dependencies first (poppler, tesseract, libmagic)
- Run cells sequentially for complete pipeline

### Streamlit RAG Application
```bash
# Install dependencies
pip install -r requirements.txt

# Install system dependencies (macOS)
brew install poppler tesseract libmagic

# Run the application
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

## Environment Variables

Required in `.env`:
- `OPENAI_API_KEY`: OpenAI API access
- `TAVILY_API_KEY`: Web search functionality
- `LANGSMITH_*`: Optional tracing configuration

## Data Structure

- `docs/`: Documents for RAG processing (contains sample PDF)
- `dbv1/chroma_db/`: ChromaDB vector store persistence
- `test_files/`: Sample documents for testing different file formats
- Streamlit app stores all data in memory and vector database (no JSON files)

## Development Notes

- The RAG system uses "hi_res" strategy for maximum PDF parsing accuracy
- AI-enhanced summarization handles mixed content (text, tables, images)
- Vector search uses cosine similarity
- Memory checkpointing enables conversation continuity
- Async implementation supports concurrent operations