import streamlit as st
import os
import json
import tempfile
import shutil
import sqlite3
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
import asyncio
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Document processing imports - LlamaParse
from llama_parse import LlamaParse
from llama_index.core.schema import Document as LlamaDocument

# LangChain imports
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from dotenv import load_dotenv

# Standard library imports
from typing import Annotated, TypedDict, List, Dict, Any
from pydantic import BaseModel, Field

# LangGraph imports (direct imports to avoid __init__.py issues)
from langgraph.constants import END, START
from langgraph.graph.state import StateGraph
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage

# Load environment variables
load_dotenv()

# Database paths
SESSIONS_DB_PATH = "sessions_metadata.db"  # Session metadata and messages

# Initialize session database
def init_session_metadata_db():
    """Initialize lightweight database for session UI metadata only"""
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()

    # Minimal sessions table (just for UI display)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS session_metadata (
            thread_id TEXT PRIMARY KEY,
            title TEXT,
            created_at TIMESTAMP,
            updated_at TIMESTAMP,
            is_active BOOLEAN DEFAULT 1
        )
    """)

    # Messages table for conversation history
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS thread_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            position INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (thread_id) REFERENCES session_metadata(thread_id)
        )
    """)

    # Index for faster message retrieval
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_thread_messages_thread_id
        ON thread_messages(thread_id, position)
    """)

    conn.commit()
    conn.close()

# Initialize on import
init_session_metadata_db()

# Configure Streamlit page
st.set_page_config(
    page_title="Multi-Modal RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "processing_status" not in st.session_state:
    st.session_state.processing_status = ""
if "bm25_retriever" not in st.session_state:
    st.session_state.bm25_retriever = None
if "ensemble_retriever" not in st.session_state:
    st.session_state.ensemble_retriever = None
if "db_loaded" not in st.session_state:
    st.session_state.db_loaded = False
if "enable_validation" not in st.session_state:
    st.session_state.enable_validation = False  # Disable by default for speed
if "use_fast_model" not in st.session_state:
    st.session_state.use_fast_model = False  # Use GPT-4o-mini for simple queries
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

# Simplified Session Management (Metadata Only)
def create_new_thread() -> str:
    """Create a new conversation thread"""
    thread_id = str(uuid.uuid4())
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()

    now = datetime.now().isoformat()
    cursor.execute("""
        INSERT INTO session_metadata (thread_id, title, created_at, updated_at)
        VALUES (?, ?, ?, ?)
    """, (thread_id, "New Chat", now, now))

    conn.commit()
    conn.close()

    return thread_id

def get_thread_title(thread_id: str) -> str:
    """Get thread title"""
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT title FROM session_metadata WHERE thread_id = ?", (thread_id,))
    result = cursor.fetchone()
    conn.close()
    return result[0] if result else "Unknown Session"

def update_thread_title(thread_id: str, first_message: str):
    """Update thread title from first message"""
    title = first_message[:50] + "..." if len(first_message) > 50 else first_message

    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE session_metadata
        SET title = ?, updated_at = ?
        WHERE thread_id = ?
    """, (title, datetime.now().isoformat(), thread_id))
    conn.commit()
    conn.close()

def update_thread_timestamp(thread_id: str):
    """Update thread's last activity timestamp"""
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE session_metadata
        SET updated_at = ?
        WHERE thread_id = ?
    """, (datetime.now().isoformat(), thread_id))
    conn.commit()
    conn.close()

def get_all_threads() -> List[Dict]:
    """Get all active threads ordered by most recent"""
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT thread_id, title, created_at, updated_at
        FROM session_metadata
        WHERE is_active = 1
        ORDER BY updated_at DESC
    """)

    threads = []
    for row in cursor.fetchall():
        threads.append({
            "thread_id": row[0],
            "title": row[1],
            "created_at": row[2],
            "updated_at": row[3]
        })

    conn.close()
    return threads

def deactivate_thread(thread_id: str):
    """Mark thread as inactive"""
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("UPDATE session_metadata SET is_active = 0 WHERE thread_id = ?", (thread_id,))
    conn.commit()
    conn.close()

def save_messages_to_db(thread_id: str, messages: List[BaseMessage]):
    """Save messages to our simple messages table"""
    conn = sqlite3.connect(SESSIONS_DB_PATH)
    cursor = conn.cursor()

    # First, clear existing messages for this thread
    cursor.execute("DELETE FROM thread_messages WHERE thread_id = ?", (thread_id,))

    # Save all messages
    for idx, msg in enumerate(messages):
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        cursor.execute("""
            INSERT INTO thread_messages (thread_id, role, content, position)
            VALUES (?, ?, ?, ?)
        """, (thread_id, role, msg.content, idx))

    conn.commit()
    conn.close()

def get_conversation_history(thread_id: str) -> List[BaseMessage]:
    """Get conversation history from our database"""
    try:
        conn = sqlite3.connect(SESSIONS_DB_PATH)
        cursor = conn.cursor()

        cursor.execute("""
            SELECT role, content
            FROM thread_messages
            WHERE thread_id = ?
            ORDER BY position ASC
        """, (thread_id,))

        messages = []
        for row in cursor.fetchall():
            role, content = row
            if role == "user":
                messages.append(HumanMessage(content=content))
            else:
                messages.append(AIMessage(content=content))

        conn.close()
        return messages
    except Exception as e:
        return []

def summarize_messages_for_context(messages: List[BaseMessage]) -> str:
    """Summarize old messages to save tokens"""
    if len(messages) <= 6:
        # Return all messages if conversation is short
        context = "PREVIOUS CONVERSATION:\n\n"
        for msg in messages:
            role = "USER" if isinstance(msg, HumanMessage) else "ASSISTANT"
            context += f"{role}: {msg.content}\n\n"
        return context

    # Summarize old messages, keep recent ones verbatim
    old_messages = messages[:-4]
    recent_messages = messages[-4:]

    try:
        # Build text from old messages
        old_conversation = ""
        for msg in old_messages:
            role = "USER" if isinstance(msg, HumanMessage) else "ASSISTANT"
            old_conversation += f"{role}: {msg.content}\n\n"

        # Summarize using GPT-4o-mini
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        summary_prompt = f"""Summarize this conversation history concisely:

{old_conversation}

Provide a brief summary (2-4 sentences) preserving key facts and context."""

        summary = llm.invoke([HumanMessage(content=summary_prompt)])

        # Build final context
        context = f"CONVERSATION SUMMARY:\n{summary.content}\n\n"
        context += "RECENT MESSAGES:\n\n"

        for msg in recent_messages:
            role = "USER" if isinstance(msg, HumanMessage) else "ASSISTANT"
            context += f"{role}: {msg.content}\n\n"

        return context

    except Exception as e:
        st.warning(f"Could not summarize: {e}")
        # Fallback: just use recent messages
        context = "RECENT MESSAGES:\n\n"
        for msg in recent_messages:
            role = "USER" if isinstance(msg, HumanMessage) else "ASSISTANT"
            context += f"{role}: {msg.content}\n\n"
        return context

# Query complexity detection
class QueryComplexity(BaseModel):
    """Assessment of query complexity"""
    is_complex: bool = Field(description="True if query needs decomposition, False if simple")
    complexity_reason: str = Field(description="Brief explanation of complexity assessment")
    suggested_approach: str = Field(description="Recommended processing approach")

# Pydantic models for structured output
class QueryDecomposition(BaseModel):
    """Structured output for query decomposition"""
    sub_queries: List[str] = Field(
        description="List of 2-4 focused sub-questions that break down the original complex query"
    )
    reasoning: str = Field(
        description="Brief explanation of how the sub-queries help answer the original question"
    )

class AnswerValidation(BaseModel):
    """Structured output for answer validation"""
    is_valid: bool = Field(description="True if the answer demonstrates correct logical reasoning")
    validation_issues: List[str] = Field(description="List of specific issues found (empty if valid)")
    correct_reasoning: str = Field(description="The correct logical reasoning if issues were found")

# LangGraph State with Messages (for memory)
class QueryProcessingState(TypedDict):
    messages: Annotated[List[BaseMessage], "Conversation history"]
    original_query: str
    complexity_assessment: QueryComplexity
    decomposition: QueryDecomposition
    retrieved_docs: List[Document]
    final_answer: str
    validation_result: AnswerValidation
    regeneration_attempts: int

# LangGraph Nodes
def assess_query_complexity_node(state: QueryProcessingState):
    """Determine if query needs decomposition or can be handled simply"""
    query = state["original_query"]

    # Use faster model for complexity assessment
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(QueryComplexity)

    prompt = f"""Assess whether this query is simple or complex:

Query: "{query}"

A query is COMPLEX if it:
- Asks multiple questions in one
- Requires information from different topics/aspects
- Uses words like "and", "also", "compare", "contrast", "both"
- Asks for comprehensive analysis or multiple steps
- Requires synthesis of different types of information

A query is SIMPLE if it:
- Asks one focused question
- Seeks specific information about one topic
- Can be answered with direct retrieval
- Is factual and straightforward

Assess this query and recommend the processing approach."""

    assessment = structured_llm.invoke([HumanMessage(content=prompt)])
    return {"complexity_assessment": assessment}

def decompose_query_node(state: QueryProcessingState):
    """Decompose complex query using structured output"""
    original_query = state["original_query"]

    # Use faster model for query decomposition
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(QueryDecomposition)

    prompt = f"""Break down this complex question into 2-4 simpler, focused sub-questions.

Original Question: {original_query}

Guidelines:
- Each sub-question should focus on a specific aspect
- Sub-questions should be self-contained and searchable
- Avoid redundancy between sub-questions
- Keep sub-questions concise and clear

Provide the sub-queries and reasoning for how they help answer the original question."""

    decomposition = structured_llm.invoke([HumanMessage(content=prompt)])
    return {"decomposition": decomposition}

def simple_search_node(state: QueryProcessingState):
    """Perform simple hybrid search for straightforward queries"""
    query = state["original_query"]
    ensemble_retriever = st.session_state.ensemble_retriever

    if not ensemble_retriever:
        # Fallback to vector search if hybrid not available
        if st.session_state.vectorstore:
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
            docs = retriever.invoke(query)
            return {"retrieved_docs": docs}
        return {"retrieved_docs": []}

    # Use EnsembleRetriever for true hybrid search (BM25 + Vector with RRF)
    docs = ensemble_retriever.invoke(query)
    return {"retrieved_docs": docs[:3]}  # Limit for simple queries (reduced from 5)

def hybrid_search_node(state: QueryProcessingState):
    """Perform comprehensive hybrid search for complex queries with sub-queries (parallelized)"""
    decomposition = state["decomposition"]
    ensemble_retriever = st.session_state.ensemble_retriever

    if not ensemble_retriever:
        # Fallback to vector search if hybrid not available
        if st.session_state.vectorstore:
            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 6})
            docs = retriever.invoke(state["original_query"])
            return {"retrieved_docs": docs}
        return {"retrieved_docs": []}

    all_docs = []
    seen_docs = set()

    # Combine original query and all sub-queries for parallel search
    all_queries = [state["original_query"]] + decomposition.sub_queries

    # Parallel search using ThreadPoolExecutor
    def search_query(query):
        """Helper function to search a single query"""
        try:
            return ensemble_retriever.invoke(query)
        except Exception as e:
            st.warning(f"Error retrieving for query '{query}': {e}")
            return []

    # Execute all searches in parallel (reduced workers for faster startup)
    with ThreadPoolExecutor(max_workers=min(len(all_queries), 3)) as executor:
        # Submit all search tasks
        future_to_query = {executor.submit(search_query, query): query for query in all_queries}

        # Collect results as they complete
        for future in as_completed(future_to_query):
            query = future_to_query[future]
            try:
                docs = future.result()
                for doc in docs:
                    doc_id = f"{doc.metadata.get('source_file', '')}_{doc.metadata.get('chunk_id', 0)}"
                    if doc_id not in seen_docs:
                        all_docs.append(doc)
                        seen_docs.add(doc_id)
            except Exception as e:
                st.warning(f"Error processing results for query '{query}': {e}")

    return {"retrieved_docs": all_docs[:5]}  # Limit for faster processing (reduced from 8)

def route_after_complexity_assessment(state: QueryProcessingState):
    """Route to appropriate processing based on complexity"""
    assessment = state["complexity_assessment"]

    if assessment.is_complex:
        return "decompose_query"
    else:
        return "simple_search"

def route_after_search_type(state: QueryProcessingState):
    """Route to answer generation after search"""
    return "generate_answer"

def route_after_validation(state: QueryProcessingState):
    """Route based on validation result"""
    validation = state.get("validation_result")
    attempts = state.get("regeneration_attempts", 0)
    max_attempts = 2

    if validation and not validation.is_valid and attempts < max_attempts:
        return "regenerate_answer"
    else:
        if validation and not validation.is_valid and attempts >= max_attempts:
            st.error(f"❌ Maximum validation attempts ({max_attempts}) reached. Returning answer with validation warnings.")
        elif validation and validation.is_valid and attempts > 0:
            st.success(f"✅ Answer validated and corrected successfully (attempt {attempts + 1})")
        return END

def generate_answer_node(state: QueryProcessingState):
    """Generate answer based on query type and retrieved documents"""
    original_query = state["original_query"]
    assessment = state["complexity_assessment"]
    retrieved_docs = state["retrieved_docs"]

    if not retrieved_docs:
        return {"final_answer": "I don't have enough information to answer that question based on the provided documents."}

    if assessment.is_complex and state.get("decomposition"):
        # Use comprehensive answer for complex queries
        answer = generate_final_answer_with_decomposition(retrieved_docs, original_query, state["decomposition"])
    else:
        # Use simple answer for straightforward queries
        answer = generate_final_answer(retrieved_docs, original_query)

    return {"final_answer": answer}

def validate_answer_node(state: QueryProcessingState):
    """Validate the logical correctness of the generated answer"""
    query = state["original_query"]
    answer = state["final_answer"]
    retrieved_docs = state["retrieved_docs"]

    validation = validate_answer_logic(query, answer, retrieved_docs)

    # Display validation status
    if not validation.is_valid:
        current_attempt = state.get("regeneration_attempts", 0)
        st.warning(f"⚠️ Validation found issues (attempt {current_attempt + 1}): {', '.join(validation.validation_issues)}")

    return {"validation_result": validation}

def regenerate_answer_node(state: QueryProcessingState):
    """Regenerate answer with correction guidance"""
    original_query = state["original_query"]
    assessment = state["complexity_assessment"]
    retrieved_docs = state["retrieved_docs"]
    validation = state["validation_result"]
    attempts = state.get("regeneration_attempts", 0) + 1

    if assessment.is_complex and state.get("decomposition"):
        # Regenerate with decomposition
        answer = generate_final_answer_with_decomposition(
            retrieved_docs,
            original_query,
            state["decomposition"],
            is_regeneration=True,
            attempt_number=attempts,
            validation_feedback=validation
        )
    else:
        # Regenerate simple answer
        answer = generate_final_answer(
            retrieved_docs,
            original_query,
            is_regeneration=True,
            attempt_number=attempts,
            validation_feedback=validation
        )

    return {"final_answer": answer, "regeneration_attempts": attempts}

def generate_final_answer_with_decomposition(chunks, query, decomposition, is_regeneration=False, attempt_number=1, validation_feedback=None, stream=False, conversation_context=None):
    """Generate comprehensive answer considering the query decomposition with optional streaming and conversation context"""
    try:
        # Use fast model if enabled (for complex queries without images)
        has_images = any(
            "original_content" in chunk.metadata and
            json.loads(chunk.metadata["original_content"]).get("images_base64", [])
            for chunk in chunks
        )

        # Use GPT-4o-mini for text-only queries if fast mode enabled
        use_mini = st.session_state.get("use_fast_model", False) and not has_images
        model = "gpt-4o-mini" if use_mini else "gpt-4o"

        llm = ChatOpenAI(model=model, temperature=0, streaming=stream)

        prompt_text = ""

        # Add conversation context if available
        if conversation_context:
            prompt_text += f"""{conversation_context}
---

Based on the conversation history above and the following documents, please answer this question comprehensively.

If this question refers to previous messages, use the conversation history to understand the context.

Original Question: {query}

"""
        else:
            prompt_text += f"""Based on the following documents, please answer this question comprehensively.

Original Question: {query}

"""

        prompt_text += f"""

Query Analysis: {decomposition.reasoning}

Sub-questions to address:
"""
        for i, sub_q in enumerate(decomposition.sub_queries, 1):
            prompt_text += f"{i}. {sub_q}\n"

        prompt_text += """
CRITICAL INSTRUCTIONS FOR LOGICAL REASONING:
1. If any sub-question involves numerical comparisons or conditions, show step-by-step reasoning
2. Pay careful attention to precise language:
   - "more than X" means > X (strictly greater)
   - "at least X" means >= X (greater than or equal)
   - "less than X" means < X (strictly less)
   - "exceed by more than N" means difference > N (NOT >= N)
3. For conditional statements, explicitly verify if the condition is met BEFORE drawing conclusions
4. Show your mathematical reasoning clearly for each sub-question

IMPORTANT - OUTPUT FORMATTING:
- DO NOT include "Query Analysis", "Sub-question 1", or any meta-commentary about the analysis process
- DO NOT repeat the sub-questions in your answer
- Provide ONLY the direct answer to the original question with your reasoning
- The user should see only the final answer, not the internal decomposition process

CONTENT TO ANALYZE:
"""

        for i, chunk in enumerate(chunks):
            prompt_text += f"--- Document {i+1} (from {chunk.metadata.get('source_file', 'unknown')}) ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt_text += f"Table {j+1}:\n{table}\n\n"

        if is_regeneration and validation_feedback:
            # Add correction guidance for regeneration
            prompt_text += f"""
IMPORTANT - PREVIOUS ANSWER HAD LOGICAL ERRORS (Attempt {attempt_number}):
Issues found: {', '.join(validation_feedback.validation_issues)}

Correct reasoning: {validation_feedback.correct_reasoning}

Please be extra careful with:
- Exact interpretation of comparison operators (>, >=, <, <=, =)
- Precise language interpretation ("more than" vs "at least")
- Step-by-step verification of conditions
- Mathematical accuracy in comparisons

"""

        prompt_text += """
IMPORTANT - Format mathematical formulas using LaTeX notation:
- For inline math, use single dollar signs: $E = mc^2$
- For display math (centered equations), use double dollar signs: $$E = mc^2$$
- Example: The uncertainty principle is $$\\Delta x \\cdot \\Delta p \\geq \\frac{h}{4\\pi}$$

Please provide a direct, comprehensive answer that:
1. Answers the ORIGINAL question directly (not the sub-questions explicitly)
2. Shows your step-by-step reasoning and calculations
3. Synthesizes information from multiple sources
4. Uses specific details from the documents
5. Shows explicit logical verification for any conditions or comparisons
6. Does NOT mention sub-questions or the decomposition process

Format your answer as if you're directly answering the user's original question, integrating all necessary information naturally.

ANSWER:"""

        message_content = [{"type": "text", "text": prompt_text}]

        # Add images if available
        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                images_base64 = original_data.get("images_base64", [])
                for image_base64 in images_base64:
                    message_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                    })

        message = HumanMessage(content=message_content)

        if stream:
            # Return streaming generator
            return llm.stream([message])
        else:
            response = llm.invoke([message])
            return response.content

    except Exception as e:
        st.error(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

# Create LangGraph workflow
def create_adaptive_query_workflow():
    """Create LangGraph workflow"""
    workflow = StateGraph(QueryProcessingState)

    # Add nodes
    workflow.add_node("assess_complexity", assess_query_complexity_node)
    workflow.add_node("decompose_query", decompose_query_node)
    workflow.add_node("simple_search", simple_search_node)
    workflow.add_node("hybrid_search", hybrid_search_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("validate_answer", validate_answer_node)
    workflow.add_node("regenerate_answer", regenerate_answer_node)

    # Define workflow with conditional routing
    workflow.set_entry_point("assess_complexity")

    # Conditional routing after complexity assessment
    workflow.add_conditional_edges(
        "assess_complexity",
        route_after_complexity_assessment,
        {
            "decompose_query": "decompose_query",
            "simple_search": "simple_search"
        }
    )

    # Routes from decomposition and searches
    workflow.add_edge("decompose_query", "hybrid_search")
    workflow.add_edge("simple_search", "generate_answer")
    workflow.add_edge("hybrid_search", "generate_answer")

    # Add validation flow (only if enabled)
    if st.session_state.get("enable_validation", False):
        workflow.add_edge("generate_answer", "validate_answer")

        # Conditional routing after validation
        workflow.add_conditional_edges(
            "validate_answer",
            route_after_validation,
            {
                "regenerate_answer": "regenerate_answer",
                END: END
            }
        )

        # After regeneration, validate again
        workflow.add_edge("regenerate_answer", "validate_answer")
    else:
        # Skip validation - go directly to END
        workflow.add_edge("generate_answer", END)

    # Compile workflow
    return workflow.compile()

def process_query_with_adaptive_workflow(query: str) -> str:
    """Process query using adaptive LangGraph workflow"""
    if not st.session_state.vectorstore and not st.session_state.ensemble_retriever:
        return "Please upload and process some documents first."

    workflow = create_adaptive_query_workflow()

    initial_state = {
        "original_query": query,
        "complexity_assessment": None,
        "decomposition": None,
        "retrieved_docs": [],
        "final_answer": "",
        "validation_result": None,
        "regeneration_attempts": 0
    }

    try:
        with st.spinner("🤔 Analyzing query..."):
            result = workflow.invoke(initial_state)

        # Display analysis for transparency
        if result.get("complexity_assessment"):
            assessment = result["complexity_assessment"]

            with st.expander("🧠 Query Analysis", expanded=False):
                st.write("**Query:**", query)

                # Show search method
                search_method = "🔍 **Search Method:** Hybrid (Dense Vector + Sparse BM25 with RRF)"
                if not st.session_state.ensemble_retriever:
                    search_method = "🔍 **Search Method:** Dense Vector Only (Fallback)"
                st.write(search_method)

                if assessment.is_complex:
                    st.write("🔄 **Complexity:** Complex - Using decomposition + hybrid search")
                    st.write("**Reason:**", assessment.complexity_reason)

                    if result.get("decomposition"):
                        st.write("**Sub-queries:**")
                        for i, sub_q in enumerate(result["decomposition"].sub_queries, 1):
                            st.write(f"{i}. {sub_q}")
                else:
                    st.write("⚡ **Complexity:** Simple - Direct hybrid search")
                    st.write("**Reason:**", assessment.complexity_reason)

                st.write(f"**Documents retrieved:** {len(result.get('retrieved_docs', []))}")
                if st.session_state.ensemble_retriever:
                    st.write("📊 **Retrieval Balance:** 40% BM25 (keyword) + 60% Vector (semantic)")

        return result.get("final_answer", "Failed to generate answer.")

    except Exception as e:
        st.error(f"Error in adaptive query processing: {e}")
        return "Sorry, I encountered an error while processing your query."

def get_file_type(file_name: str) -> str:
    """Determine file type from extension"""
    extension = Path(file_name).suffix.lower()
    return extension

def partition_document(file_path: str, file_name: str):
    """Extract elements from various document types using LlamaParse"""
    st.session_state.processing_status = f"📄 Parsing document with LlamaParse: {file_name}"

    try:
        # Initialize LlamaParse with API key from environment
        parser = LlamaParse(
            api_key=os.getenv("LLAMA_CLOUD_API_KEY"),
            result_type="markdown",  # Get markdown with tables
            parsing_instruction="Extract text, tables, and images. Preserve table structure in markdown format.",
            language="en",
            gpt4o_mode=False,  # Use balanced mode (0.3 cents/page)
            verbose=True
        )

        # Parse the document
        documents = parser.load_data(file_path)

        st.session_state.processing_status = f"✅ Parsed {len(documents)} pages from {file_name}"
        return documents

    except Exception as e:
        st.error(f"Error processing {file_name} with LlamaParse: {e}")
        st.info("💡 Make sure LLAMA_CLOUD_API_KEY is set in your .env file")
        return []

def create_chunks_by_title(documents):
    """Create intelligent chunks from LlamaParse documents"""
    st.session_state.processing_status = "🔨 Creating smart chunks..."

    chunks = []
    for doc in documents:
        # Get markdown content
        text = doc.text

        # Split by markdown headers to create semantic chunks
        sections = []
        current_section = ""

        for line in text.split('\n'):
            # Check if line is a header
            if line.startswith('#'):
                if current_section.strip():
                    sections.append(current_section.strip())
                current_section = line + '\n'
            else:
                current_section += line + '\n'

                # If chunk gets too big, split it
                if len(current_section) > 3000:
                    sections.append(current_section.strip())
                    current_section = ""

        # Add last section
        if current_section.strip():
            sections.append(current_section.strip())

        # Create LlamaDocument objects for each chunk
        for i, section in enumerate(sections):
            chunk_doc = LlamaDocument(
                text=section,
                metadata={
                    **doc.metadata,
                    'chunk_id': i,
                    'source_page': doc.metadata.get('page_label', 'unknown')
                }
            )
            chunks.append(chunk_doc)

    st.session_state.processing_status = f"✅ Created {len(chunks)} chunks"
    return chunks

def separate_content_types(chunk):
    """Analyze what types of content are in a chunk (markdown-based)"""
    content_data = {
        'text': chunk.text,
        'tables': [],
        'images': [],
        'types': ['text']
    }

    # Check for markdown tables
    if '|' in chunk.text and '---' in chunk.text:
        content_data['types'].append('table')
        # Extract tables from markdown
        lines = chunk.text.split('\n')
        current_table = []
        in_table = False

        for line in lines:
            if '|' in line:
                in_table = True
                current_table.append(line)
            elif in_table and current_table:
                # Convert markdown table to HTML for compatibility
                table_md = '\n'.join(current_table)
                content_data['tables'].append(table_md)
                current_table = []
                in_table = False

        # Add last table if exists
        if current_table:
            table_md = '\n'.join(current_table)
            content_data['tables'].append(table_md)

    # Check for images (LlamaParse includes image references in markdown)
    if '![' in chunk.text or 'image' in chunk.text.lower():
        content_data['types'].append('image')

    content_data['types'] = list(set(content_data['types']))
    return content_data

def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Create AI-enhanced summary for mixed content"""
    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        prompt_text = f"""You are creating a searchable description for document content retrieval.

        CONTENT TO ANALYZE:
        TEXT CONTENT:
        {text}

        """

        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i+1}:\n{table}\n\n"

        prompt_text += """
        YOUR TASK:
        Generate a comprehensive, searchable description that covers:

        1. Key facts, numbers, and data points from text and tables
        2. Main topics and concepts discussed
        3. Questions this content could answer
        4. Visual content analysis (charts, diagrams, patterns in images)
        5. Alternative search terms users might use

        Make it detailed and searchable - prioritize findability over brevity.

        SEARCHABLE DESCRIPTION:"""

        message_content = [{"type": "text", "text": prompt_text}]

        for image_base64 in images:
            message_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
            })

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])

        return response.content

    except Exception as e:
        st.error(f"AI summary failed: {e}")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary

def summarise_chunks(chunks, file_name):
    """Process all chunks with AI Summaries"""
    st.session_state.processing_status = f"🧠 Processing chunks with AI for {file_name}..."

    langchain_documents = []
    total_chunks = len(chunks)

    progress_bar = st.progress(0)

    for i, chunk in enumerate(chunks):
        current_chunk = i + 1
        progress_bar.progress(current_chunk / total_chunks)
        st.session_state.processing_status = f"Processing chunk {current_chunk}/{total_chunks} from {file_name}"

        content_data = separate_content_types(chunk)

        if content_data['tables'] or content_data['images']:
            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data['text'],
                    content_data['tables'],
                    content_data['images']
                )
            except Exception as e:
                st.warning(f"AI summary failed for chunk {current_chunk}: {e}")
                enhanced_content = content_data['text']
        else:
            enhanced_content = content_data['text']

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "source_file": file_name,
                "chunk_id": current_chunk,
                "original_content": json.dumps({
                    "raw_text": content_data['text'],
                    "tables_html": content_data['tables'],
                    "images_base64": content_data['images']
                })
            }
        )

        langchain_documents.append(doc)

    progress_bar.progress(1.0)
    st.session_state.processing_status = f"✅ Processed {len(langchain_documents)} chunks from {file_name}"
    return langchain_documents

def load_persisted_database(persist_directory="dbv1/chroma_db"):
    """Load persisted ChromaDB if it exists"""
    if not os.path.exists(persist_directory):
        return None

    try:
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"}
        )

        # Check if vectorstore has any documents
        collection = vectorstore._collection
        if collection.count() > 0:
            st.success(f"✅ Loaded persisted database with {collection.count()} documents from {persist_directory}")

            # Get all documents for BM25
            all_docs = vectorstore.get()
            if all_docs and all_docs['documents']:
                # Reconstruct Document objects for BM25
                documents = []
                for i, doc_text in enumerate(all_docs['documents']):
                    metadata = all_docs['metadatas'][i] if all_docs.get('metadatas') else {}
                    documents.append(Document(page_content=doc_text, metadata=metadata))

                # Create BM25 retriever
                bm25_retriever = BM25Retriever.from_documents(documents)
                bm25_retriever.k = 4
                st.session_state.bm25_retriever = bm25_retriever

                # Create vector retriever
                vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

                # Create ensemble retriever
                ensemble_retriever = EnsembleRetriever(
                    retrievers=[bm25_retriever, vector_retriever],
                    weights=[0.4, 0.6]
                )
                st.session_state.ensemble_retriever = ensemble_retriever

            return vectorstore
        else:
            return None
    except Exception as e:
        st.warning(f"Could not load persisted database: {e}")
        return None

def create_hybrid_retrieval_system(documents, persist_directory="dbv1/chroma_db"):
    """Create hybrid retrieval system with dense (vector) + sparse (BM25) search"""
    st.session_state.processing_status = "🔮 Creating hybrid retrieval system (Dense + Sparse)..."

    # 1. Create dense vector store (existing functionality)
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    if st.session_state.vectorstore is None:
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
            persist_directory=persist_directory
        )
        st.session_state.vectorstore = vectorstore
    else:
        vectorstore = st.session_state.vectorstore
        vectorstore.add_documents(documents)

    # 2. Create BM25 sparse retriever
    # Extract texts for BM25
    all_documents = []
    if st.session_state.bm25_retriever is not None:
        # Get existing documents from BM25 retriever
        all_documents.extend(st.session_state.bm25_retriever.docs)

    # Add new documents
    all_documents.extend(documents)

    # Create BM25 retriever with all documents
    bm25_retriever = BM25Retriever.from_documents(all_documents)
    bm25_retriever.k = 4  # Number of docs to retrieve from BM25

    st.session_state.bm25_retriever = bm25_retriever

    # 3. Create dense vector retriever
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # 4. Create EnsembleRetriever (Hybrid Search with RRF)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6]  # 40% BM25 (sparse), 60% vector (dense)
    )

    st.session_state.ensemble_retriever = ensemble_retriever

    st.session_state.processing_status = "✅ Hybrid retrieval system created successfully"
    return vectorstore

def validate_answer_logic(query: str, answer: str, context_docs: List[Document]) -> AnswerValidation:
    """Validate the logical correctness of the answer"""
    try:
        # Use faster model for validation
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        structured_llm = llm.with_structured_output(AnswerValidation)

        # Extract context text for validation
        context_text = ""
        for i, doc in enumerate(context_docs[:3]):  # Use top 3 docs for validation
            if "original_content" in doc.metadata:
                original_data = json.loads(doc.metadata["original_content"])
                context_text += f"Document {i+1}:\n{original_data.get('raw_text', '')[:1000]}\n\n"
            else:
                context_text += f"Document {i+1}:\n{doc.page_content[:1000]}\n\n"

        validation_prompt = f"""You are a logical reasoning validator. Your job is to verify if an answer demonstrates correct logical reasoning, especially for:

1. **Mathematical Comparisons**: Distinguish between >, >=, <, <=, =
2. **Conditional Logic**: "more than X" means > X, NOT >= X
3. **Precise Language**: "exceed by more than 5" means difference > 5, NOT >= 5
4. **Step-by-Step Verification**: Check if all conditions are properly evaluated

ORIGINAL QUESTION:
{query}

CONTEXT FROM DOCUMENTS:
{context_text}

ANSWER TO VALIDATE:
{answer}

CRITICAL VALIDATION RULES:
- If the answer involves numerical comparisons (>, <, >=, <=), verify the logic is EXACT
- If conditions involve "more than", "less than", "at least", check the operator is correct
- If the answer makes a conclusion based on a condition, verify that condition is actually met
- Check for off-by-one errors in threshold comparisons

Identify ANY logical errors, especially:
- Confusing "more than X" (> X) with "at least X" (>= X)
- Incorrect inequality operators
- Conditions that are stated but not actually met
- Mathematical errors in comparisons

If you find issues, provide the CORRECT reasoning."""

        validation = structured_llm.invoke([HumanMessage(content=validation_prompt)])
        return validation

    except Exception as e:
        st.warning(f"Validation check failed: {e}")
        # Return a default valid response if validation itself fails
        return AnswerValidation(
            is_valid=True,
            validation_issues=[],
            correct_reasoning=""
        )

def generate_final_answer(chunks, query, is_regeneration=False, attempt_number=1, validation_feedback=None, stream=False, conversation_context=None):
    """Generate final answer using multimodal content with optional streaming and conversation context"""
    try:
        # Use fast model if enabled (for simple queries without images)
        has_images = any(
            "original_content" in chunk.metadata and
            json.loads(chunk.metadata["original_content"]).get("images_base64", [])
            for chunk in chunks
        )

        # Use GPT-4o-mini for simple text-only queries if fast mode enabled
        use_mini = st.session_state.get("use_fast_model", False) and not has_images
        model = "gpt-4o-mini" if use_mini else "gpt-4o"

        llm = ChatOpenAI(model=model, temperature=0, streaming=stream)

        prompt_text = ""

        # Add conversation context if available
        if conversation_context:
            prompt_text += f"""{conversation_context}
---

Based on the conversation history above and the following documents, please answer this question: {query}

If this question refers to previous messages (using words like "it", "that", "this", etc.), use the conversation history to understand the context.

"""
        else:
            prompt_text += f"""Based on the following documents, please answer this question: {query}

"""

        prompt_text += """

CRITICAL INSTRUCTIONS FOR LOGICAL REASONING:
1. If the question involves numerical comparisons or conditions, show your step-by-step reasoning
2. Pay careful attention to precise language:
   - "more than X" means > X (strictly greater)
   - "at least X" means >= X (greater than or equal)
   - "less than X" means < X (strictly less)
   - "exceed by more than N" means difference > N (NOT >= N)
3. For conditional statements, explicitly verify if the condition is met BEFORE drawing conclusions
4. Show your mathematical reasoning clearly

CONTENT TO ANALYZE:
"""

        for i, chunk in enumerate(chunks):
            prompt_text += f"--- Document {i+1} (from {chunk.metadata.get('source_file', 'unknown')}) ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt_text += f"Table {j+1}:\n{table}\n\n"

            prompt_text += "\n"

        if is_regeneration and validation_feedback:
            # Add correction guidance for regeneration
            prompt_text += f"""
IMPORTANT - PREVIOUS ANSWER HAD LOGICAL ERRORS (Attempt {attempt_number}):
Issues found: {', '.join(validation_feedback.validation_issues)}

Correct reasoning: {validation_feedback.correct_reasoning}

Please be extra careful with:
- Exact interpretation of comparison operators (>, >=, <, <=, =)
- Precise language interpretation ("more than" vs "at least")
- Step-by-step verification of conditions
- Mathematical accuracy in comparisons

"""

        prompt_text += """
Please provide a clear, comprehensive answer using the text, tables, and images above.

IMPORTANT - Format mathematical formulas using LaTeX notation:
- For inline math, use single dollar signs: $E = mc^2$
- For display math (centered equations), use double dollar signs: $$E = mc^2$$
- Example: The uncertainty principle is $$\\Delta x \\cdot \\Delta p \\geq \\frac{h}{4\\pi}$$

If the question involves conditions, comparisons, or mathematical logic:
1. State the relevant facts/values from the documents
2. Show your step-by-step reasoning
3. Verify conditions explicitly
4. Draw your conclusion

If the documents don't contain sufficient information, say "I don't have enough information to answer that question based on the provided documents."

ANSWER:"""

        message_content = [{"type": "text", "text": prompt_text}]

        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                images_base64 = original_data.get("images_base64", [])

                for image_base64 in images_base64:
                    message_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                    })

        message = HumanMessage(content=message_content)

        if stream:
            # Return streaming generator
            return llm.stream([message])
        else:
            response = llm.invoke([message])
            return response.content

    except Exception as e:
        st.error(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

def process_uploaded_files(uploaded_files):
    """Process multiple uploaded files of various types"""
    all_documents = []

    for uploaded_file in uploaded_files:
        if uploaded_file.name in st.session_state.processed_files:
            st.info(f"File {uploaded_file.name} already processed. Skipping...")
            continue

        # Get file extension to determine suffix
        file_extension = get_file_type(uploaded_file.name)
        if not file_extension:
            file_extension = ".tmp"

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            # Process the file
            elements = partition_document(tmp_file_path, uploaded_file.name)

            if not elements:
                st.warning(f"No content extracted from {uploaded_file.name}")
                continue

            chunks = create_chunks_by_title(elements)
            documents = summarise_chunks(chunks, uploaded_file.name)

            all_documents.extend(documents)
            st.session_state.processed_files.append(uploaded_file.name)
            st.success(f"Successfully processed {uploaded_file.name} ({len(documents)} chunks)")

        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {e}")
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)

    if all_documents:
        # Update hybrid retrieval system
        st.session_state.vectorstore = create_hybrid_retrieval_system(all_documents)
        st.success(f"Added {len(all_documents)} chunks to the hybrid knowledge base (Dense + Sparse search)!")

# Streamlit UI
def main():
    st.title("🤖 Multi-Modal RAG Chatbot with Memory")
    st.markdown("Upload documents and chat with their content using AI-powered retrieval!")

    # Load persisted database on first run
    if not st.session_state.db_loaded:
        persisted_db = load_persisted_database()
        if persisted_db:
            st.session_state.vectorstore = persisted_db
        st.session_state.db_loaded = True

    # Sidebar for file upload and session management
    with st.sidebar:
        st.header("💬 Chat Sessions")

        # Session selector
        all_threads = get_all_threads()

        # New session button
        if st.button("➕ New Session", type="primary"):
            new_thread_id = create_new_thread()
            st.session_state.current_session_id = new_thread_id
            st.session_state.chat_history = []
            st.success("Started new session!")
            st.rerun()

        # Display sessions
        if all_threads:
            st.subheader("Recent Sessions")
            for thread in all_threads[:10]:  # Show last 10 sessions
                thread_title = thread['title']
                thread_id = thread['thread_id']

                col1, col2 = st.columns([4, 1])
                with col1:
                    if st.button(
                        f"📝 {thread_title}",
                        key=f"thread_{thread_id}",
                        help=f"Click to load"
                    ):
                        # Load this thread
                        st.session_state.current_session_id = thread_id

                        # Load messages from LangGraph checkpointer
                        messages = get_conversation_history(thread_id)

                        # Convert to chat history format for UI
                        st.session_state.chat_history = []
                        for msg in messages:
                            if isinstance(msg, HumanMessage):
                                st.session_state.chat_history.append({"role": "user", "content": msg.content})
                            elif isinstance(msg, AIMessage):
                                st.session_state.chat_history.append({"role": "assistant", "content": msg.content})

                        st.rerun()

                with col2:
                    if st.button("🗑️", key=f"del_{thread_id}", help="Delete"):
                        deactivate_thread(thread_id)
                        if st.session_state.current_session_id == thread_id:
                            st.session_state.current_session_id = None
                            st.session_state.chat_history = []
                        st.rerun()

        # Show current session info
        if st.session_state.current_session_id:
            st.divider()
            st.caption(f"**Current Session:** {get_thread_title(st.session_state.current_session_id)}")
            st.caption(f"**Thread ID:** {st.session_state.current_session_id[:8]}...")

        st.divider()

        st.header("📁 Document Upload")

        # Supported file types
        supported_types = ['pdf', 'docx', 'pptx', 'txt', 'md', 'html', 'htm']

        st.info("**Supported file types:**\n"
                "📄 PDF - Portable Document Format\n"
                "📝 DOCX - Microsoft Word\n"
                "📊 PPTX - Microsoft PowerPoint\n"
                "📃 TXT - Plain Text\n"
                "📋 MD - Markdown\n"
                "🌐 HTML - Web Pages")

        uploaded_files = st.file_uploader(
            "Choose document files",
            type=supported_types,
            accept_multiple_files=True,
            help="Upload one or more documents to chat with their content"
        )

        if uploaded_files:
            if st.button("Process Files", type="primary"):
                with st.spinner("Processing files..."):
                    process_uploaded_files(uploaded_files)

        st.divider()

        # Performance settings
        st.subheader("⚙️ Settings")
        st.session_state.enable_validation = st.checkbox(
            "Enable Answer Validation",
            value=st.session_state.enable_validation,
            help="Validates answer logic but adds ~2-3s per query"
        )

        st.session_state.use_fast_model = st.checkbox(
            "🚀 Ultra-Fast Mode (GPT-4o-mini)",
            value=st.session_state.use_fast_model,
            help="Use GPT-4o-mini for all text-only queries. 3-5x faster and cheaper, slightly lower quality."
        )

        st.divider()

        # Show processed files
        if st.session_state.processed_files:
            st.subheader("📋 Processed Files")
            for file_name in st.session_state.processed_files:
                file_type = get_file_type(file_name).upper().replace('.', '')
                emoji = {'PDF': '📄', 'DOCX': '📝', 'PPTX': '📊', 'TXT': '📃', 'MD': '📋', 'HTML': '🌐', 'HTM': '🌐'}.get(file_type, '📄')
                st.write(f"{emoji} {file_name} ({file_type})")

        # Clear button
        if st.button("Clear All Data"):
            # Delete persisted database
            persist_directory = "dbv1/chroma_db"
            if os.path.exists(persist_directory):
                try:
                    shutil.rmtree(persist_directory)
                    st.success(f"🗑️ Deleted persisted database at {persist_directory}")
                except Exception as e:
                    st.error(f"Error deleting persisted database: {e}")

            # Clear session state
            st.session_state.chat_history = []
            st.session_state.vectorstore = None
            st.session_state.bm25_retriever = None
            st.session_state.ensemble_retriever = None
            st.session_state.processed_files = []
            st.session_state.processing_status = ""
            st.session_state.db_loaded = False
            st.rerun()

    # Show processing status
    if st.session_state.processing_status:
        st.info(st.session_state.processing_status)

    # Main chat interface
    if st.session_state.vectorstore is None:
        st.info("👆 Please upload and process some documents to start chatting!")
        return

    st.header("💬 Chat with Your Documents")

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Create thread if doesn't exist
        if not st.session_state.current_session_id:
            st.session_state.current_session_id = create_new_thread()

        # Update thread title with first message
        messages = get_conversation_history(st.session_state.current_session_id)
        if len(messages) == 0:
            update_thread_title(st.session_state.current_session_id, prompt)

        # Add user message to chat history (UI)
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response with streaming
        with st.chat_message("assistant"):
            try:
                # Get conversation history from database
                conversation_messages = get_conversation_history(
                    st.session_state.current_session_id
                )

                # Get summarized context for token optimization
                conversation_context = summarize_messages_for_context(conversation_messages) if conversation_messages else None
                # Create placeholder for streaming response
                response_placeholder = st.empty()
                full_response = ""

                # Prepare initial state with messages for LangGraph memory
                initial_state = {
                    "messages": conversation_messages + [HumanMessage(content=prompt)],  # Add user message
                    "original_query": prompt,
                    "complexity_assessment": None,
                    "decomposition": None,
                    "retrieved_docs": [],
                    "final_answer": "",
                    "validation_result": None,
                    "regeneration_attempts": 0
                }

                # Config for LangGraph with thread_id for memory
                config = {"configurable": {"thread_id": st.session_state.current_session_id}}

                # Run workflow up to answer generation (non-streaming parts)
                with st.spinner("🤔 Analyzing query and retrieving documents..."):
                    # Get complexity and retrieval
                    from langgraph.pregel import Pregel

                    # Manually execute nodes to control streaming
                    state = initial_state.copy()

                    # Step 1: Assess complexity
                    state.update(assess_query_complexity_node(state))
                    assessment = state["complexity_assessment"]

                    # Step 2: Route based on complexity
                    if assessment.is_complex:
                        state.update(decompose_query_node(state))
                        state.update(hybrid_search_node(state))
                    else:
                        state.update(simple_search_node(state))

                    retrieved_docs = state["retrieved_docs"]

                # Display query analysis
                with st.expander("🧠 Query Analysis", expanded=False):
                    st.write("**Query:**", prompt)
                    search_method = "🔍 **Search Method:** Hybrid (Dense Vector + Sparse BM25 with RRF)"
                    if not st.session_state.ensemble_retriever:
                        search_method = "🔍 **Search Method:** Dense Vector Only (Fallback)"
                    st.write(search_method)

                    if assessment.is_complex:
                        st.write("🔄 **Complexity:** Complex - Using decomposition + hybrid search")
                        st.write("**Reason:**", assessment.complexity_reason)
                        if state.get("decomposition"):
                            st.write("**Sub-queries:**")
                            for i, sub_q in enumerate(state["decomposition"].sub_queries, 1):
                                st.write(f"{i}. {sub_q}")
                    else:
                        st.write("⚡ **Complexity:** Simple - Direct hybrid search")
                        st.write("**Reason:**", assessment.complexity_reason)

                    st.write(f"**Documents retrieved:** {len(retrieved_docs)}")
                    if st.session_state.ensemble_retriever:
                        st.write("📊 **Retrieval Balance:** 40% BM25 (keyword) + 60% Vector (semantic)")

                # Step 3: Generate answer with streaming and conversation context
                if not retrieved_docs:
                    full_response = "I don't have enough information to answer that question based on the provided documents."
                    response_placeholder.markdown(full_response)
                else:
                    # Generate streaming response with conversation context
                    if assessment.is_complex and state.get("decomposition"):
                        stream_generator = generate_final_answer_with_decomposition(
                            retrieved_docs, prompt, state["decomposition"],
                            stream=True, conversation_context=conversation_context
                        )
                    else:
                        stream_generator = generate_final_answer(
                            retrieved_docs, prompt, stream=True,
                            conversation_context=conversation_context
                        )

                    # Stream the response
                    for chunk in stream_generator:
                        if hasattr(chunk, 'content'):
                            full_response += chunk.content
                            response_placeholder.markdown(full_response + "▌")

                    # Final response without cursor
                    response_placeholder.markdown(full_response)

                # Save conversation to database
                try:
                    final_messages = conversation_messages + [
                        HumanMessage(content=prompt),
                        AIMessage(content=full_response)
                    ]

                    # Save messages to our database
                    save_messages_to_db(st.session_state.current_session_id, final_messages)

                except Exception as e:
                    st.warning(f"Memory save error: {e}")

                # Update thread timestamp
                update_thread_timestamp(st.session_state.current_session_id)

                # Add assistant response to chat history (UI)
                st.session_state.chat_history.append({"role": "assistant", "content": full_response})

            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {e}"
                st.error(error_msg)
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()