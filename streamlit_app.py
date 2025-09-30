import streamlit as st
import os
import json
import tempfile
from typing import List, Dict, Any
import asyncio
from pathlib import Path

# Document processing imports
from unstructured.partition.pdf import partition_pdf
from unstructured.partition.docx import partition_docx
from unstructured.partition.pptx import partition_pptx
from unstructured.partition.text import partition_text
from unstructured.partition.md import partition_md
from unstructured.partition.html import partition_html
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title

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

# Load environment variables
load_dotenv()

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

# LangGraph State
class QueryProcessingState(TypedDict):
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

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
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

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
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
    return {"retrieved_docs": docs[:5]}  # Limit for simple queries

def hybrid_search_node(state: QueryProcessingState):
    """Perform comprehensive hybrid search for complex queries with sub-queries"""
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

    # Search for original query using hybrid search
    original_docs = ensemble_retriever.invoke(state["original_query"])
    for doc in original_docs:
        doc_id = f"{doc.metadata.get('source_file', '')}_{doc.metadata.get('chunk_id', 0)}"
        if doc_id not in seen_docs:
            all_docs.append(doc)
            seen_docs.add(doc_id)

    # Search for each sub-query using hybrid search
    for sub_query in decomposition.sub_queries:
        try:
            sub_docs = ensemble_retriever.invoke(sub_query)
            for doc in sub_docs:
                doc_id = f"{doc.metadata.get('source_file', '')}_{doc.metadata.get('chunk_id', 0)}"
                if doc_id not in seen_docs:
                    all_docs.append(doc)
                    seen_docs.add(doc_id)
        except Exception as e:
            st.warning(f"Error retrieving for sub-query '{sub_query}': {e}")

    return {"retrieved_docs": all_docs[:8]}  # Limit for comprehensive but manageable results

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

def generate_final_answer_with_decomposition(chunks, query, decomposition, is_regeneration=False, attempt_number=1, validation_feedback=None):
    """Generate comprehensive answer considering the query decomposition"""
    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        prompt_text = f"""Based on the following documents, please answer this question comprehensively.

Original Question: {query}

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
        response = llm.invoke([message])
        return response.content

    except Exception as e:
        st.error(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

# Create LangGraph workflow
def create_adaptive_query_workflow():
    """Create LangGraph workflow that adapts to query complexity with validation"""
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

    # Add validation flow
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
    """Extract elements from various document types using unstructured"""
    st.session_state.processing_status = f"📄 Partitioning document: {file_name}"

    file_type = get_file_type(file_name)

    try:
        if file_type == '.pdf':
            elements = partition_pdf(
                filename=file_path,
                strategy="hi_res",
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                extract_image_block_to_payload=True
            )
        elif file_type == '.docx':
            elements = partition_docx(
                filename=file_path,
                infer_table_structure=True
            )
        elif file_type == '.pptx':
            elements = partition_pptx(
                filename=file_path,
                infer_table_structure=True
            )
        elif file_type in ['.txt', '.text']:
            elements = partition_text(filename=file_path)
        elif file_type in ['.md', '.markdown']:
            elements = partition_md(filename=file_path)
        elif file_type in ['.html', '.htm']:
            elements = partition_html(filename=file_path)
        else:
            # Try auto-detection for other file types
            st.warning(f"Using auto-detection for {file_name}")
            elements = partition(filename=file_path)

    except Exception as e:
        st.error(f"Error processing {file_name}: {e}")
        return []

    st.session_state.processing_status = f"✅ Extracted {len(elements)} elements from {file_name}"
    return elements

def create_chunks_by_title(elements):
    """Create intelligent chunks using title-based strategy"""
    st.session_state.processing_status = "🔨 Creating smart chunks..."

    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500
    )

    st.session_state.processing_status = f"✅ Created {len(chunks)} chunks"
    return chunks

def separate_content_types(chunk):
    """Analyze what types of content are in a chunk"""
    content_data = {
        'text': chunk.text,
        'tables': [],
        'images': [],
        'types': ['text']
    }

    if hasattr(chunk, 'metadata') and hasattr(chunk.metadata, 'orig_elements'):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == 'Table':
                content_data['types'].append('table')
                table_html = getattr(element.metadata, 'text_as_html', element.text)
                content_data['tables'].append(table_html)

            elif element_type == 'Image':
                if hasattr(element, 'metadata') and hasattr(element.metadata, 'image_base64'):
                    content_data['types'].append('image')
                    content_data['images'].append(element.metadata.image_base64)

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

def create_hybrid_retrieval_system(documents):
    """Create hybrid retrieval system with dense (vector) + sparse (BM25) search"""
    st.session_state.processing_status = "🔮 Creating hybrid retrieval system (Dense + Sparse)..."

    # 1. Create dense vector store (existing functionality)
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    if st.session_state.vectorstore is None:
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding_model,
            collection_metadata={"hnsw:space": "cosine"}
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
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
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

def generate_final_answer(chunks, query, is_regeneration=False, attempt_number=1, validation_feedback=None):
    """Generate final answer using multimodal content"""
    try:
        llm = ChatOpenAI(model="gpt-4o", temperature=0)

        prompt_text = f"""Based on the following documents, please answer this question: {query}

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
    st.title("🤖 Multi-Modal RAG Chatbot")
    st.markdown("Upload documents and chat with their content using AI-powered retrieval!")

    # Sidebar for file upload
    with st.sidebar:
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

        # Show processed files
        if st.session_state.processed_files:
            st.subheader("📋 Processed Files")
            for file_name in st.session_state.processed_files:
                file_type = get_file_type(file_name).upper().replace('.', '')
                emoji = {'PDF': '📄', 'DOCX': '📝', 'PPTX': '📊', 'TXT': '📃', 'MD': '📋', 'HTML': '🌐', 'HTM': '🌐'}.get(file_type, '📄')
                st.write(f"{emoji} {file_name} ({file_type})")

        # Clear button
        if st.button("Clear All Data"):
            st.session_state.chat_history = []
            st.session_state.vectorstore = None
            st.session_state.bm25_retriever = None
            st.session_state.ensemble_retriever = None
            st.session_state.processed_files = []
            st.session_state.processing_status = ""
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
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            try:
                # Use adaptive workflow for intelligent query processing
                response = process_query_with_adaptive_workflow(prompt)
                st.markdown(response)

                # Add assistant response to chat history
                st.session_state.chat_history.append({"role": "assistant", "content": response})

            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {e}"
                st.error(error_msg)
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})

if __name__ == "__main__":
    main()