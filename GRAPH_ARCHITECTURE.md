# LangGraph Validation Architecture

## Graph Flow Diagram

```
START
  ↓
assess_complexity
  ↓
  ├─(complex)──→ decompose_query ──→ hybrid_search ─┐
  │                                                  │
  └─(simple)───→ simple_search ──────────────────────┤
                                                     ↓
                                              generate_answer
                                                     ↓
                                              validate_answer
                                                     ↓
                                            ┌────────┴────────┐
                                            │                 │
                                  (invalid & attempts < 2)  (valid OR attempts >= 2)
                                            │                 │
                                            ↓                 ↓
                                     regenerate_answer       END
                                            │
                                            └───→ validate_answer (loop back)
```

## Node Descriptions

### 1. **assess_complexity**
- Analyzes query complexity
- Routes to either decompose_query (complex) or simple_search (simple)

### 2. **decompose_query** (conditional)
- Breaks complex queries into sub-questions
- Routes to hybrid_search

### 3. **simple_search** (conditional)
- Direct hybrid search for simple queries
- Routes to generate_answer

### 4. **hybrid_search** (conditional)
- Comprehensive search for complex queries
- Routes to generate_answer

### 5. **generate_answer** ✨ NEW FLOW
- Generates initial answer with enhanced logical reasoning prompts
- **Always routes to validate_answer** (no conditional)

### 6. **validate_answer** ✨ NEW NODE
- Validates logical correctness of the answer
- Checks for mathematical comparison errors
- Identifies conditional logic mistakes
- Routes conditionally:
  - If **invalid AND attempts < 2** → regenerate_answer
  - If **valid OR attempts >= 2** → END

### 7. **regenerate_answer** ✨ NEW NODE
- Regenerates answer with validation feedback
- Includes correction guidance from validator
- Increments regeneration attempt counter
- **Always routes back to validate_answer** (creates validation loop)

## State Management

```python
class QueryProcessingState(TypedDict):
    original_query: str                    # User's question
    complexity_assessment: QueryComplexity # Simple or complex
    decomposition: QueryDecomposition      # Sub-queries (if complex)
    retrieved_docs: List[Document]         # Retrieved documents
    final_answer: str                      # Generated answer
    validation_result: AnswerValidation    # ✨ NEW: Validation result
    regeneration_attempts: int             # ✨ NEW: Attempt counter
```

## Validation Logic

### AnswerValidation Model
```python
class AnswerValidation(BaseModel):
    is_valid: bool                    # True if logic is correct
    validation_issues: List[str]      # Specific issues found
    correct_reasoning: str            # Correct logic explanation
```

### Validation Rules
- ✅ Strict inequality interpretation (>, >=, <, <=)
- ✅ Precise language parsing ("more than" vs "at least")
- ✅ Condition verification before conclusions
- ✅ Mathematical accuracy checks
- ✅ Off-by-one error detection

## Example Flow

### Scenario: Query with conditional logic error

```
User Query: "Which module has funding frozen?"
  ↓
assess_complexity → (simple)
  ↓
simple_search → (retrieves docs)
  ↓
generate_answer → "Module D funding is frozen (80% - 75% = 5%)"
  ↓
validate_answer → INVALID ❌
  Issues: ["Confused 'more than 5%' (> 5%) with 'at least 5%' (>= 5%)"]
  Correct: "5% is NOT more than 5%, condition not met"
  ↓
regenerate_answer (attempt 1)
  Feedback: Include validation issues + correct reasoning
  ↓
generate_answer → "No module frozen. Difference is exactly 5%, not more than 5%"
  ↓
validate_answer → VALID ✅
  ↓
END → Return corrected answer
```

## Benefits

1. **Explicit Validation**: Separate node makes validation visible in graph
2. **Iterative Correction**: Loop allows multiple correction attempts
3. **Feedback Integration**: Validation results guide regeneration
4. **Transparent Debugging**: Easy to trace validation failures
5. **Configurable Limits**: Max attempts prevents infinite loops
6. **User Visibility**: Streamlit shows validation status in real-time