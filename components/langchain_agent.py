import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

from components.tf_symptom_classifier import classify_symptom
from components.response import retrieve_documents
from components.prompt_builder import build_prompt
from components.flan_generator import generate_response

# ---------------------------------------------------
# LOAD ENV
# ---------------------------------------------------

from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file.")

# ---------------------------------------------------
# GROQ LLM — reasoning engine only
# FLAN-T5 still handles medical response generation
# ---------------------------------------------------

llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.0,  # deterministic reasoning
    max_tokens=512,
)

# ---------------------------------------------------
# TOOL FUNCTIONS
# Thin wrappers around your existing components
# ---------------------------------------------------


def tool_classify(query: str) -> str:
    """
    Calls TF Serving symptom classifier.
    Returns condition, confidence and context string.
    """
    result = classify_symptom(query)

    if result["condition"] == "unknown":
        return "Symptom classification failed. TF Serving may be unavailable."

    top3_str = ", ".join([f"{label} ({score:.0%})" for label, score in result["top3"]])

    return (
        f"Predicted condition: {result['condition']} "
        f"(confidence: {result['confidence']:.0%})\n"
        f"Top 3: {top3_str}\n"
        f"Low confidence: {result['low_confidence']}\n"
        f"Context: {result['condition_context']}"
    )


def tool_retrieve(query: str) -> str:
    """
    Retrieves top-3 relevant medical documents from FAISS index.
    """
    try:
        docs = retrieve_documents(query)
        formatted = "\n\n".join(
            [f"Document {i+1}: {doc}" for i, doc in enumerate(docs)]
        )
        return f"Retrieved {len(docs)} documents:\n\n{formatted}"
    except Exception as e:
        return f"Retrieval failed: {e}"


def tool_generate(input_str: str) -> str:
    """
    Generates medical response using FLAN-T5.
    Input format: 'query|||condition_context|||doc1|||doc2|||doc3'
    Agent passes structured input separated by |||
    """
    try:
        parts = input_str.split("|||")
        query = parts[0].strip()
        condition_context = parts[1].strip() if len(parts) > 1 else ""
        docs = [p.strip() for p in parts[2:] if p.strip()]

        if not docs:
            docs = ["No specific medical context retrieved."]

        prompt = build_prompt(
            query=query,
            retrieved_context=docs,
            condition_context=condition_context,
        )

        response = generate_response(prompt)
        return response

    except Exception as e:
        return f"Generation failed: {e}"


# ---------------------------------------------------
# LANGCHAIN TOOLS
# ---------------------------------------------------

tools = [
    Tool(
        name="SymptomClassifier",
        func=tool_classify,
        description=(
            "Classifies medical symptoms from user query using TF Serving. "
            "Use this FIRST for any medical query to identify the condition. "
            "Input: the user's symptom description as a string. "
            "Output: predicted condition, confidence score, and top 3 predictions."
        ),
    ),
    Tool(
        name="MedicalRetriever",
        func=tool_retrieve,
        description=(
            "Retrieves top-3 relevant medical documents from FAISS index "
            "based on semantic similarity to the query. "
            "Use this AFTER classification to get medical context. "
            "Input: the user's symptom description as a string. "
            "Output: 3 relevant medical documents."
        ),
    ),
    Tool(
        name="MedicalGenerator",
        func=tool_generate,
        description=(
            "Generates a medical response using fine-tuned FLAN-T5 model. "
            "Use this LAST after classification and retrieval. "
            "Input MUST be formatted as: "
            "'user query|||condition context|||document 1|||document 2|||document 3' "
            "Separate each part with ||| exactly."
        ),
    ),
]

# ---------------------------------------------------
# MEMORY
# Keeps conversation history across turns
# ---------------------------------------------------

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=2,  # only keep last 2 exchanges
)


# ---------------------------------------------------
# REACT AGENT PROMPT
# Instructs Llama 3.1 how to reason and use tools
# ---------------------------------------------------

REACT_PROMPT = PromptTemplate.from_template(
    """You are a medical AI assistant. Answer medical questions using exactly 3 tools in this exact order: SymptomClassifier → MedicalRetriever → MedicalGenerator.

You have access to these tools:
{tools}

MANDATORY SEQUENCE — follow exactly, no deviation:
Step 1: Call SymptomClassifier with the user query. Do this exactly once.
Step 2: Call MedicalRetriever with the user query. Do this exactly once.
Step 3: Call MedicalGenerator with: query|||condition context|||doc1|||doc2|||doc3
Step 4: Output Final Answer using the exact text MedicalGenerator returned.

Available tool names: {tool_names}

NEVER call the same tool twice. NEVER skip a step. NEVER call SymptomClassifier more than once.

Example of correct execution:

Question: I have a headache and fever.
Thought: I will start by classifying the symptoms.
Action: SymptomClassifier
Action Input: I have a headache and fever.
Observation: Predicted condition: dengue (confidence: 87%)...
Thought: Now I will retrieve relevant medical documents.
Action: MedicalRetriever
Action Input: I have a headache and fever.
Observation: Retrieved 3 documents: Document 1: ...
Thought: Now I will generate the medical response.
Action: MedicalGenerator
Action Input: I have a headache and fever.|||The predicted condition is dengue (confidence: 87%).|||Document 1: ...|||Document 2: ...|||Document 3: ...
Observation: Hi, based on your symptoms...
Thought: I have the final answer.
Final Answer: Hi, based on your symptoms...

Chat History:
{chat_history}

Question: {input}
Thought: I will start by classifying the symptoms.
{agent_scratchpad}"""
)

# ---------------------------------------------------
# CREATE AGENT
# ---------------------------------------------------

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=REACT_PROMPT,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True,  # prints reasoning trace to console
    handle_parsing_errors=True,
    max_iterations=6,  # prevent infinite loops
    return_intermediate_steps=True,
)

# ---------------------------------------------------
# PUBLIC FUNCTION
# Called from app.py instead of rag_pipeline()
# ---------------------------------------------------


def run_agent(query: str) -> dict:
    """
    Runs the LangChain agentic pipeline for a medical query.

    Returns:
        response       : final medical response
        reasoning      : list of agent thought/action/observation steps
        condition      : classified condition (extracted from steps)
        retrieved_docs : retrieved documents (extracted from steps)
    """

    print("\n==============================")
    print(" MEDICAL LANGCHAIN AGENT ")
    print("==============================\n")

    result = agent_executor.invoke({"input": query})

    # ---------------------------------------------------
    # EXTRACT INTERMEDIATE STEPS FOR INSPECTOR
    # ---------------------------------------------------

    reasoning_steps = []
    condition = "unknown"
    retrieved_docs = []

    for action, observation in result.get("intermediate_steps", []):
        step = {
            "tool": action.tool,
            "input": action.tool_input,
            "output": observation,
        }
        reasoning_steps.append(step)

        # Extract condition and confidence from classifier output
        if action.tool == "SymptomClassifier":
            lines = observation.split("\n")
            for line in lines:
                if "Predicted condition:" in line:
                    # e.g. "Predicted condition: drug reaction (confidence: 58%)"
                    after = line.split("Predicted condition:")[-1].strip()
                    condition = after.split("(")[0].strip()

        # Extract docs from retriever output
        if action.tool == "MedicalRetriever":
            doc_lines = observation.split("Document ")
            for dl in doc_lines[1:]:
                parts = dl.split(": ", 1)
                if len(parts) > 1:
                    retrieved_docs.append(parts[1].strip())

    response = result.get("output", "")

    # If agent hit iteration limit, extract from last MedicalGenerator call
    if not response or "iteration limit" in response.lower():
        for action, observation in reversed(result.get("intermediate_steps", [])):
            if action.tool == "MedicalGenerator":
                response = observation
                break

    return {
        "response": response or "No response generated.",
        "reasoning": reasoning_steps,
        "condition": condition,
        "retrieved_docs": retrieved_docs,
    }
