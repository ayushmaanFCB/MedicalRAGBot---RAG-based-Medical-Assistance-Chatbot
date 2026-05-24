import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import requests

# ---------------------------------------------------
# IMPORT COMPONENTS
# All models load once here at startup
# ---------------------------------------------------

from components.rag_pipeline import rag_pipeline

from components.tf_symptom_classifier import (
    classify_symptom,
    TF_SERVING_URL,
)

from components.response import (
    retrieve_documents,
    retriever_model,
    index,
    corpus,
)

from components.flan_generator import (
    generate_response,
    model as flan_model,
)

from components.prompt_builder import build_prompt

from components.langchain_agent import run_agent

# ---------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------

app = FastAPI(
    title="Medical Agentic RAG API",
    description=(
        "Multi-stage agentic medical pipeline: "
        "TF Serving symptom classification → "
        "FAISS semantic retrieval → "
        "FLAN-T5 response generation."
    ),
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# ---------------------------------------------------


class QueryRequest(BaseModel):
    query: str


class ClassifyResponse(BaseModel):
    query: str
    condition: str
    confidence: float
    low_confidence: bool
    top3: list
    condition_context: str


class RetrieveResponse(BaseModel):
    query: str
    documents: list


class PredictResponse(BaseModel):
    query: str
    condition: str
    confidence: float
    low_confidence: bool
    top3: list
    retrieved_documents: list
    prompt: str
    response: str
    timings: dict
    mode: str
    reasoning: list


# ---------------------------------------------------
# GET /
# Serve UI
# ---------------------------------------------------


@app.get("/")
def root():
    return FileResponse("static/index.html")


# ---------------------------------------------------
# GET /health
# Checks all components are live and ready
# ---------------------------------------------------


@app.get("/health")
def health():
    """
    Checks all pipeline components are loaded and reachable.
    """

    status = {}

    # Check FLAN-T5
    try:
        _ = flan_model.config
        status["flan_t5"] = "ok"
    except Exception as e:
        status["flan_t5"] = f"error: {e}"

    # Check FAISS index
    try:
        status["faiss_index"] = f"ok — {index.ntotal} vectors"
    except Exception as e:
        status["faiss_index"] = f"error: {e}"

    # Check corpus
    try:
        status["corpus"] = f"ok — {len(corpus)} documents"
    except Exception as e:
        status["corpus"] = f"error: {e}"

    # Check retriever model
    try:
        _ = retriever_model.encode("test")
        status["retriever"] = "ok"
    except Exception as e:
        status["retriever"] = f"error: {e}"

    # Check TF Serving
    try:
        tf_health_url = TF_SERVING_URL.replace(
            "/v1/models/symptom_classifier:predict",
            "/v1/models/symptom_classifier",
        )
        tf_response = requests.get(tf_health_url, timeout=5)
        if tf_response.status_code == 200:
            status["tf_serving"] = "ok"
        else:
            status["tf_serving"] = f"error: status {tf_response.status_code}"
    except Exception as e:
        status["tf_serving"] = f"error: {e}"

    all_ok = all("ok" in v for v in status.values())

    return {
        "status": "healthy" if all_ok else "degraded",
        "components": status,
        "pipeline_modes": ["rag_pipeline", "langchain"],
    }


# ---------------------------------------------------
# POST /classify
# Symptom classification via TF Serving only
# ---------------------------------------------------


@app.post("/classify", response_model=ClassifyResponse)
def classify(request: QueryRequest):
    """
    Runs symptom classification via TF Serving.
    Returns predicted condition, confidence, and top 3 predictions.
    """

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    result = classify_symptom(request.query)

    if result["condition"] == "unknown":
        raise HTTPException(
            status_code=503,
            detail="TF Serving symptom classifier is unavailable.",
        )

    return ClassifyResponse(
        query=request.query,
        condition=result["condition"],
        confidence=result["confidence"],
        low_confidence=result["low_confidence"],
        top3=result["top3"],
        condition_context=result["condition_context"],
    )


# ---------------------------------------------------
# POST /retrieve
# FAISS semantic retrieval only
# ---------------------------------------------------


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: QueryRequest):
    """
    Retrieves top-3 relevant medical documents from FAISS index.
    """

    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        documents = retrieve_documents(request.query)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed: {e}",
        )

    return RetrieveResponse(
        query=request.query,
        documents=documents,
    )


# ---------------------------------------------------
# POST /generate/rag
# Always uses original RAG pipeline
# ---------------------------------------------------


@app.post("/generate/rag", response_model=PredictResponse)
def generate_rag(request: QueryRequest):
    """
    Always runs the original RAG pipeline regardless of mode.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        t0 = time.time()
        classification = classify_symptom(request.query)
        classify_ms = round((time.time() - t0) * 1000)

        t1 = time.time()
        retrieved_docs = retrieve_documents(request.query)
        retrieve_ms = round((time.time() - t1) * 1000)

        prompt = build_prompt(
            query=request.query,
            retrieved_context=retrieved_docs,
            condition_context=classification["condition_context"],
        )

        t2 = time.time()
        response = generate_response(prompt)
        generate_ms = round((time.time() - t2) * 1000)

        total_ms = classify_ms + retrieve_ms + generate_ms

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline failed: {e}")

    return PredictResponse(
        query=request.query,
        condition=classification["condition"],
        confidence=classification["confidence"],
        low_confidence=classification["low_confidence"],
        top3=classification["top3"],
        retrieved_documents=retrieved_docs,
        prompt=prompt,
        response=response,
        timings={
            "classify_ms": classify_ms,
            "retrieve_ms": retrieve_ms,
            "generate_ms": generate_ms,
            "total_ms": total_ms,
        },
        mode="rag_pipeline",
        reasoning=[],
    )


# ---------------------------------------------------
# POST /generate/agent
# Always uses LangChain agent
# ---------------------------------------------------


@app.post("/generate/agent", response_model=PredictResponse)
def generate_agent(request: QueryRequest):
    """
    Always runs the LangChain agentic pipeline regardless of mode.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        t0 = time.time()
        agent_result = run_agent(request.query)
        total_ms = round((time.time() - t0) * 1000)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LangChain agent failed: {e}")

    return PredictResponse(
        query=request.query,
        condition=agent_result["condition"],
        confidence=0.0,
        low_confidence=False,
        top3=[],
        retrieved_documents=agent_result["retrieved_docs"],
        prompt="",
        response=agent_result["response"],
        timings={"total_ms": total_ms},
        mode="langchain",
        reasoning=agent_result["reasoning"],
    )


# ---------------------------------------------------
# POST /generate
# Full agentic RAG pipeline — main endpoint
# ---------------------------------------------------


@app.post("/generate", response_model=PredictResponse)
def generate(request: QueryRequest):
    """
    Default pipeline endpoint — calls RAG pipeline.
    Use /generate/rag or /generate/agent for explicit mode selection.
    """
    return generate_rag(request)


# ---------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
