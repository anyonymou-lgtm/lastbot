"""
GenAI Chatbot — Single-File Edition
====================================

One file containing:
  • LLM API integration (OpenAI-compatible)
  • Prompt engineering (system prompt + few-shot + JSON schema output)
  • RAG (ingest → chunk → embed → retrieve with Chroma)
  • Tools (calculator, web search, document search)
  • Agent loop (reason → call tool → observe → repeat)
  • FastAPI HTTP server + CLI

--------------------------------------------------------------------
QUICK START
--------------------------------------------------------------------
1. Install dependencies:
     pip install "fastapi>=0.115" "uvicorn[standard]>=0.30" \
                 "openai>=1.40" "langchain>=0.3" "langchain-openai>=0.2" \
                 "langchain-text-splitters>=0.3" "chromadb>=0.5" \
                 "python-dotenv>=1.0" "pydantic>=2.8" "requests>=2.32" \
                 "beautifulsoup4>=4.12"

2. Set environment variables (or create a .env file):
     OPENAI_API_KEY=sk-...
     OPENAI_BASE_URL=https://api.openai.com/v1   # or Azure/local
     MODEL_NAME=gpt-4o-mini
     CHROMA_PERSIST_DIR=./chroma_db
     COLLECTION_NAME=chatbot_docs
     CHUNK_SIZE=800
     CHUNK_OVERLAP=120
     TOP_K=4
     MAX_AGENT_ITERATIONS=6
     TEMPERATURE=0.2

3. Ingest documents (any folder of .txt/.md files):
     python chatbot.py --ingest docs/

4. Run the API:
     python chatbot.py --serve
     # or: uvicorn chatbot:app --reload

   Then POST to http://127.0.0.1:8000/chat:
     {"session_id": "u1", "message": "What does the doc say about RAG?"}

5. Or use the CLI directly:
     python chatbot.py --chat "What is 15% of 240?"

--------------------------------------------------------------------
DOCKERFILE (drop into your repo if you want containerized deploy)
--------------------------------------------------------------------
    FROM python:3.12-slim
    WORKDIR /app
    COPY chatbot.py .
    RUN pip install --no-cache-dir \
        "fastapi>=0.115" "uvicorn[standard]>=0.30" \
        "openai>=1.40" "langchain>=0.3" "langchain-openai>=0.2" \
        "langchain-text-splitters>=0.3" "chromadb>=0.5" \
        "python-dotenv>=1.0" "pydantic>=2.8" "requests>=2.32" \
        "beautifulsoup4>=4.12"
    EXPOSE 8000
    CMD ["uvicorn", "chatbot:app", "--host", "0.0.0.0", "--port", "8000"]

--------------------------------------------------------------------
ARCHITECTURE
--------------------------------------------------------------------
    Client (UI / CLI / curl)
        │
        ▼
    FastAPI /chat endpoint ──► ChatAgent.run()
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
   Prompt layer              LLM API                  Tool registry
   (system prompt,         (chat completions)        (calculator, web_search,
    few-shot, JSON)                                    search_documents)
                                   │
                                   ▼
                            RAG engine
                            (Chroma + embeddings)

    Request flow:
      1. User message arrives.
      2. Agent builds prompt = SYSTEM_PROMPT + tool schemas + history.
      3. LLM returns JSON: {"tool": null, "answer": "..."} OR
                          {"tool": "name", "arguments": {...}}.
      4. If tool is requested, execute locally, append result, loop.
      5. Loop ends on final answer or MAX_AGENT_ITERATIONS.

--------------------------------------------------------------------
SPLITTING INTO MULTIPLE FILES LATER
--------------------------------------------------------------------
The code is grouped below with `# ====== SECTION ======` banners so you
can copy each block into its own module (tools.py, rag.py, agent.py,
app.py) if you outgrow a single file. No section has hidden imports
from another — imports are at the top.
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

# ---- third-party ----
from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel, Field
import requests

# ======================================================================
# SECTION 1 — CONFIGURATION
# ======================================================================

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
MAX_AGENT_ITERATIONS = int(os.getenv("MAX_AGENT_ITERATIONS", "6"))

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "chatbot_docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("TOP_K", "4"))


# ======================================================================
# SECTION 2 — PROMPT ENGINEERING
# ======================================================================
# The system prompt instructs the model to emit JSON every turn. That
# lets us run a strict agent loop without relying on provider-specific
# function-calling APIs — it works on any OpenAI-compatible endpoint.

SYSTEM_PROMPT = """You are a careful, helpful assistant with access to tools.

RULES
1. If the user asks about documents or internal knowledge, ALWAYS use the
   `search_documents` tool before answering.
2. If a calculation is required, use the `calculator` tool. Do not do
   arithmetic mentally.
3. If you are unsure, say so. Never fabricate a citation or a file name.
4. When you use `search_documents`, base your answer ONLY on the returned
   excerpts and cite the source file name.
5. Keep answers concise unless the user asks for depth.

TOOL CALL FORMAT
You must respond with a JSON object every turn:
  When a tool is needed:
    {"tool": "<tool_name>", "arguments": {...}}
  When you have the final answer:
    {"tool": null, "answer": "<final answer>"}

FEW-SHOT EXAMPLES
User: "What does our policy say about remote work?"
Assistant: {"tool": "search_documents", "arguments": {"query": "remote work policy"}}

User: "What is 15% of 240?"
Assistant: {"tool": "calculator", "arguments": {"expression": "0.15 * 240"}}

User: "Hello, who are you?"
Assistant: {"tool": null, "answer": "I'm a document-aware assistant. I can search your files, do calculations, and answer questions grounded in your sources."}
"""


# ======================================================================
# SECTION 3 — TOOLS (calculator, web search)
# ======================================================================

_ALLOWED_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Mod: operator.mod,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression."""
    try:
        return str(_safe_eval(ast.parse(expression, mode="eval")))
    except Exception as exc:  # noqa: BLE001
        return f"Calculator error: {exc}"


def web_search(query: str, max_results: int = 3) -> str:
    """Lightweight web search via DuckDuckGo HTML (no API key)."""
    try:
        from bs4 import BeautifulSoup

        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            timeout=15,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for item in soup.select(".result")[:max_results]:
            title = item.select_one(".result__a")
            snippet = item.select_one(".result__snippet")
            if title:
                results.append({
                    "title": title.get_text(strip=True),
                    "snippet": snippet.get_text(strip=True) if snippet else "",
                    "url": title.get("href", ""),
                })
        return json.dumps(results, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return f"Web search error: {exc}"


# ======================================================================
# SECTION 4 — RAG (ingest → split → embed → store → retrieve)
# ======================================================================

def _get_vectorstore():
    """Lazy import so the app starts even if Chroma isn't configured yet."""
    from langchain_community.vectorstores import Chroma
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
    )


def _load_documents(directory: str) -> list:
    from langchain_community.document_loaders import TextLoader

    docs = []
    for path in Path(directory).rglob("*"):
        if path.suffix.lower() in {".txt", ".md"}:
            docs.extend(TextLoader(str(path), encoding="utf-8").load())
    return docs


def _split_documents(docs: Iterable) -> list:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(list(docs))


def ingest_directory(directory: str) -> int:
    """Ingest documents into the vector store. Returns chunk count."""
    docs = _load_documents(directory)
    if not docs:
        raise SystemExit(f"No .txt or .md files found in {directory}")
    chunks = _split_documents(docs)
    store = _get_vectorstore()
    store.add_documents(chunks)
    store.persist()
    return len(chunks)


def search_documents(query: str) -> str:
    """Retrieve top-k chunks and format them for the agent."""
    store = _get_vectorstore()
    results = store.similarity_search_with_score(query, k=TOP_K)
    if not results:
        return "No relevant documents found."

    lines = []
    for i, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "unknown")
        lines.append(
            f"[{i}] source={source} score={score:.3f}\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(lines)


# ======================================================================
# SECTION 5 — TOOL REGISTRY
# ======================================================================

@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]
    parameters: dict[str, Any]


def build_tool_registry() -> dict[str, Tool]:
    return {
        "calculator": Tool(
            name="calculator",
            description="Evaluate a basic arithmetic expression, e.g. '0.15 * 240'.",
            func=calculator,
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression"}
                },
                "required": ["expression"],
            },
        ),
        "web_search": Tool(
            name="web_search",
            description="Search the public web for recent information.",
            func=web_search,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"],
            },
        ),
        "search_documents": Tool(
            name="search_documents",
            description="Search the indexed document store (RAG) and return relevant excerpts.",
            func=search_documents,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Semantic search query"}
                },
                "required": ["query"],
            },
        ),
    }


def execute_tool(tools: dict[str, Tool], name: str, arguments: dict[str, Any]) -> str:
    """Execute a tool by name. Errors are caught and returned as text so the
    agent can recover without crashing the loop."""
    if name not in tools:
        return f"Unknown tool: {name}"
    try:
        return tools[name].func(**arguments)
    except TypeError as exc:
        return f"Invalid arguments for {name}: {exc}"
    except Exception as exc:  # noqa: BLE001
        return f"Tool {name} failed: {exc}"


# ======================================================================
# SECTION 6 — AGENT (reason → act → observe loop)
# ======================================================================

class ChatAgent:
    """Stateful agent with a bounded tool-calling loop."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
        self.tools = build_tool_registry()

    def _tool_schema_json(self) -> str:
        return json.dumps(
            [
                {"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in self.tools.values()
            ],
            indent=2,
        )

    def run(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Run the loop and return {answer, trace}."""
        history = list(messages)
        trace: list[dict[str, Any]] = []

        for step in range(MAX_AGENT_ITERATIONS):
            system = {
                "role": "system",
                "content": f"{SYSTEM_PROMPT}\n\nAVAILABLE TOOLS:\n{self._tool_schema_json()}",
            }
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[system, *history],
                temperature=TEMPERATURE,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or ""
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return {"answer": raw, "trace": trace, "error": "invalid_json"}

            tool_name = parsed.get("tool")
            if not tool_name:
                trace.append({"step": step, "type": "final_answer"})
                return {"answer": parsed.get("answer", ""), "trace": trace}

            arguments = parsed.get("arguments", {})
            result = execute_tool(self.tools, tool_name, arguments)
            trace.append({
                "step": step,
                "type": "tool_call",
                "tool": tool_name,
                "arguments": arguments,
                "result_preview": str(result)[:300],
            })

            history.append({"role": "assistant", "content": raw})
            history.append({
                "role": "user",
                "content": (
                    f"TOOL_RESULT ({tool_name}):\n{result}\n\n"
                    f"Use this result to continue. If you have enough information, "
                    f"return the final answer as JSON."
                ),
            })

        return {
            "answer": "I could not complete the request within the allowed number of steps.",
            "trace": trace,
            "error": "max_iterations_exceeded",
        }


# ======================================================================
# SECTION 7 — FASTAPI SERVER
# ======================================================================

app = FastAPI(title="GenAI Chatbot", version="1.0.0")
_agent = ChatAgent()
_SESSIONS: dict[str, list[dict[str, Any]]] = defaultdict(list)


class ChatRequest(BaseModel):
    session_id: str = Field(default="default")
    message: str


class ChatResponse(BaseModel):
    answer: str
    trace: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    history = _SESSIONS[req.session_id]
    history.append({"role": "user", "content": req.message})

    result = _agent.run(history)

    history.append({"role": "assistant", "content": result["answer"]})
    _SESSIONS[req.session_id] = history[-20:]  # bound memory growth
    return ChatResponse(answer=result["answer"], trace=result["trace"])


# ======================================================================
# SECTION 8 — CLI ENTRYPOINT
# ======================================================================

def _cli_chat(message: str) -> None:
    result = _agent.run([{"role": "user", "content": message}])
    print("\n=== ANSWER ===\n")
    print(result["answer"])
    if result["trace"]:
        print("\n=== TRACE ===\n")
        print(json.dumps(result["trace"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="GenAI Chatbot (single-file)")
    parser.add_argument("--ingest", type=str, help="Ingest .txt/.md files from this directory")
    parser.add_argument("--chat", type=str, help="Send one message and print the answer")
    parser.add_argument("--serve", action="store_true", help="Run the FastAPI server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    if args.ingest:
        n = ingest_directory(args.ingest)
        print(f"Ingested {n} chunks into {CHROMA_PERSIST_DIR}/{COLLECTION_NAME}")
        return

    if args.chat:
        _cli_chat(args.chat)
        return

    if args.serve:
        import uvicorn

        uvicorn.run("chatbot:app", host=args.host, port=args.port, reload=args.reload)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
