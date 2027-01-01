# GenAI Chatbot — LLM + RAG + Tools + Agents

A production-oriented chatbot that demonstrates:

- **LLM API integration** (OpenAI-compatible chat completions)
- **Prompt engineering** (system prompt, few-shot examples, output constraints)
- **RAG** (document ingestion → chunking → embeddings → vector retrieval)
- **Tools / function calling** (calculator, web search, document search)
- **Agents** (iterative reason → call tool → observe → respond loop)

## Architecture

```mermaid
flowchart TB
    subgraph CLIENT["Client Layer"]
        UI["Web UI / CLI"]
    end

    subgraph APP["Application Layer"]
        API["FastAPI / Chat Endpoint"]
        AGENT["Agent Orchestrator"]
        PROMPT["Prompt Manager"]
    end

    subgraph AI["AI Layer"]
        LLM["LLM API<br/>OpenAI / Azure / Local"]
        RAG["RAG Engine<br/>Embeddings + Vector Store"]
        TOOLS["Tool Registry<br/>Calculator / Search / Doc Search"]
    end

    subgraph DATA["Data Layer"]
        DOCS["Source Documents"]
        VDB[("Vector DB<br/>Chroma / FAISS")]
        MEMORY[("Conversation Memory")]
    end

    UI --> API --> AGENT
    AGENT --> PROMPT
    AGENT --> LLM
    AGENT --> RAG
    AGENT --> TOOLS
    RAG --> VDB
    DOCS --> RAG
    AGENT --> MEMORY
