# Learning Log

## 2026-12-20 — RAG Generation, History-Aware RAG & Agentic/LangGraph Foundations

### What Was Built or Changed
- **[RAG/config.py](RAG/config.py):** Anchored `CHROMA_DB_DIR` to `Path(__file__).resolve().parent / "db" / "chroma_db"` so scripts work regardless of current working directory.
- **[RAG/retrieval_pipeline.py](RAG/retrieval_pipeline.py):** Switched from `google.genai.Client.invoke` (which caused `AttributeError`) to LangChain's `ChatGoogleGenerativeAI(model=MODEL)`, fixed `SystemMessage` ordering (before `HumanMessage`) and syntax, and wired `CHROMA_DB_DIR` (kept `k=3` per tutorial).
- **[RAG/history_aware_generation.py](RAG/history_aware_generation.py):** Implemented conversational RAG with query reformulation (`chat_history` + standalone question rewriting) and added `extract_text()` to normalize Gemini's structured `AIMessage.content` blocks (`[{'type': 'text', 'text': ..., 'extras': {'signature': ...}}]`) to plain `str` so `embed_query()` and `chat_history` don't break.
- **[AGENTS.md](AGENTS.md):** Added workspace rule persisting the Socratic, trade-off-driven, industry-grounded code review style.

### Key Concepts, Trade-Offs & Alternatives Discussed
- **`google-genai` SDK vs. LangChain (`ChatGoogleGenerativeAI`):** Don't mix `genai.Client()` with LangChain `.invoke()` / `HumanMessage`. Either stick to LangChain end-to-end or use `client.models.generate_content(...)` directly.
- **Relative DB paths:** `"db/chroma_db"` resolves from `cwd` and silently creates an empty DB if run from the wrong folder; anchoring via `__file__` (like `__dirname` in Node) avoids silent failures.
- **Fixed `k=3` retrieval:** Always returns 3 chunks even when off-topic (wasted tokens, distraction risk). Alternatives: `similarity_score_threshold`, `mmr`, or hybrid search (BM25 + vector) / reranking.
- **History-aware RAG trade-off:** Query reformulation adds a 2nd LLM call per turn (extra latency/cost; can be skipped when `chat_history` is empty or run on a smaller model).
- **Normalizing `AIMessage.content`:** Newer Gemini models return content-block lists with thinking `signature` metadata. Alternatives to `extract_text()`: `StrOutputParser()` in LCEL or `with_structured_output(PydanticModel)`.
- **Production vs. Tutorial:** Production setups replace global `chat_history = []` with session-scoped bounded memory (Redis/Postgres), typed/parsed chains, score thresholds, and tracing (LangSmith/OpenTelemetry).
- **Big Picture:** Multi-modal RAG (handling tables/charts/images via text descriptions or multimodal embeddings) → Agents (LLM choosing tools in a loop) → LangGraph (stateful graphs with branching, loops, and human-in-the-loop checkpoints).

### Where We Left Off & What's Next
- `history_aware_generation.py` is working and syntax-checked.
- **Next:** Multi-modal RAG, followed by Agentic RAG and LangGraph.
