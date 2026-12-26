# Trade-offs
| Choice | Benefit | Cost |
|---|---|---|
| Local LLM (Ollama) | free, data stays on the machine | slower; small models make more mistakes |
| SQLite | no server to set up | limited concurrent writes |
| ChromaDB | simple persistent vector search | not sized here for large or distributed use |
| Direct code instead of LangChain | every step is visible and easy to debug | chunking and prompting are written by hand |
| Fixed agent workflow | predictable and testable | the model does not plan or choose tools |
| Keyword safety rule | a hazard cannot be downgraded by the model | negations ("no smoke") also escalate |
| Similarity threshold + citation check | fewer unsupported answers | may refuse valid questions |

**Limit of grounding:** the citation check confirms that a cited passage was supplied,
not that every sentence of the answer follows from it.

**Old indexes:** editing documents creates a new collection; old ones stay in
`data/chroma` until that folder is deleted.
