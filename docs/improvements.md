# Production improvements
- Evaluate on a much larger set of real, expert-labelled complaints and questions.
- Check that answers are supported by the cited text (entailment or a second-model check).
- Add hybrid keyword + vector search and a re-ranker.
- Move to PostgreSQL (with pgvector if one store is preferred).
- Put the logic behind an API with authentication, roles and rate limits.
- Let technicians correct classifications, and keep an audit trail.
- Add monitoring, structured logs, Docker and CI.
- Version documents and remove stale indexes automatically.
