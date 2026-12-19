# Agentic Insurance Assistant (Bimeh.com PoC)

A sovereign, local-first Temporal RAG and SEO/GEO proof of concept built exclusively from publicly available `bimeh.com/mag` articles and user comments.

## Scope (v0.1.0)
- WordPress REST API ingestion for public insurance guides and comments
- Temporal Qdrant indexing with Jalali date normalization and expiry tracking
- Local Ollama structured generation (`Pydantic` + `Schema.org FAQPage JSON-LD`)
- Content contradiction auditing and offline interactive RTL dashboard
