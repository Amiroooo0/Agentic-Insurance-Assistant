# One-Page `.NET Core` / `MCP` Sidecar Integration Blueprint

**Estimated backend integration effort:** **< 2 person-days** (zero changes to existing `.NET Core`, `SQL Server`, `DDD/CQRS`, or `Next.js` production core).

## 1. Topology (Air-Gapped Sovereign Sidecar)

```text
[Next.js / PWA Frontend]
        │
        ▼
[ASP.NET Core API Gateway] ──HttpClient (BimehAiSidecarClient.cs)──► [FastAPI Sidecar :8000]
                                                                            ├── LangGraph Stateful Multi-Agent Engine
                                                                            ├── FastMCP Server (8 typed bimeh.* tools)
                                                                            ├── Hybrid Qdrant Index (Dense E5 + BM25)
                                                                            └── Local GPU Ollama/vLLM (zero external API)
```

## 2. ASP.NET Core Registration (`Program.cs`)

```csharp
builder.Services.AddHttpClient<BimehAiSidecarClient>(client =>
{
    client.BaseAddress = new Uri(builder.Configuration["AiSidecar:BaseUrl"]!);
    client.Timeout = TimeSpan.FromSeconds(45);
});
```

## 3. Core Endpoints & MCP Tools

| REST Endpoint | MCP Tool | Purpose |
| :--- | :--- | :--- |
| `POST /api/v1/ask` | `bimeh.search_mag_hybrid` | PII-scrubbed multi-agent advisor + Schema.org JSON-LD + handoff packet |
| `POST /api/v1/tools/penalty` | `bimeh.calc_delay_penalty` | Deterministic Toman delay penalty & active amnesty calculation |
| `POST /api/v1/audit/draft` | `bimeh.audit_article_draft` | Pre-publish contradiction, stale-rate, unit-outlier & GEO scorer |
| `GET  /api/v1/geo/llms.txt` | — | Auto-generated `/llms.txt` index for AI crawlers |
| `POST /api/v1/sodour-yar/inspect` | `bimeh.sodour_yar_validate_card` | Pre-issuance OCR → JSON + logical contradiction critic |
| `POST /api/v1/memory/{id}/review` | — | HITL approval gate (`pending_review → verified`) |

## 4. Security & Privacy Guarantees
- **100% sovereign on-prem inference:** Zero outbound LLM API calls; resilient to international internet disruptions.
- **Entity-scoped isolation:** Deployed strictly as an isolated container; no shared data or weights across sibling entities.
- **Deterministic PII scrubber:** Mod-11 National ID, Sheba IBAN, Luhn bank card, mobile, and plate redaction before prompt/log entry.
- **Shadow-mode rollout:** 2-week discovery → 4-week Shadow-Mode alongside human QC → gated KPI-based activation.
