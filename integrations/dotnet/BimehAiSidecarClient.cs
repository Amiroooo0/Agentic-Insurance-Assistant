using System.Net.Http.Json;
using System.Text.Json.Serialization;

namespace Bimeh.SovereignAi.Sidecar;

/// <summary>
/// Drop-in typed .NET 8 HttpClient for the Bimeh.com Sovereign Agentic Ops & GEO Sidecar.
/// Zero changes required to existing ASP.NET Core / DDD / SQL Server core services.
/// </summary>
public sealed class BimehAiSidecarClient(HttpClient httpClient)
{
    public async Task<HealthResponse?> CheckHealthAsync(CancellationToken ct = default)
        => await httpClient.GetFromJsonAsync<HealthResponse>("/api/v1/health", ct);

    public async Task<AgentAskResponse?> AskAdvisorAsync(AgentAskRequest request, CancellationToken ct = default)
    {
        var resp = await httpClient.PostAsJsonAsync("/api/v1/ask", request, ct);
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadFromJsonAsync<AgentAskResponse>(cancellationToken: ct);
    }

    public async Task<PenaltyResponse?> CalculateDelayPenaltyAsync(PenaltyRequest request, CancellationToken ct = default)
    {
        var resp = await httpClient.PostAsJsonAsync("/api/v1/tools/penalty", request, ct);
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadFromJsonAsync<PenaltyResponse>(cancellationToken: ct);
    }

    public async Task<SodourYarResponse?> ValidateVehicleCardAsync(SodourYarRequest request, CancellationToken ct = default)
    {
        var resp = await httpClient.PostAsJsonAsync("/api/v1/sodour-yar/inspect", request, ct);
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadFromJsonAsync<SodourYarResponse>(cancellationToken: ct);
    }
}

public sealed record HealthResponse(
    [property: JsonPropertyName("status")] string Status,
    [property: JsonPropertyName("version")] string Version,
    [property: JsonPropertyName("reference_jalali")] string ReferenceJalali,
    [property: JsonPropertyName("indexed_chunks")] int IndexedChunks,
    [property: JsonPropertyName("ollama_connected")] bool OllamaConnected,
    [property: JsonPropertyName("default_model")] string DefaultModel
);

public sealed record AgentAskRequest(
    [property: JsonPropertyName("query")] string Query,
    [property: JsonPropertyName("reference_jalali")] string? ReferenceJalali = null,
    [property: JsonPropertyName("use_llm")] bool UseLlm = true,
    [property: JsonPropertyName("retrieval_mode")] string RetrievalMode = "hybrid"
);

public sealed record AgentAskResponse(
    [property: JsonPropertyName("domain_scope")] string DomainScope,
    [property: JsonPropertyName("action")] string Action,
    [property: JsonPropertyName("needs_human_escalation")] bool NeedsHumanEscalation,
    [property: JsonPropertyName("confidence")] string Confidence,
    [property: JsonPropertyName("faq_question_fa")] string FaqQuestionFa,
    [property: JsonPropertyName("answer_fa")] string AnswerFa,
    [property: JsonPropertyName("recommended_checkout_url")] string RecommendedCheckoutUrl,
    [property: JsonPropertyName("json_ld_valid")] bool JsonLdValid,
    [property: JsonPropertyName("latency_ms")] double LatencyMs
);

public sealed record PenaltyRequest(
    [property: JsonPropertyName("domain")] string Domain,
    [property: JsonPropertyName("vehicle_class")] string VehicleClass,
    [property: JsonPropertyName("days_uninsured")] int DaysUninsured,
    [property: JsonPropertyName("reference_jalali")] string ReferenceJalali,
    [property: JsonPropertyName("policy_term")] string PolicyTerm = "annual",
    [property: JsonPropertyName("was_in_parking")] bool WasInParking = false
);

public sealed record PenaltyResponse(
    [property: JsonPropertyName("base_penalty_toman")] long BasePenaltyToman,
    [property: JsonPropertyName("amnesty_discount_toman")] long AmnestyDiscountToman,
    [property: JsonPropertyName("payable_penalty_toman")] long PayablePenaltyToman,
    [property: JsonPropertyName("amnesty_state")] string AmnestyState,
    [property: JsonPropertyName("summary_fa")] string SummaryFa
);

public sealed record SodourYarRequest(
    [property: JsonPropertyName("case_id")] string CaseId,
    [property: JsonPropertyName("fields")] VehicleCardDto Fields
);

public sealed record VehicleCardDto(
    [property: JsonPropertyName("plate")] string Plate,
    [property: JsonPropertyName("vin")] string Vin,
    [property: JsonPropertyName("brand_model")] string BrandModel,
    [property: JsonPropertyName("production_year_jalali")] string ProductionYearJalali,
    [property: JsonPropertyName("cylinders")] int? Cylinders,
    [property: JsonPropertyName("usage")] string Usage,
    [property: JsonPropertyName("claimed_usage_on_order")] string? ClaimedUsageOnOrder = null
);

public sealed record SodourYarResponse(
    [property: JsonPropertyName("case_id")] string CaseId,
    [property: JsonPropertyName("status")] string Status,
    [property: JsonPropertyName("issues")] List<SodourYarIssueDto> Issues
);

public sealed record SodourYarIssueDto(
    [property: JsonPropertyName("code")] string Code,
    [property: JsonPropertyName("severity")] string Severity,
    [property: JsonPropertyName("title_fa")] string TitleFa,
    [property: JsonPropertyName("detail_fa")] string DetailFa
);
