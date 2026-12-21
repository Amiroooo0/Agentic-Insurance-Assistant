"""Runs the live Sodor-Yar v2 7-case Golden Set GPU benchmark against local Ollama (qwen2.5vl:7b)."""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
from pathlib import Path

from bimeh_ai.config import settings
from bimeh_ai.sodour_yar.pipeline import run_audit
from bimeh_ai.sodour_yar.schemas import DeclaredPolicyForm


async def run_benchmark() -> int:
    cards_dir = settings.data_dir / "sodour_yar_cards"
    golden_path = cards_dir / "golden_set.json"
    out_path = settings.data_dir / "generated" / "sodour_yar_v2_benchmark.json"
    cases = json.loads(golden_path.read_text(encoding="utf-8"))

    # Warm-up run so cold model load does not skew latency metrics
    first = cases[0]
    first_img = (cards_dir / f"{first['case_id']}.jpg").read_bytes()
    warmup = await run_audit(first_img, DeclaredPolicyForm(**first["declared_form"]))
    model_used = warmup.model_used or settings.ollama_vision_model
    print(
        f"Warm-up ({first['case_id']} | model={model_used}): "
        f"total={warmup.timing.total_ms:.0f}ms (vlm={warmup.timing.vlm_ms:.0f}ms)\n"
    )

    header = f"{'CASE ID':<27} {'VERDICT':<16} {'EXPECTED':<16} {'VLM(ms)':>9} {'TOTAL(ms)':>10} {'STATUS':>8}"
    print(header)
    print("-" * len(header))

    passed = 0
    vlm_times: list[float] = []
    total_times: list[float] = []
    failures: list[str] = []
    case_records: list[dict] = []

    for case in cases:
        img_bytes = (cards_dir / f"{case['case_id']}.jpg").read_bytes()
        form = DeclaredPolicyForm(**case["declared_form"])
        res = await run_audit(img_bytes, form)

        expected_verdict = case["expected_verdict"]
        expected_codes = set(case["expected_error_codes"])
        actual_codes = {d.code for d in res.discrepancies}

        ok = (res.verdict == expected_verdict) and (actual_codes == expected_codes)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failures.append(
                f"{case['case_id']}: expected verdict={expected_verdict} codes={sorted(expected_codes)} "
                f"| got verdict={res.verdict} codes={sorted(actual_codes)} "
                f"| card={res.extracted_card.model_dump()}"
            )

        vlm_times.append(res.timing.vlm_ms)
        total_times.append(res.timing.total_ms)
        case_records.append(
            {
                "case_id": case["case_id"],
                "expected_verdict": expected_verdict,
                "actual_verdict": res.verdict,
                "expected_error_codes": sorted(expected_codes),
                "actual_error_codes": sorted(actual_codes),
                "vlm_ms": res.timing.vlm_ms,
                "total_ms": res.timing.total_ms,
                "status": status,
            }
        )
        print(
            f"{case['case_id']:<27} {res.verdict:<16} {expected_verdict:<16} "
            f"{res.timing.vlm_ms:>9.1f} {res.timing.total_ms:>10.1f} {status:>8}"
        )

    print("-" * len(header))
    avg_vlm = round(statistics.mean(vlm_times), 1)
    med_vlm = round(statistics.median(vlm_times), 1)
    acc_pct = round(passed / len(cases) * 100, 1)
    print(
        f"Accuracy: {passed}/{len(cases)} ({acc_pct:.1f}%) | "
        f"VLM avg={avg_vlm:.1f}ms, median={med_vlm:.1f}ms, max={max(vlm_times):.1f}ms | "
        f"Total avg={statistics.mean(total_times):.1f}ms"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": model_used,
        "hardware": settings.gpu_label,
        "passed": passed,
        "total": len(cases),
        "accuracy_pct": acc_pct,
        "avg_vlm_ms": avg_vlm,
        "median_vlm_ms": med_vlm,
        "cases": case_records,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved benchmark report -> {out_path}")

    if failures:
        print("\nFailure details:")
        for line in failures:
            print(f"  - {line}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run_benchmark()))
