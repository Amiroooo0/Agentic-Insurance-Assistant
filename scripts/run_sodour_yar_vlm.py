"""Runs REAL local VLM extraction (Ollama qwen3.5:4b) over synthetic vehicle card PNGs on RTX 4050 GPU."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from bimeh_ai.config import settings
from bimeh_ai.core.jalali import today_jalali_pair
from bimeh_ai.tools.sodour_yar import extract_card_with_ollama_vlm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _find_browser() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome") or "",
        shutil.which("msedge") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def _svg_to_png(svg_path: Path, png_path: Path) -> bool:
    browser = _find_browser()
    if not browser:
        return False
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        f"--screenshot={png_path}",
        "--window-size=840,500",
        svg_path.resolve().as_uri(),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=30, capture_output=True)
        return png_path.exists()
    except Exception:
        return False


def main() -> None:
    cards_dir = settings.data_dir / "synthetic_cards"
    manifest = json.loads((cards_dir / "manifest.json").read_text(encoding="utf-8"))
    _, ref_j = today_jalali_pair(settings.resolve_reference_iso())
    out_file = settings.data_dir / "generated" / "sodour_yar_vlm_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for case in manifest:
        cid = case["case_id"]
        svg = cards_dir / f"{cid}.svg"
        png = cards_dir / f"{cid}.png"
        if not png.exists():
            ok = _svg_to_png(svg, png)
            if not ok:
                print(f"[sodour-yar] Could not render PNG for {cid}; skipping VLM.")
                continue
        print(f"[sodour-yar] Running VLM ({settings.ollama_vision_model}) on {png.name}...")
        try:
            verdict = extract_card_with_ollama_vlm(
                png,
                case_id=cid,
                claimed_usage_on_order=case.get("claimed_usage_on_order"),
                reference_jalali=ref_j,
            )
            results[cid] = verdict.model_dump()
            print(
                f"  -> status={verdict.status} (expected={case['expected_status']}) "
                f"| issues={[i.code for i in verdict.issues]} | {verdict.latency_ms/1000:.1f}s"
            )
        except Exception as exc:
            print(f"  -> VLM error on {cid}: {exc}")

    if results:
        out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(results)} VLM verdicts -> {out_file}")


if __name__ == "__main__":
    main()
