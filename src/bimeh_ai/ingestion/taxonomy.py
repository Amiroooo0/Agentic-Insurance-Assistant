"""YAML-driven dynamic domain taxonomy, branch-directory filter, and CTA resolver (zero hardcoded post IDs)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from bimeh_ai.config import settings
from bimeh_ai.core.persian import normalize_persian


@dataclass(frozen=True)
class TaxonomyConfig:
    raw: dict[str, Any]
    allowed_ctas: dict[str, dict[str, str]]
    domains: dict[str, dict[str, Any]]
    intent_keywords: dict[str, list[str]]
    branch_patterns: dict[str, list[str]]

    @property
    def allowed_urls(self) -> dict[str, str]:
        return {cfg["url"]: cfg["label_fa"] for cfg in self.allowed_ctas.values()}

    def domain_label_fa(self, domain: str) -> str:
        return str(self.domains.get(domain, {}).get("label_fa", domain))

    def excluded_domains(self, domain: str) -> list[str]:
        return list(self.domains.get(domain, {}).get("excludes", []))

    def is_branch_directory(self, title: str, url: str) -> bool:
        u = (url or "").lower()
        t = normalize_persian(title or "")
        excl = self.branch_patterns.get("url_exclude_substrings", [])
        if not any(ex in u for ex in excl):
            if any(pat in u for pat in self.branch_patterns.get("url_substrings", [])):
                return True
        return any(normalize_persian(pat) in t for pat in self.branch_patterns.get("title_substrings", []))

    def classify_domain(self, text: str, *, fallback_title: str = "") -> tuple[str, float]:
        """Weighted keyword scoring returning (domain_scope, confidence 0..1)."""
        import re

        text_n = normalize_persian(text, expand_colloquial=True).lower()
        title_n = normalize_persian(fallback_title, expand_colloquial=True).lower()
        # Exclude simile comparisons ("مثل ماشین صفر") when counting primary vehicle mentions
        text_no_simile = re.sub(r"(?:مثل|مانند|شبیه)\s+(?:یک\s+)?(?:ماشین|خودرو|سواری|موتور(?:سیکلت|\s+سیکلت)?)", " ", text_n)

        car_markers = ("پراید", "پژو", "سمند", "تیبا", "دنا", "ماشین", "خودرو", "سواری", "کامیون", "وانت", "پیکان", "سپند", "تاکسی")
        moto_count = sum(text_no_simile.count(m) for m in ("موتور", "متور", "هوندا"))
        car_count = sum(len(re.findall(re.escape(cm), text_no_simile)) for cm in car_markers)

        # Priority tie-breaking handles multi-mention insurance queries cleanly
        priority = (
            "motorcycle",
            "health",
            "social_security",
            "travel",
            "fire",
            "car_body",
            "car_thirdparty",
        )
        scores: dict[str, float] = {}
        explicit_product_bonus: dict[str, tuple[str, ...]] = {
            "motorcycle": ("موتور", "متور", "موتورسیکلت", "موتور سیکلت", "موتور برقی", "هوندا کلیک", "هوندا", "گواهینامه موتور"),
            "car_body": ("بیمه بدنه", "بازدید بدنه", "بازدید آنلاین"),
            "health": ("بیمه تکمیلی", "درمان تکمیلی"),
            "travel": ("بیمه مسافرتی",),
            "fire": ("بیمه آتش سوزی", "آتش سوزی"),
            "social_security": ("تامین اجتماعی", "خویش فرما", "مشاغل آزاد"),
            "car_thirdparty": ("بیمه شخص ثالث", "شخص ثالث", "بیمه ثالث"),
        }
        for dom in priority:
            kws = sorted(
                (normalize_persian(k, expand_colloquial=True).lower() for k in self.domains.get(dom, {}).get("keywords", [])),
                key=len,
                reverse=True,
            )
            matched_q: list[str] = []
            q_hits = 0.0
            for k in kws:
                if not k or k not in text_n:
                    continue
                # Avoid double-counting substrings already covered by a longer matched keyword (e.g. "ثالث" inside "شخص ثالث")
                if any(k in prev for prev in matched_q):
                    continue
                if dom == "car_thirdparty" and k in ("ماشین", "خودرو", "سواری") and k not in text_no_simile:
                    continue
                matched_q.append(k)
                q_hits += 1.5 if len(k.split()) >= 2 else 1.0
            matched_t: list[str] = []
            t_hits = 0.0
            for k in kws:
                if not k or k not in title_n:
                    continue
                if any(k in prev for prev in matched_t):
                    continue
                matched_t.append(k)
                t_hits += 0.8 if len(k.split()) >= 2 else 0.5
            # Motorcycle-specific entities outrank generic third-party terms (motorcycles also use third-party!)
            bonus_val = 9.0 if dom == "motorcycle" else 6.0
            has_bonus_kw = any(
                normalize_persian(p, expand_colloquial=True).lower() in text_n
                for p in explicit_product_bonus.get(dom, ())
            )
            if dom == "car_thirdparty" and has_bonus_kw and moto_count > 0 and car_count <= moto_count:
                # Motorcycles also carry third-party insurance; don't let "شخص ثالث" steal a motorcycle query!
                has_bonus_kw = False
            bonus = bonus_val if has_bonus_kw else 0.0
            if q_hits > 0 or bonus > 0:
                scores[dom] = q_hits * 2.0 + t_hits + bonus
            elif t_hits > 0:
                scores[dom] = t_hits

        if not scores:
            return "general", 0.0
        best_dom = max(priority, key=lambda d: (scores.get(d, 0.0), 1 if d == "motorcycle" else 0))
        top_score = scores[best_dom]
        total = sum(scores.values())
        return best_dom, round(min(1.0, top_score / max(total, 1e-6)), 3)

    def classify_content_type(self, title: str, url: str) -> str:
        if self.is_branch_directory(title, url):
            return "branch_directory"
        t = normalize_persian(title)
        regulatory_kw = (
            "قانون",
            "بخشنامه",
            "دستور جدید",
            "دیه",
            "کروکی",
            "بخشودگی",
            "دیرکرد",
            "راننده‌محور",
            "گواهینامه",
            "تعهدات",
            "تکمیلی",
            "مشاغل آزاد",
            "بازدید",
            "انتقال",
            "عواقب",
            "الکترونیکی",
            "کاغذزدایی",
        )
        if any(normalize_persian(k) in t for k in regulatory_kw):
            return "regulatory_guide"
        return "service_guide"

    def resolve_cta(
        self,
        domain: str,
        *,
        is_installment: bool = False,
        force_escalate: bool = False,
    ) -> tuple[str, str]:
        if force_escalate:
            c = self.allowed_ctas["contact"]
            return c["url"], c["label_fa"]
        if is_installment and domain == "car_body" and "installment_body" in self.allowed_ctas:
            c = self.allowed_ctas["installment_body"]
            return c["url"], c["label_fa"]
        if is_installment and domain in ("car_thirdparty", "general"):
            c = self.allowed_ctas["installment_thirdparty"]
            return c["url"], c["label_fa"]
        cta_key = self.domains.get(domain, {}).get("default_cta_key", "contact")
        c = self.allowed_ctas.get(cta_key, self.allowed_ctas["contact"])
        return c["url"], c["label_fa"]


@lru_cache(maxsize=4)
def load_taxonomy(path: str | None = None) -> TaxonomyConfig:
    p = Path(path) if path else settings.taxonomy_path
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return TaxonomyConfig(
        raw=data,
        allowed_ctas=data.get("allowed_ctas", {}),
        domains=data.get("domains", {}),
        intent_keywords=data.get("intent_keywords", {}),
        branch_patterns=data.get("branch_directory_patterns", {}),
    )
