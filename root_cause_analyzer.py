"""
RootCauseAnalyzer: uses the Claude API to explain *why* a purchase order is
at risk (given its quantitative signals) and to recommend concrete
mitigation actions, then to prioritize action across multiple at-risk POs.

Uses Claude Opus 4.6 with adaptive thinking. Structured outputs
(`output_config.format`) are not documented as supported on Opus 4.6, so
responses are constrained via prompt instructions instead and parsed
defensively, with one retry if the model's output isn't valid JSON.
"""

from __future__ import annotations

import json
import re
from typing import Optional

import anthropic
from loguru import logger

from config import API_KEYS, LOG_DIR

logger.add(
    LOG_DIR / "root_cause_analyzer.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)


class RootCauseAnalyzerError(Exception):
    """Raised when Claude fails to produce a usable root-cause analysis."""


class RootCauseAnalyzer:
    MODEL = "claude-opus-4-6"
    # Adaptive thinking tokens count against max_tokens on this model family,
    # so this is sized well above what the JSON response itself needs.
    MAX_TOKENS = 4096

    ANALYSIS_SYSTEM_PROMPT = (
        "You are a senior supply chain risk analyst advising operations and procurement "
        "leaders. Given quantitative risk signals for a purchase order, identify the most "
        "likely root cause of its disruption risk and recommend concrete, business-focused "
        "mitigation actions a supply chain manager could act on this week. Ground every "
        "recommendation in the specific signals provided rather than generic advice. "
        "Respond with a single JSON object and nothing else — no markdown code fences, "
        "no commentary before or after the JSON."
    )

    ANALYSIS_SCHEMA_HINT = """{
  "po_id": "<string>",
  "risk_level": "<low|medium|high|critical>",
  "root_cause": "<one to two sentence explanation of the primary driver of risk>",
  "contributing_factors": ["<factor 1>", "<factor 2>", "..."],
  "mitigation_strategies": [
    {
      "action": "<specific action to take>",
      "rationale": "<why this addresses the root cause>",
      "expected_impact": "<what improves and by roughly how much, if estimable>",
      "timeframe": "<e.g. immediate, this week, next 30 days>"
    }
  ]
}
The "mitigation_strategies" array must contain EXACTLY 3 items, ordered by expected impact."""

    PRIORITIZATION_SYSTEM_PROMPT = (
        "You are a senior supply chain risk analyst. You will be given root-cause analyses "
        "for several purchase orders that are already flagged as high-risk. Rank them by "
        "business urgency and produce a consolidated, de-duplicated action list a supply "
        "chain manager can execute this week. Respond with a single JSON object and nothing "
        "else — no markdown code fences, no commentary before or after the JSON."
    )

    PRIORITIZATION_SCHEMA_HINT = """{
  "priority_order": [
    {"po_id": "<string>", "rank": 1, "urgency_reason": "<why this PO ranks here>"}
  ],
  "consolidated_actions": [
    {
      "action": "<specific action>",
      "applies_to_pos": ["<po_id>", "..."],
      "priority": "<immediate|this_week|monitor>"
    }
  ]
}"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        effort: str = "medium",
    ):
        key = api_key or API_KEYS.get("anthropic")
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self.model = model or self.MODEL
        self.max_tokens = max_tokens or self.MAX_TOKENS
        self.effort = effort

    def _call_claude(self, system: str, user_content: str) -> str:
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                messages=[{"role": "user", "content": user_content}],
            )
        except anthropic.RateLimitError as exc:
            logger.error(f"Claude rate limited: {exc}")
            raise RootCauseAnalyzerError(f"Rate limited by Claude API: {exc}") from exc
        except anthropic.AuthenticationError as exc:
            logger.error(f"Claude authentication failed: {exc}")
            raise RootCauseAnalyzerError(
                "Claude API authentication failed; check ANTHROPIC_API_KEY"
            ) from exc
        except anthropic.APIConnectionError as exc:
            logger.error(f"Claude connection error: {exc}")
            raise RootCauseAnalyzerError(f"Failed to reach Claude API: {exc}") from exc
        except anthropic.APIStatusError as exc:
            logger.error(f"Claude API error ({exc.status_code}): {exc.message}")
            raise RootCauseAnalyzerError(f"Claude API error: {exc.message}") from exc

        if response.stop_reason == "refusal":
            logger.warning("Claude declined to analyze this request (stop_reason=refusal)")
            raise RootCauseAnalyzerError("Claude declined to analyze this request")

        if response.stop_reason == "max_tokens":
            logger.warning(
                f"Response hit max_tokens ({self.max_tokens}); output may be truncated. "
                "Consider raising max_tokens."
            )

        return "".join(block.text for block in response.content if block.type == "text")

    @staticmethod
    def _parse_json(raw_text: str) -> dict:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
            cleaned = cleaned.rstrip("`").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RootCauseAnalyzerError(
                f"Claude returned invalid JSON: {exc}. Raw response (truncated): {raw_text[:500]!r}"
            ) from exc

    def _call_and_parse(self, system: str, user_content: str, context: str) -> dict:
        try:
            raw = self._call_claude(system, user_content)
            return self._parse_json(raw)
        except RootCauseAnalyzerError as exc:
            logger.warning(f"{context}: retrying after error: {exc}")
            retry_content = (
                user_content
                + "\n\nYour previous response was not valid JSON matching the required "
                "schema. Respond again with ONLY the JSON object, no other text."
            )
            try:
                raw = self._call_claude(system, retry_content)
                return self._parse_json(raw)
            except RootCauseAnalyzerError as retry_exc:
                logger.error(f"{context}: failed after retry: {retry_exc}")
                raise

    def _build_analysis_prompt(self, po_id: str, signals: dict) -> str:
        lines = [f"Purchase Order: {po_id}", "", "Risk signals:"]
        for key, value in signals.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
        lines.append("Required JSON response shape:")
        lines.append(self.ANALYSIS_SCHEMA_HINT)
        return "\n".join(lines)

    def analyze_root_cause(self, po_id: str, signals: dict) -> dict:
        """
        signals: e.g. {"delay_rate": 0.42, "avg_delay_days": 6.5,
        "weather_risk_score": 0.71, "congestion_risk_score": 0.55,
        "supplier_health_score": 0.38, "negative_news_signals": 2}
        """
        if not signals:
            raise RootCauseAnalyzerError(f"No risk signals provided for PO '{po_id}'")

        logger.info(f"Analyzing root cause for PO '{po_id}'")
        user_content = self._build_analysis_prompt(po_id, signals)
        result = self._call_and_parse(
            self.ANALYSIS_SYSTEM_PROMPT, user_content, f"Root cause analysis for PO '{po_id}'"
        )
        result.setdefault("po_id", po_id)

        strategies = result.get("mitigation_strategies", [])
        if len(strategies) != 3:
            logger.warning(
                f"Expected exactly 3 mitigation strategies for PO '{po_id}', got {len(strategies)}"
            )

        logger.info(f"Root cause analysis complete for PO '{po_id}': risk_level={result.get('risk_level')}")
        return result

    def prioritize_actions(self, analyses: list[dict]) -> dict:
        if not analyses:
            raise RootCauseAnalyzerError("No PO analyses provided to prioritize")

        logger.info(f"Prioritizing actions across {len(analyses)} purchase orders")

        lines = [
            "Root-cause analyses for multiple high-risk purchase orders:",
            "",
        ]
        for analysis in analyses:
            lines.append(
                f"- PO {analysis.get('po_id')}: risk_level={analysis.get('risk_level')}, "
                f"root_cause=\"{analysis.get('root_cause')}\""
            )
        lines.append("")
        lines.append("Required JSON response shape:")
        lines.append(self.PRIORITIZATION_SCHEMA_HINT)

        result = self._call_and_parse(
            self.PRIORITIZATION_SYSTEM_PROMPT, "\n".join(lines), "Action prioritization"
        )

        logger.info(
            f"Prioritization complete: {len(result.get('priority_order', []))} POs ranked, "
            f"{len(result.get('consolidated_actions', []))} consolidated actions"
        )
        return result


if __name__ == "__main__":
    analyzer = RootCauseAnalyzer()

    po_signals = {
        "PO-1001": {
            "delay_rate": 0.42,
            "avg_delay_days": 6.5,
            "weather_risk_score": 0.71,
            "congestion_risk_score": 0.55,
            "supplier_health_score": 0.38,
            "negative_news_signals": 2,
        },
        "PO-1002": {
            "delay_rate": 0.15,
            "avg_delay_days": 1.2,
            "weather_risk_score": 0.10,
            "congestion_risk_score": 0.80,
            "supplier_health_score": 0.85,
            "negative_news_signals": 0,
        },
    }

    analyses = [analyzer.analyze_root_cause(po_id, signals) for po_id, signals in po_signals.items()]
    for analysis in analyses:
        logger.info(f"\n{json.dumps(analysis, indent=2)}")

    priorities = analyzer.prioritize_actions(analyses)
    logger.info(f"\n{json.dumps(priorities, indent=2)}")
