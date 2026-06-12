"""Lightweight static vulnerability scanner for Solidity source code.

This backs the `GetAuditData` tool. The original implementation was a stub that
pointed at an unbuilt RAG service; this provides a self-contained, deterministic
pattern scan so the tool returns real findings for the code it is given.

It is intentionally a heuristic (regex over source text), not a full analyzer —
findings are signals worth a human's attention, mapped to SWC IDs where relevant.
"""

from __future__ import annotations

import re


# Each pattern: (id, title, severity, regex, description)
# Severity uses the same scale as RiskLevel: low | medium | high | critical.
_PATTERNS: list[tuple[str, str, str, re.Pattern, str]] = [
    (
        "SWC-115",
        "Authorization via tx.origin",
        "high",
        re.compile(r"\btx\.origin\b"),
        "Using tx.origin for authorization is phishing-prone; prefer msg.sender.",
    ),
    (
        "SWC-112",
        "Use of delegatecall",
        "high",
        re.compile(r"\.delegatecall\b"),
        "delegatecall executes external code in this contract's storage context; "
        "a malicious or upgradeable target can hijack state.",
    ),
    (
        "SWC-106",
        "Unprotected selfdestruct",
        "critical",
        re.compile(r"\b(selfdestruct|suicide)\s*\("),
        "selfdestruct can remove the contract and forward funds; ensure it is "
        "access-controlled.",
    ),
    (
        "SWC-104",
        "Unchecked low-level call",
        "medium",
        re.compile(r"\.call\s*[\({]"),
        "Low-level .call return values must be checked; ignoring them hides failures.",
    ),
    (
        "SWC-116",
        "Reliance on block.timestamp",
        "low",
        re.compile(r"\bblock\.timestamp\b|\bnow\b"),
        "block.timestamp is miner-influenceable within a small window; avoid using "
        "it for randomness or tight time checks.",
    ),
    (
        "SWC-120",
        "Weak randomness source",
        "medium",
        re.compile(r"\bblockhash\s*\(|\bblock\.difficulty\b|\bblock\.prevrandao\b"),
        "On-chain values like blockhash/difficulty are predictable and unsafe as a "
        "randomness source.",
    ),
    (
        "SWC-101",
        "Possible unchecked arithmetic",
        "low",
        re.compile(r"\bunchecked\s*\{"),
        "Arithmetic in an unchecked block bypasses overflow protection; confirm the "
        "bounds are guaranteed.",
    ),
    (
        "SWC-100",
        "Public/external mint or burn",
        "high",
        re.compile(r"function\s+(mint|burn)\w*\s*\([^)]*\)\s*(public|external)", re.IGNORECASE),
        "Externally callable mint/burn must be access-controlled to prevent supply "
        "manipulation.",
    ),
]


def scan_contract_code(contract_code: str, top_k: int = 5) -> dict:
    """Scan Solidity source for known risky patterns.

    Args:
        contract_code: The contract source text.
        top_k: Maximum number of findings to return (ranked by severity).

    Returns:
        Dict with a `findings` list and summary counts.
    """
    if not contract_code or not contract_code.strip():
        return {
            "findings": [],
            "scanned": False,
            "note": "No contract source provided to scan.",
        }

    severity_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    findings: list[dict] = []

    for swc_id, title, severity, pattern, description in _PATTERNS:
        matches = pattern.findall(contract_code)
        if matches:
            findings.append({
                "swc_id": swc_id,
                "title": title,
                "severity": severity,
                "occurrences": len(matches),
                "description": description,
            })

    findings.sort(key=lambda f: (severity_rank.get(f["severity"], 99), -f["occurrences"]))
    top = findings[: max(0, top_k)]

    return {
        "scanned": True,
        "findings": top,
        "total_findings": len(findings),
        "note": (
            "Heuristic static scan over provided source. Findings are signals, not "
            "confirmed vulnerabilities — verify in context."
        ),
    }
