"""Etherscan API tool implementations."""

import os
from typing import Literal
from urllib.parse import urlencode

import httpx


class EtherscanAPIError(Exception):
    """Raised when Etherscan API returns an error."""


# Etherscan V2 is a single multichain endpoint selected by a chainid parameter,
# not per-chain hostnames. https://docs.etherscan.io/etherscan-v2
ETHERSCAN_V2_BASE = "https://api.etherscan.io/v2/api"

CHAIN_IDS = {
    "ethereum": 1,
    "optimism": 10,
    "polygon": 137,
    "base": 8453,
    "arbitrum": 42161,
}


def _call_etherscan(
    module: str,
    action: str,
    chain: str = "ethereum",
    **params,
) -> str | list | dict:
    """Make a raw request to the Etherscan V2 API.

    Why raw httpx instead of a library?
    - Etherscan API is simple REST — no wrapper needed
    - Full control over headers, timeouts, retries
    """
    api_key = os.environ.get("ETHERSCAN_API_KEY", "")
    if not api_key:
        raise EtherscanAPIError(
            "ETHERSCAN_API_KEY not set. Get one free at https://etherscan.io/apis"
        )

    chain_id = CHAIN_IDS.get(chain, CHAIN_IDS["ethereum"])

    params |= {
        "chainid": chain_id,
        "module": module,
        "action": action,
        "apikey": api_key,
    }

    url = f"{ETHERSCAN_V2_BASE}?{urlencode(params)}"

    with httpx.Client(timeout=15.0) as client:
        response = client.get(url)
        response.raise_for_status()
        data = response.json()

    if data.get("status") == "0":
        raise EtherscanAPIError(f"Etherscan error: {data.get('message', data)}")

    return data.get("result", "")


# ── Tool functions ──────────────────────────────────────────────────────────────


def fetch_contract_code(
    contract_address: str,
    chain: Literal["ethereum", "arbitrum", "optimism", "polygon", "base"] = "ethereum",
) -> dict:
    """Fetch contract source code + ABI from Etherscan.

    This is a real tool function — the ReAct agent calls this directly.
    """
    try:
        result = _call_etherscan(
            module="contract",
            action="getsourcecode",
            chain=chain,
            address=contract_address,
        )
    except httpx.HTTPStatusError as e:
        raise EtherscanAPIError(
            f"Etherscan HTTP error {e.response.status_code}: {e.response.text}"
        )

    if isinstance(result, list):
        result = result[0] if result else {}

    source_code = result.get("SourceCode", "")
    abi = result.get("ABI", "")
    compiler_version = result.get("CompilerVersion", "")
    contract_name = result.get("ContractName", "")
    is_verified = bool(source_code)

    if not is_verified:
        return {
            "verified": False,
            "contract_address": contract_address,
            "chain": chain,
            "error": "Contract source code not verified on Etherscan.",
        }

    return {
        "verified": True,
        "contract_address": contract_address,
        "chain": chain,
        "contract_name": contract_name,
        "compiler_version": compiler_version,
        "source_code": source_code,
        "abi": abi,
    }


def get_transaction_history(
    contract_address: str,
    chain: Literal["ethereum", "arbitrum", "optimism", "polygon", "base"] = "ethereum",
    limit: int = 20,
) -> dict:
    """Fetch recent transactions for a contract."""
    api_key = os.environ.get("ETHERSCAN_API_KEY", "")
    if not api_key:
        return {
            "transactions": [],
            "error": "ETHERSCAN_API_KEY not set — transactions history unavailable",
        }

    try:
        result = _call_etherscan(
            module="account",
            action="txlist",
            chain=chain,
            address=contract_address,
            startblock=0,
            endblock=99999999,
            sort="desc",
        )
    except httpx.HTTPStatusError as e:
        raise EtherscanAPIError(
            f"Etherscan HTTP error {e.response.status_code}: {e.response.text}"
        )

    if isinstance(result, str):
        return {"transactions": [], "error": result}

    normalized = []
    for tx in result[:limit]:
        normalized.append({
            "hash": tx.get("hash", ""),
            "from": tx.get("from", ""),
            "to": tx.get("to", ""),
            "value": tx.get("value", ""),
            "timestamp": tx.get("timeStamp", ""),
            "block_number": tx.get("blockNumber", ""),
        })

    return {"transactions": normalized}


def get_holders(
    contract_address: str,
    chain: Literal["ethereum", "arbitrum", "optimism", "polygon", "base"] = "ethereum",
) -> dict:
    """Estimate top token holders from recent transfer history.

    Note: this is an approximation derived from the most recent token transfers
    (Etherscan's free tier does not expose a holders endpoint). It tracks net
    flow per address (inbound minus outbound) over the sampled transfers, so it
    reflects recent activity rather than absolute on-chain balances.
    """
    api_key = os.environ.get("ETHERSCAN_API_KEY", "")
    if not api_key:
        return {
            "holders": [],
            "error": "ETHERSCAN_API_KEY not set — holders data unavailable",
        }

    try:
        result = _call_etherscan(
            module="account",
            action="tokentx",
            chain=chain,
            address=contract_address,
            startblock=0,
            endblock=99999999,
            sort="desc",
        )
    except httpx.HTTPStatusError as e:
        raise EtherscanAPIError(
            f"Etherscan HTTP error {e.response.status_code}: {e.response.text}"
        )

    if isinstance(result, str):
        return {"holders": [], "error": result}

    from collections import defaultdict
    net_flow: dict[str, int] = defaultdict(int)
    for tx in result[:1000]:
        try:
            value = int(tx.get("value", 0))
        except (TypeError, ValueError):
            continue
        to_addr = tx.get("to", "")
        from_addr = tx.get("from", "")
        if to_addr:
            net_flow[to_addr] += value
        if from_addr:
            net_flow[from_addr] -= value

    # Only positive net holders are meaningful as "top holders".
    top_holders = sorted(
        ((addr, bal) for addr, bal in net_flow.items() if bal > 0),
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    return {
        "contract_address": contract_address,
        "chain": chain,
        "is_approximation": True,
        "top_holders": [
            {"address": addr, "net_balance": str(balance)}
            for addr, balance in top_holders
        ],
    }
