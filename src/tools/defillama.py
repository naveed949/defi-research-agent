"""DeFiLlama API tool implementations."""

import httpx


LLAMA_BASE = "https://api.llama.fi"


def _get(path: str) -> dict | list:
    with httpx.Client(timeout=20.0) as client:
        response = client.get(f"{LLAMA_BASE}{path}")
        response.raise_for_status()
        return response.json()


# ── Tool functions ──────────────────────────────────────────────────────────────


def get_protocol_tvl(protocol_slug: str) -> dict:
    """Get TVL and protocol metadata from DeFiLlama.

    Endpoint: GET /protocol/{slug}
    Calculates current TVL from currentChainTvls (sum of all chains).
    TVL history available for trend analysis.
    """
    try:
        data = _get(f"/protocol/{protocol_slug}")
    except httpx.HTTPStatusError as e:
        return {"error": f"DeFiLlama HTTP {e.response.status_code}: {e.response.text}"}
    except Exception as e:
        return {"error": str(e)}

    # Calculate current total TVL — sum of currentChainTvls
    cct = data.get("currentChainTvls", {})
    current_total_tvl = sum(cct.values()) if isinstance(cct, dict) else 0.0

    # TVL history — last entry for trend
    tvl_list = data.get("tvl", [])
    if tvl_list and isinstance(tvl_list, list):
        latest = tvl_list[-1]
        latest_tvl = latest.get("totalLiquidityUSD", 0)

        # 7d ago value for change calc
        if len(tvl_list) >= 2:
            week_ago = tvl_list[-8] if len(tvl_list) >= 8 else tvl_list[0]
            week_ago_tvl = week_ago.get("totalLiquidityUSD", 1)
            change_7d = ((latest_tvl - week_ago_tvl) / week_ago_tvl * 100) if week_ago_tvl else 0

            # 1d ago
            if len(tvl_list) >= 2:
                day_ago = tvl_list[-2]
                day_ago_tvl = day_ago.get("totalLiquidityUSD", 1)
                change_1d = ((latest_tvl - day_ago_tvl) / day_ago_tvl * 100) if day_ago_tvl else 0
            else:
                change_1d = 0
        else:
            change_7d = 0
            change_1d = 0

        # Last 30 days for sparkline
        recent_tvl = [
            {"date": p["date"], "tvl": p["totalLiquidityUSD"]}
            for p in tvl_list[-31:]
        ]
    else:
        latest_tvl = current_total_tvl
        change_1d = 0
        change_7d = 0
        recent_tvl = []

    return {
        "slug": protocol_slug,
        "name": data.get("name", ""),
        "category": data.get("category", ""),
        "chains": list(cct.keys()) if isinstance(cct, dict) else [],
        "current_tvl_usd": current_total_tvl,
        "tvl_history": recent_tvl,
        "change_1d_pct": change_1d,
        "change_7d_pct": change_7d,
        "audit_links": data.get("audit_links", []),
        "website": data.get("url", ""),
    }


def get_yield_data(protocol_slug: str, chain: str | None = None) -> dict:
    """Get yield pool data from DeFiLlama.

    Endpoint: GET /pools/{protocol_slug}
    Returns pools with token, APY%, chain, and TVL.
    Note: the pools endpoint returns raw pool data, schema varies — normalize what we can.
    """
    try:
        raw = _get(f"/pools/{protocol_slug}")
    except httpx.HTTPStatusError as e:
        return {"error": f"DeFiLlama HTTP {e.response.status_code}: {e.response.text}"}
    except Exception as e:
        return {"error": str(e)}

    # Handle different response shapes
    if isinstance(raw, dict):
        pools = raw.get("data", raw.get("pools", []))
    elif isinstance(raw, list):
        pools = raw
    else:
        pools = []

    # Filter by chain if specified
    if chain:
        pools = [p for p in pools if chain.lower() in str(p.get("chain", "")).lower()]

    normalized = []
    for pool in pools[:20]:
        # Normalize common field names across DeFiLlama pool schemas
        normalized.append({
            "symbol": pool.get("symbol", pool.get("pool", "")),
            "apy": pool.get("apy", pool.get("apyBase", 0)),
            "apy_reward": pool.get("apyReward", 0),
            "chain": pool.get("chain", ""),
            "tvl_usd": pool.get("tvlUsd", pool.get("tvl", 0)),
            "pool_address": pool.get("pool", pool.get("address", "")),
        })

    return {
        "protocol_slug": protocol_slug,
        "chain_filter": chain,
        "pools": normalized,
    }


def search_protocols(query: str) -> dict:
    """Search DeFiLlama for protocols by name or category.

    Endpoint: GET /protocols?search={query}
    Useful for looking up slugs when user only knows the protocol name.
    """
    try:
        protocols = _get(f"/protocols?search={query}")
    except httpx.HTTPStatusError as e:
        return {"error": f"DeFiLlama HTTP {e.response.status_code}: {e.response.text}"}
    except Exception as e:
        return {"error": str(e)}

    if not protocols:
        return {"results": [], "query": query}

    results = []
    for proto in protocols[:10]:
        # DeFiLlama protocols endpoint returns different shape than protocol/{slug}
        cct = proto.get("currentChainTvls") or {}
        tvl = proto.get("tvl")

        # Prefer the sum of per-chain TVLs; fall back to the flat `tvl` field
        # (the /protocols list endpoint often omits currentChainTvls).
        if isinstance(cct, dict) and cct:
            tvl_value = float(sum(cct.values()))
        elif tvl is not None:
            tvl_value = float(tvl)
        else:
            tvl_value = 0.0

        results.append({
            "name": proto.get("name", ""),
            "slug": proto.get("slug", ""),
            "category": proto.get("category", ""),
            "chains": list(cct.keys()) if isinstance(cct, dict) else [],
            "tvl": tvl_value,
        })

    return {
        "query": query,
        "results": results,
    }
