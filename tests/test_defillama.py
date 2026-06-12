"""Unit tests for DeFiLlama response normalization (network layer mocked)."""

import pytest

from src.tools import defillama


def test_get_protocol_tvl_sums_chain_tvls(monkeypatch):
    fake = {
        "name": "Aave V3",
        "category": "Lending",
        "currentChainTvls": {"Ethereum": 1000.0, "Arbitrum": 500.0},
        "tvl": [
            {"date": 1, "totalLiquidityUSD": 100.0},
            {"date": 2, "totalLiquidityUSD": 110.0},
        ],
        "url": "https://aave.com",
    }
    monkeypatch.setattr(defillama, "_get", lambda path: fake)

    out = defillama.get_protocol_tvl("aave-v3")
    assert out["current_tvl_usd"] == 1500.0
    assert out["name"] == "Aave V3"
    assert set(out["chains"]) == {"Ethereum", "Arbitrum"}


def test_get_protocol_tvl_handles_error(monkeypatch):
    def boom(path):
        raise RuntimeError("network down")

    monkeypatch.setattr(defillama, "_get", boom)
    out = defillama.get_protocol_tvl("aave-v3")
    assert "error" in out


def test_search_protocols_normalizes_results(monkeypatch):
    fake = [
        {"name": "Aave", "slug": "aave", "category": "Lending",
         "currentChainTvls": {"Ethereum": 10.0}},
        {"name": "Curve", "slug": "curve", "category": "DEX", "tvl": 42.0},
    ]
    monkeypatch.setattr(defillama, "_get", lambda path: fake)

    out = defillama.search_protocols("a")
    assert out["query"] == "a"
    assert len(out["results"]) == 2
    assert out["results"][0]["tvl"] == 10.0
    assert out["results"][1]["tvl"] == 42.0


def test_get_yield_data_filters_by_chain(monkeypatch):
    fake = {"data": [
        {"symbol": "USDC", "apy": 3.0, "chain": "Ethereum", "tvlUsd": 5.0, "pool": "p1"},
        {"symbol": "USDC", "apy": 4.0, "chain": "Arbitrum", "tvlUsd": 6.0, "pool": "p2"},
    ]}
    monkeypatch.setattr(defillama, "_get", lambda path: fake)

    out = defillama.get_yield_data("aave-v3", chain="arbitrum")
    assert len(out["pools"]) == 1
    assert out["pools"][0]["chain"] == "Arbitrum"
