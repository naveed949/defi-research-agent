"""Unit tests for Etherscan helpers (network layer mocked)."""

from src.tools import etherscan


def test_chain_ids_cover_supported_chains():
    assert etherscan.CHAIN_IDS["ethereum"] == 1
    assert etherscan.CHAIN_IDS["arbitrum"] == 42161
    assert etherscan.CHAIN_IDS["base"] == 8453


def test_get_holders_requires_api_key(monkeypatch):
    monkeypatch.delenv("ETHERSCAN_API_KEY", raising=False)
    out = etherscan.get_holders("0xabc")
    assert out["holders"] == []
    assert "error" in out


def test_get_holders_computes_net_balance(monkeypatch):
    monkeypatch.setenv("ETHERSCAN_API_KEY", "test")
    transfers = [
        {"from": "0x0", "to": "0xA", "value": "100"},
        {"from": "0xA", "to": "0xB", "value": "30"},   # A sends 30 to B
        {"from": "0x0", "to": "0xB", "value": "10"},
    ]
    monkeypatch.setattr(etherscan, "_call_etherscan", lambda **kw: transfers)

    out = etherscan.get_holders("0xtoken")
    balances = {h["address"]: int(h["net_balance"]) for h in out["top_holders"]}
    # A: +100 -30 = 70 ; B: +30 +10 = 40
    assert balances["0xA"] == 70
    assert balances["0xB"] == 40
    # top holder is A
    assert out["top_holders"][0]["address"] == "0xA"
    assert out["is_approximation"] is True


def test_get_holders_handles_string_error(monkeypatch):
    monkeypatch.setenv("ETHERSCAN_API_KEY", "test")
    monkeypatch.setattr(etherscan, "_call_etherscan", lambda **kw: "No transactions found")
    out = etherscan.get_holders("0xtoken")
    assert out["holders"] == []
    assert "error" in out
