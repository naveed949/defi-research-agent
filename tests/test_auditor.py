"""Unit tests for the static contract auditor."""

from src.tools.auditor import scan_contract_code


def test_empty_input_is_not_scanned():
    result = scan_contract_code("")
    assert result["scanned"] is False
    assert result["findings"] == []


def test_detects_tx_origin():
    code = "require(tx.origin == owner);"
    result = scan_contract_code(code)
    ids = {f["swc_id"] for f in result["findings"]}
    assert "SWC-115" in ids


def test_detects_selfdestruct_as_critical_and_ranks_first():
    code = """
        function kill() public { selfdestruct(payable(msg.sender)); }
        function ping() public { require(block.timestamp > 0); }
    """
    result = scan_contract_code(code)
    assert result["findings"], "expected at least one finding"
    # selfdestruct is critical and must outrank the low-severity timestamp check.
    assert result["findings"][0]["swc_id"] == "SWC-106"
    assert result["findings"][0]["severity"] == "critical"


def test_top_k_limits_results():
    code = """
        tx.origin; .delegatecall(x); selfdestruct(a); .call(b);
        block.timestamp; unchecked { y += 1; }
    """
    result = scan_contract_code(code, top_k=2)
    assert len(result["findings"]) == 2
    assert result["total_findings"] >= 2


def test_clean_code_has_no_findings():
    code = "function add(uint a, uint b) public pure returns (uint) { return a + b; }"
    result = scan_contract_code(code)
    assert result["scanned"] is True
    assert result["findings"] == []
