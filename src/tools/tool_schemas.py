"""
Tool definitions for the On-Chain Research Agent.

Each tool is a TypedDict class — LangGraph uses these to know:
1. What tool to call (name from class)
2. When to call it (description — LLM's only guide)
3. What arguments to pass (fields with docstrings)

The description is the UX contract between LLM and tool.
Write it like documentation for a distracted senior engineer.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class FetchContractCode(BaseModel):
    """Fetch the verified source code of a deployed smart contract from Etherscan.

    Use when: User provides a contract address they want audited or researched.
    Do NOT use for: EOA (externally owned) wallets — only deployed contract addresses.
    
    Returns: Contract ABI, source code, Solidity version, and contract name.
    """

    contract_address: str = Field(
        description="Ethereum address of the deployed smart contract (0x...)"
    )
    chain: Literal["ethereum", "arbitrum", "optimism", "polygon", "base"] = Field(
        default="ethereum",
        description="Blockchain network where the contract is deployed",
    )


class GetProtocolTVL(BaseModel):
    """Fetch Total Value Locked (TVL) and protocol metrics from DeFiLlama.

    Use when: User asks about a protocol's size, safety, or market position.
    TVL trend is a strong proxy for trust and market confidence.
    
    Returns: Current TVL, 24h change, 7d change, and category ranking.
    """

    protocol_slug: str = Field(
        description="DeFiLlama protocol slug (e.g. 'aave', 'uniswap', 'compound'). "
                    "Found in the protocol's URL: defillama.com/protocol/{slug}",
    )


class GetYieldData(BaseModel):
    """Fetch current yield/APY data for a DeFi protocol from DeFiLlama.

    Use when: User asks about yield opportunities or compares returns.
    Combine with TVL to assess if yields are sustainable (high TVL + high APY = likely safe).
    
    Returns: List of pools with token, APY%, chain, and TVL per pool.
    """

    protocol_slug: str = Field(
        description="DeFiLlama protocol slug (e.g. 'aave-v3', 'uniswap-v3')",
    )
    chain: Optional[str] = Field(
        default=None,
        description="Filter by chain (e.g. 'ethereum', 'arbitrum'). Leave null for all chains.",
    )


class GetAuditData(BaseModel):
    """Search the Smart Contract Auditor's RAG database for known vulnerabilities.

    Use when: Conducting a security audit on contract source code.
    The auditor has 103 indexed SWC vulnerabilities and historical DeFi exploit patterns.
    
    Returns: List of matching vulnerability patterns with severity, CWE references, and descriptions.
    """

    contract_code: str = Field(
        description="The smart contract source code to search against.",
    )
    top_k: int = Field(
        default=5,
        description="Number of similar vulnerabilities to retrieve (5-10 recommended).",
    )


class GetTransactionHistory(BaseModel):
    """Fetch recent transaction history for a contract address from Etherscan.

    Use when: User wants to see recent activity, interaction patterns, or token flows.
    High interaction volume with diverse addresses suggests active usage.
    
    Returns: List of recent transactions with hash, from/to addresses, value, and timestamp.
    """

    contract_address: str = Field(
        description="Contract address to fetch transactions for.",
    )
    chain: Literal["ethereum", "arbitrum", "optimism", "polygon", "base"] = Field(
        default="ethereum",
    )
    limit: int = Field(
        default=20,
        description="Number of recent transactions to retrieve (max 100).",
    )


class GetHoldersData(BaseModel):
    """Fetch token holder distribution data from Etherscan.

    Use when: User asks about token concentration risk or whale positions.
    High holder concentration is a red flag — a few wallets holding >50% is risky.
    
    Returns: List of top holders with address, balance, and percentage of total supply.
    """

    contract_address: str = Field(
        description="Token contract address (not the pool/protocol address).",
    )
    chain: Literal["ethereum", "arbitrum", "optimism", "polygon", "base"] = Field(
        default="ethereum",
    )


class GetExploitHistory(BaseModel):
    """Search historical DeFi exploits and hack databases (DeFiHackLabs).

    Use when: User asks if a protocol has been exploited, hacked, or had audits failures.
    This is your primary security signal for known risks.
    
    Returns: List of known exploits affecting this protocol with date, amount lost, and root cause.
    """

    protocol_name: str = Field(
        description="Protocol name (e.g. 'Compound', 'Cream Finance', 'Poly Network'). "
                    "Be flexible with naming — search variations.",
    )


class SearchDeFiLlama(BaseModel):
    """Search DeFiLlama for protocols matching a query.

    Use when: User mentions a protocol by name but you don't know the slug.
    Also useful when exploring a sector (lending, DEXs, perpetuals).
    
    Returns: List of matching protocols with slugs, categories, and TVL.
    """

    query: str = Field(
        description="Search term — can be protocol name, category, or chain.",
    )


# ── Tool registry ─────────────────────────────────────────────────────────────
# All tools must be listed here for the LLM to see the full palette.
# Adding a tool = add it to this list + implement it in tools/*.py

TOOLS = [
    FetchContractCode,
    GetProtocolTVL,
    GetYieldData,
    GetAuditData,
    GetTransactionHistory,
    GetHoldersData,
    GetExploitHistory,
    SearchDeFiLlama,
]

TOOL_MAP = {tool.__name__: tool for tool in TOOLS}
