# GateGolf — Bittensor Subnet for Verifiable Boolean & GF(2)/ZK Circuit Minimization

> **2026 Bittensor Global Hackathon (Track: Build a Subnet)**  
> **Core Principle:** *Hard to optimize, milliseconds to verify.*

GateGolf is a Bittensor subnet where miners compete to produce the **cheapest functionally exact** implementation of:
1. **Two-level XOR-aware Boolean covers (`cover`)** — compressing firewall/WAF rule matrices (up to 128 variables, `explicit_off`) and XOR-rich truth tables (`explicit_dc`).
2. **Multi-output GF(2) circuits (`circuit`)** — minimizing **multiplicative complexity (MC)** (AND-like gates, where XOR/NOT are free) and total gate count on `exactor-netlist-v1` DAGs for **ZK proofs, FHE, MPC, and hardware synthesis**.

---

## Why This Fits Bittensor

| Property | GateGolf Design |
|---|---|
| **Asymmetric Verification** | Finding an MC-optimal circuit or minimal ESOP cover is NP-hard; checking equivalence on the validator takes milliseconds on CPU via bit-parallel simulation (`2^k`-bit truth-table chunks) or GF(2) Gaussian elimination. |
| **Zero Subjectivity** | No LLM judges. Every solution is either **100% functionally exact** or rejected with a concrete counterexample. |
| **Anti-Lookup / Anti-Gaming** | Tasks are generated deterministically from per-round seeds with shuffled input names, random NPN transforms, and equivalence-preserving circuit bloat. |
| **Real-World Utility** | Directly reduces proving time/constraints in GF(2) ZK circuits (e.g. SHA-256 / S-boxes), FHE bootstrapping depth, and WAF/Edge rule memory footprints. |

---

## Architecture

```
+-----------------------+         HTTP POST /solve          +------------------------------+
|  GateGolf Validator   |  ------------------------------>  |  GateGolf Miner              |
|  (neurons/validator)  |     (X-GG-Hotkey signed JSON)     |  (neurons/miner)             |
|                       |  <------------------------------  |                              |
| 1. Seeded Task Gen    |      minimized cover / XAG        | Backends:                    |
| 2. Exact Verifier     |                                   | - External solver (optional) |
| 3. Cost & EMA Scoring |                                   | - XAG + MC3 cut rewriting    |
| 4. bt.set_weights()   |                                   | - Espresso/AQ cover fallback |
+-----------------------+                                   +------------------------------+
```

### Task Families (`gategolf/generators.py`)
- `waf_rules` (`explicit_off`, 24–128 vars): Labelled malicious vs near-miss benign traffic rule compression.
- `planted_xsop` (`explicit_dc`, 10–18 vars): XOR-structured functions where SOP blows up exponentially (`2^(k-1)`), while XOR-native covers stay tiny.
- `structured_sop` / `random_sparse` (`explicit_dc`): Classical two-level minimization with don't-cares.
- `arith` (`circuit`, `mc`): Bloated adders, multipliers, comparators, popcounts (dominant gadgets in ZK proofs).
- `sbox` (`circuit`, `mc`): NPN-transformed AES, PRESENT, Keccak-χ, and random 4–6 bit S-boxes.
- `obfuscated` (`circuit`, `mc`/`gates`): Compact XAGs obscured with equivalence-preserving bloat.

### Incentive Mechanism (`gategolf/scoring.py`)
- Invalid or non-equivalent answers always receive **`0.0`**.
- Valid miners are scored by **compression relative to the best miner ($c_{\min} / c$)** and **improvement over baseline**, with a small latency tie-breaker ($5\%$).
- Scores are smoothed via EMA ($\beta = 0.25$) and normalized before calling `bt.set_weights(...)`.

---

## Quickstart (Local Simulation — Zero Chain Setup)

### 1. Run tests
```bash
cd gategolf-subnet
python -m pytest -v
```

### 2. Optional: plug in a private/external solver binary
Miners can keep their own proprietary Rust/C++/SAT/EDA engine closed-source and expose it via JSON stdin/stdout using `GATEGOLF_SOLVER_BIN`:
```bash
export GATEGOLF_SOLVER_BIN=/path/to/your-private-solver
```

### 3. Run the 3-miner local simulation (`external` vs `python` vs `trivial`)
```bash
python scripts/simulate_local.py --rounds 7
```

---

## Running on Bittensor Testnet (`btcli` + SDK v10/v11)

1. Install Bittensor SDK:
   ```bash
   pip install "bittensor>=10.0.0"
   ```
2. Create wallets and register a testnet subnet (`NetUID`):
   ```bash
   btcli wallet new_coldkey --wallet.name gg_owner
   btcli wallet new_hotkey  --wallet.name gg_owner --wallet.hotkey default
   btcli subnet create --wallet.name gg_owner --network test
   ```
3. Start a Miner:
   ```bash
   python neurons/miner.py --port 8091 --solver external --require-auth
   ```
4. Start a Validator:
   ```bash
   python neurons/validator.py --netuid <NETUID> --network test --wallet-name gg_owner --wallet-hotkey default
   ```
