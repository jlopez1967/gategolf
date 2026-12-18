# HackQuest Submission Kit — GateGolf (2026 Bittensor Global Hackathon)

> **Track:** Build a Subnet (\$11,000 pool)  
> **Event:** [2026 Bittensor Global Hackathon](https://www.hackquest.io/hackathons/2026-Bittensor-Global-Hackathon)  
> **Deadline:** January 12, 2027

---

## 1. Copy-Paste Fields for HackQuest

- **Project Name:** `GateGolf`
- **Tagline:** `Verifiable Boolean & GF(2)/ZK Circuit Minimization Subnet on Bittensor`
- **Track:** `Build a Subnet`
- **Testnet NetUID:** `738` (registered at block `8687177`, tx `8687177-0006`, owner `5FjoqpGFvs9zbtgDvRiLb3dAESQiyVZ6kRjB7BXGaHgVovch`)

### Project Overview
**GateGolf** is a Bittensor subnet where miners compete to produce the **cheapest functionally exact** implementation of two-level XOR-aware Boolean covers (up to 128 variables) and multi-output GF(2) circuits (`exactor-netlist-v1`) under **multiplicative complexity (MC)** and **gate-count** cost models.

Unlike subjective AI tasks, GateGolf features **true asymmetric verification**: finding an MC-optimal circuit or minimal ESOP cover is NP-hard, while validators verify every submission **exhaustively and deterministically on CPU** in milliseconds (via bit-parallel truth-table simulation and GF(2) Gaussian elimination) and reject invalid answers with concrete counterexamples.

### Measured Benchmark Results (from `RESULTS.txt`)
Running `pytest` (`7 passed`) and `python scripts/simulate_local.py --rounds 7` (open-source Python + pluggable external solver vs. unoptimized `trivial` baseline):

| Task Family | Baseline Cost | Optimized Cost | Compression | Final Bittensor Weights |
|---|---|---|---|---|
| `waf_rules` (24 vars, `explicit_off`) | 32,975 | **2,348** | **14.0×** | `python`: 0.5086 |
| `planted_xsop` (11 vars, `explicit_dc`) | 21,312 | **36** | **592.0×** | `external`: 0.4913 |
| `structured_sop` (16 vars, `explicit_dc`) | 32,844 | **86** | **381.9×** | `trivial`: 0.0001 |
| `random_sparse` (12 vars, `explicit_dc`) | 8,515 | **3,357** | **2.5×** | |
| `arith_adder` (18 in / 10 out, `mc`) | 43.018 | **9.033** | **4.8× fewer ANDs** | |
| `sbox_random6` (6 in / 6 out, `mc`) | 553.159 | **56.177** | **9.8× fewer ANDs** | |
| `obfuscated` (11 in / 1 out, `mc`) | 39.003 | **13.007** | **3.0× fewer ANDs** | |

### Go-To-Market (GTM) Pitch
1. **Supply side (Miners):** EDA researchers, SAT/SMT/CP solver engineers, and ZK circuit-golfers already optimize circuits offline; GateGolf turns their heuristics into continuous, permissionless yield on Bittensor.
2. **Demand side (Customers):** ZK rollup teams (R1CS/PlonK over GF(2)), FHE compilers (bootstrapping-depth reduction), and Edge WAF / firewall operators (rule-matrix compression) submit bloated netlists or rule sets via a validator gateway and receive **provably equivalent, compressed circuits** without trusting the miner—because equivalence is verified on-the-spot.

---

## 2. 2-Minute Demo Video Script
1. **0:00–0:25 — Problem:** Show how AND gates dominate ZK/FHE cost while XORs are free, and why Bittensor needs deterministic, non-LLM-judged subnets.
2. **0:25–0:55 — Architecture:** Walk through `gategolf/tasks.py`, `gategolf/netlist.py`, and `gategolf/cover.py` (exact verification).
3. **0:55–1:35 — Live Demo:** Run `python scripts/simulate_local.py --rounds 7` showing 3 miners (`external`, `python`, `trivial`) competing across all 7 families, achieving up to 592× compression and assigning ~99.99% weight to optimizing miners.
4. **1:35–2:00 — Testnet & GTM:** Show `neurons/miner.py` and `neurons/validator.py` CLI flags for Bittensor testnet `NetUID` and `bt.set_weights()`.

---

## 3. Pre-Submission Checklist (User Actions)
- [x] Core verifier, 7 task families, scoring, HTTP miner/validator, and pluggable external solver hook (`GATEGOLF_SOLVER_BIN`)
- [x] `pytest` suite passing (`7 passed`) and 7-round local simulation saved in `RESULTS.txt`
- [x] `.gitignore` configured to exclude `.venv/`, `rust/`, `target/`, `__pycache__/` (keeping proprietary solver code private)
- [x] Register a testnet `NetUID` (`738`, block `8687177`, tx `8687177-0006`)
- [ ] Push any final doc updates (`SUBMISSION.md`) to `https://github.com/jlopez1967/gategolf`
- [ ] Record & upload the 2-minute demo walkthrough video
- [ ] Submit on HackQuest before **January 12, 2027**
