# Receiver-Side Commitment Control under Validity Drift in LLM-Agent Services

**Accepted at IEEE INFOCOM 2027**<br>
Yuyang Cai, Chen Xu, Lidong Ma, Ziwen Ling, and Sichen Liu<br>
School of Artificial Intelligence, Beijing University of Posts and Telecommunications

[Method](#method) · [Code and data](#code-and-data) · [Reproduction](#reproduction) · [Citation](#citation)

## System overview

An LLM agent starts planning a capacity reservation at an edge server. During
inference, demand shifts to another server. The recommendation arrives on
time, but acting on it would tie up capacity and could require a rollback.
We call this loss of support between generation and action **latency-induced
validity drift**.

The receiver decides which requests to act on, which to verify, and which to
leave pending. Each authorized action creates a **commitment**: the receiver
tracks the request until it learns the outcome and can release resources or
schedule repairs.

![A demand update becomes stale during inference. The receiver fixes the authorized set, uses remaining capacity for verification, and records outcomes in the commitment ledger.](docs/receiver-commitment.png)

*Figure 1. The receiver checks how much service the pending requests can
cover. CSDC selects the action set, then uses spare capacity for verification.
Available capacity and observed outcomes inform the next decision.*

## Method

**Why select requests jointly?** Suppose two independent requests each have
a 70% chance of safe completion. Neither alone meets a 90% confidence
threshold for one safe completion. Together they do: the probability of at
least one safe completion is `1 - 0.3 × 0.3 = 0.91`. The credit a request
adds therefore depends on which other requests are still open.

1. **Track service.** Commitment-service deficit control (CSDC) counts confirmed
   safe completions and their value. A lower-tail certificate estimates how
   much of the remaining shortfall the unresolved commitments can cover.
2. **Authorize a set.** When a shortfall remains, certificate-aware deficit
   branch-and-bound (CDBB) selects the best feasible subset of the candidates
   retained after screening. With no shortfall, a mixed-integer linear program maximizes
   risk-adjusted utility under the same constraints.
3. **Verify with residual capacity.** Once the action set is fixed, the
   receiver can spend spare capacity checking other requests. Delayed
   outcomes update the matching ledger entries.

In the [solver audit](data/controller/solver_exactness.json), CDBB matched
exhaustive search on all 373 calls, both in the selected set and in the
objective value.

## Code and data

| Component | Entry points |
| --- | --- |
| Receiver state and service | [Request model](src/controller/r7b_model.py), [ledger](src/controller/r7b_ledger.py), [slot execution](src/controller/r7b_runtime.py#L805) |
| CSDC | [Candidate construction](src/controller/r7b_controller.py#L274), [portfolio certificate](src/controller/r7b_baselines.py#L1375), [controller configuration](src/controller/r7b_baselines.py#L8691) |
| Optimization | [Candidate screening](src/controller/r7b_baselines.py#L2112), [CDBB search](src/controller/r7b_baselines.py#L2152), [mixed-integer solver](src/controller/r7b_milp_audit.py) |
| Network | [Fixed-schedule packet replay for ns-3.46.1](src/network/receiver_service_replay.cc) |
| Evaluation | [Data guide](data/README.md), [numerical checks](analysis/), [plotting scripts](plots/) |

## Reproduction

The evaluation incorporates inference-time measurements from 240 Qwen3-4B
and Qwen3-8B receiver episodes. The released analysis and visualization
scripts operate on archived measurements and simulation records, allowing
reproduction of the reported comparisons on a CPU.

Run the commands below from the repository root with Python 3.10 or later.
They do not require model weights or an ns-3 installation.

### Replay the recorded decisions

```bash
python -m pip install -r requirements.txt
python analysis/replay.py
```

Expected output:

```text
60 episode digests, 378 original decisions, 1512 prefix checks passed
```

The replay checks the recorded choices and candidate limits of 4, 8, 12,
and 32. The separate [paired comparison data](data/paired/paired_episodes.csv)
contain 900 episodes from the 6,400-episode study: CSDC, cumulative service-escrow
control (CSEC), and Progress on 100 shared seeds in each of three primary regimes.

### Plot Figures 2–6

```bash
python plots/plot_latency.py --source data/latency/dose_response.csv --output-dir figures
python plots/plot_results.py --source-root data --output-dir figures
```

The scripts write PDF, SVG, and PNG files to `figures/`. To inspect the
numbers behind Figures 3–5, open `figures/figure_inputs.json`. The paired
reductions and confidence intervals for Figure 6 are in
`figures/fig6_network_displacement.csv`. To draw only Figure 6, use
`python plots/plot_network.py --source-dir data/network --output-dir figures`.

| Figure | Data behind the plot |
| --- | --- |
| 2. Inference delay and validity loss | [Matched hazard and no-hazard curves](data/latency/dose_response.csv) |
| 3. Progress and safety at the service threshold | [16 controllers across three regimes](data/controller/operating_region.csv) |
| 4. When joint selection changes the authorized set | [378 trajectory comparisons](data/portfolio/natural_comparison.jsonl) and [360 stress states](data/portfolio/raw_records.jsonl) |
| 5. Solver time and exactness | [Episode runtimes](data/controller/runtime_rows.csv) and [exhaustive comparisons](data/controller/solver_exactness.json) |
| 6. Packet traffic and queue occupancy | [360 fixed-schedule ns-3 replays](data/network/per_run_metrics.csv) |

The paper figures use DejaVu Serif. The reference rendering environment
uses Python 3.10, NumPy 1.26.4, Matplotlib 3.10.8, and SciPy 1.15.3.

### Check the numerical results

| Question | Run from the repository root | Archived result |
| --- | --- | --- |
| How often do CSDC and CSEC pass the service threshold? How does shared failure affect certificate coverage? | `python analysis/compare.py` | [Paired intervals, calibration, and joint coverage](data/diagnostics/summary.json) |
| What is lost by screening before optimization? | `python analysis/check_screen.py` | [Full-set and screened scores for 24 constructed slots](data/diagnostics/screen_order.json) |
| Does numerical precision change the selected set? | `python analysis/check_precision.py` | [Three precision settings on the 378 recorded decisions](data/diagnostics/numerics.json) |

These three commands print JSON. Append `--output result.json` to save a
result. To verify file integrity on Linux, run `sha256sum -c CHECKSUMS.txt`.

## Citation

```bibtex
@inproceedings{cai2027receiver,
  author    = {Cai, Yuyang and Xu, Chen and Ma, Lidong and Ling, Ziwen and Liu, Sichen},
  title     = {Receiver-Side Commitment Control under Validity Drift in {LLM-Agent} Services},
  booktitle = {IEEE INFOCOM 2027 - IEEE Conference on Computer Communications},
  year      = {2027},
  note      = {Accepted for publication}
}
```
