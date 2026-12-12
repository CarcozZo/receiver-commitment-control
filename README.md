# Receiver-Side Commitment Control under Validity Drift in LLM-Agent Services

The [controller](src/controller/) implements CSDC and its conditional set
solver, CDBB. The [packet replay model](src/network/receiver_service_replay.cc)
is for ns-3.46.1. The figure and analysis commands below use archived
measurements and simulation records; they do not require ns-3 or a GPU.

## Reproduce the figures

Run from the repository root with Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
python plots/plot_latency.py --source data/latency/dose_response.csv --output-dir figures
python plots/plot_results.py --source-root data --output-dir figures
```

The first plot command draws Fig. 2; the second draws Figs. 3-6. Both write
PDF, SVG, and PNG to `figures/`. To draw only Fig. 6, use
`python plots/plot_network.py --source-dir data/network --output-dir figures`.

| Figure | Data behind the plot |
| --- | --- |
| 2. Inference delay and validity loss | [Matched hazard and no-hazard curves](data/latency/dose_response.csv) |
| 3. Progress and safety by regime | [Controller operating points](data/controller/operating_region.csv) |
| 4. When joint selection changes the authorized set | [Portfolio summaries](data/portfolio/summary.json) and [360 stress-state records](data/portfolio/raw_records.jsonl) |
| 5. Solver time and exactness | [Episode runtimes](data/controller/runtime_rows.csv) and [exhaustive comparisons](data/controller/solver_exactness.json) |
| 6. Packet traffic and queue occupancy | [360 fixed-schedule ns-3 replays](data/network/per_run_metrics.csv) |

## Reproduce the numerical comparisons

| Question | Run from the repository root | Archived result |
| --- | --- | --- |
| How often do CSDC and CSEC pass the service threshold? How does shared failure affect certificate coverage? | `python analysis/compare.py` | [Paired intervals, calibration, and joint coverage](data/diagnostics/summary.json) |
| Do recorded decisions and candidate-prefix scores replay? | `python analysis/replay.py` | 60 episode digests, 378 decisions, 1,512 prefix checks |
| What is lost by screening before optimization? | `python analysis/check_screen.py` | [Full-set and screened scores for 24 constructed slots](data/diagnostics/screen_order.json) |
| Does numerical precision change the selected set? | `python analysis/check_precision.py` | [Three precision settings on the 378 recorded decisions](data/diagnostics/numerics.json) |

The three commands with linked results print JSON. Use `--output result.json`
to write a separate copy. See the [data guide](data/README.md) for the
experimental units, field definitions, and sign conventions. To verify file
integrity on Linux, run `sha256sum -c CHECKSUMS.txt`.
