# Data guide

## Paired episodes (RQ2)

[paired_episodes.csv](paired/paired_episodes.csv) contains 900 rows from the
6,400-episode controller study: CSDC, CSEC, and Progress on 100 shared seeds
in each of three primary regimes. Pair on `(regime, seed)`; `input_digest`
identifies the common generated episode. `scr` is the fraction of requests
that close safely; `wscr` weights them by service value. `unsafe` and `task`
are episode totals. For each measure the paired difference is the CSDC total
minus the CSEC total, divided by `requests`. A controller passes a seed when
both completion rates reach 80% of the paired Progress rates. The 95%
interval resamples paired seeds 20,000 times within each regime.

Figure 3 uses [operating points](controller/operating_region.csv) for all
16 controllers. A controller qualifies when its lowest pass rate across the
three primary regimes is at least 80%. Among qualifying controllers, compare
task outcome and unsafe closures **in each regime** before averaging. The
margins are 2% of mean request value and 0.02 unsafe closures per request.
The plot reports the mean task gain per source and unsafe closures avoided
per 1,000 requests relative to Progress, weighting each regime equally.

## Recorded decisions and controlled states (RQ3-RQ4)

[authorization_states.jsonl](paired/authorization_states.jsonl) contains 378
decisions from 60 simulated episodes. The `acts` and `pending` entries give
the request ID, predicted validity, service value, and simulated action-time
outcome. A request may recur in successive slots; calibration counts it
once per episode. Each `certificate` gives the count and value floors.
The joint-coverage sensitivity calculation fixes these floors and varies
the marginal probabilities and the fraction of shared draws in the outcome
model. Its denominator is the 144 states with positive pending credit.

[selector_states.jsonl.gz](paired/selector_states.jsonl.gz) contains the
serialized solver inputs and recorded choices for the same decisions.
Replay verifies each episode digest against the [input provenance](paired/provenance.json)
and checks candidate limits of 4, 8, 12, and 32 with the original service
floors and scenario draws. A null `cap_gap` means no subset of that prefix
meets the original constraints.

For the natural-trajectory row of Figure 4, join
[natural_comparison.jsonl](portfolio/natural_comparison.jsonl) to
[authorization_states.jsonl](paired/authorization_states.jsonl) by `sid`.
Compare `additive_acts` with the IDs in `acts`. Regret is `joint_score`
minus `additive_rescored`: both selections are scored under the joint
objective. The count and value residuals are the maximum absolute
complementarity residuals in that state. A residual above 1e-9 indicates
nonadditivity, which need not change the selected set.

Two separate constructed samples answer different questions:

| Sample | Comparison |
| --- | --- |
| [360 portfolio states](portfolio/raw_records.jsonl) | Joint and additive authorization on the certificate and service-obligation grid (Fig. 4). |
| [24 screening instances](diagnostics/screen_order.json) | 36 visible candidates, two action units. Four caps and three orderings are compared with exhaustive feasible subsets. Gaps are full-set objective minus screened objective. |

Figure 4 pools 20 states at each candidate count (3, 8, 12) for each
headroom and obligation pair. Mean regret includes unchanged decisions.
Figure 5 plots [episode maxima](controller/runtime_rows.csv) for 300 episodes
per controller. The three CSDC markers use the 95th smallest of 100 episode
maxima in each regime, without interpolation.

## Delay and packet measurements (RQ1, RQ5)

[dose_response.csv](latency/dose_response.csv) stores weighted completion
rates for the matched hazard and no-hazard conditions at each receiver
delay. It contains the plotted summaries, not individual model-inference
requests. [per_run_metrics.csv](network/per_run_metrics.csv) has one row per
schedule, network regime, and seed (4 x 3 x 30). Each row comes from a fixed
admission schedule replayed in ns-3. Packet timeliness uses admitted packets
as its denominator; the controller completion rates use incoming requests.
