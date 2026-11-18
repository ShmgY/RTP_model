# RTP 1 s / tail-500 ms default configuration

`rtp_frontend_configs.json` is now the default configuration for the 1 s RTP
simulation. Downstream RTP count readouts use CD events from 500–1000 ms;
associative readout uses the corresponding raw raster tail. The former 1.8 s
configuration is retained at `rtp_frontend_configs_1p8s_legacy.json`.

| Dataset | Shared reset bias | Readout validation accuracy (repeat 01) | Median reset cycles in 500–1000 ms |
|---|---:|---:|---:|
| HC | 0.65 pA | 84.7% | 4 |
| Gas Drift | 0.34 pA | 72.0% | 4 |
| Concentration | 0.34 pA | 69.0% | 3 |

Associative settings used for this candidate comparison are fixed at learning rate `0.03` and weight decay `0.01`. The RTP duration is 1000 ms; associative input is the raw CD raster from 500–1000 ms. Small and large retain their canonical delay grids unchanged; both variants use the dataset's selected reset bias.

The selected reset biases are HC `0.65 pA`, Gas Drift `0.34 pA`, and
Concentration `0.34 pA`. Small and large retain their existing delay grids;
the large variant keeps its denser grid. Associative settings used for this
comparison are fixed at learning rate `0.03` and weight decay `0.01`.

The scores above are validation-only results from one repetition and must not
be reported as final five-repetition test results. Tuning logs and candidate
history are archived outside this release repository under
`../model_release_history/`.
