# Formal RTP front-end configuration

`rtp_frontend_configs.json` is the canonical configuration for the formal RTP
experiments. It specifies a 1 s simulation; downstream RTP readouts use the
500–1000 ms interval. RTP-small and RTP-large share the dataset-specific neuron
parameters and differ in their pair-delay grids.

The formal Poisson repetition seeds are recorded in
`formal_poisson_seed_library.json`. Tuning configurations and historical
simulation settings are not part of the release configuration.
