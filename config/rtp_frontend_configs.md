# Formal RTP front-end configuration

`rtp_frontend_configs.json` defines the canonical RTP settings for the sensor
experiments. It specifies a 1 s simulation with 0.1 ms integration steps. The
downstream readout window is 500–1000 ms. RTP-small and RTP-large use the same
dataset-specific neuron parameters and differ in their pair-delay grids.

`formal_poisson_seed_library.json` defines the five formal repetition seeds
and deterministic Poisson input streams. Notebook 01 and the terminal RTP
runner read both files directly. Run folders record their configuration and
input fingerprints so matching chunks can be resumed safely.
