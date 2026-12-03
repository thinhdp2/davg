# Graz Grounded VQA dataset audit

Graz Grounded VQA 1.0.0 contains annotation-derived, unreviewed QA generated from GRAZPEDWRI-DX. The D5 construction rules retain the original patient assignments and question templates. L1 asks for a finding in a grid cell. L2 asks for a finding relative to an anchor region.

| Split | QA | L1 | L2 |
| --- | ---: | ---: | ---: |
| Train | 8,842 | 8,429 | 413 |
| Validation | 1,531 | 1,461 | 70 |
| Test | 1,481 | 1,392 | 89 |

The raw generator indexes the 20,327 source CSV rows and original annotations. It checks image membership and finds 13,946 images with qualifying findings. It applies the frozen construction policies and uses the original cohort inputs in `data/v1/`. The ordered files in `data/provenance/` supply historical usage labels and serialization order. Source annotations determine target and anchor geometry. Each rebuilt split must match the SHA-256 in `data/release-lock.json`. The manifest and ZIP retain internal version and source metadata.

The test split includes 1,366 fracture and 115 other QA. The audit identifies 232 test patients with no documented prior use. Historical usage flags describe the available records. Report the historical and additional groups separately and retain the original test distribution. The source audit documents developed and tested cohorts before this release.

See [raw replay results](raw-replay.json) and [source attribution](THIRD_PARTY_NOTICES.md).
