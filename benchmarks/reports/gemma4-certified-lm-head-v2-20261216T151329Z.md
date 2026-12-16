# Gemma 4 certified LM-head v2 ABBA benchmark

| | |
|---|---|
| Date (UTC) | 20261216T151329Z |
| Chip | Apple M5 Ultra |
| GPU cores | 80 |
| RAM (GB) | 256 |
| macOS | macOS 27.2.1 (26B131) |
| Swift | Apple Swift version 6.4 (swiftlang-6.4.0.34.1 clang-2100.3.34.1) |
| Commit | `d769bc998c9cefef17fed34c0f47184aa593bd57` (0 dirty file(s)) |
| Branch | feat/w6n-gemma4-certified-head-v2-20261216 |
| Load |  7:13  up 23 days, 20:37, 2 users, load averages: 2.98 1.66 1.34 |
| Model path | `/Users/darkbloom/.cache/huggingface/hub/models--gemma-4-26b-8bit/snapshots/.revision-34dd3f6eb8bd5153c6d628d94041166b48c4b33f7fca76829155d4287117d23d` |
| Weights manifest SHA-256 | `b73c7855fa5a41e4c6ac056b22480f9e3bad8faba3d4544277da2b2da58f7449` (2 files) |
| Metallib SHA-256 | `49145a2c8e5c0951e13d3bb8cb327f96eddcb707e308f573b35148fd1a9f962a` |
| Pins | 86b7f4b68fa129fedc8d744f83095277b53b91ac8027f14bcc61d618d8a81c95 (/Users/darkbloom/w6-mega/seed/PINS.txt) |
| Decode steps / prompt tokens | 64 / 64 |
| Repeats (mirrored ABBA per config) | 1 |
| Configs | fallback-r1, greedy-r2, temp-r1 |
| Filter | `Gemma4CertifiedHeadRealModelV2Tests/testRealModelABBAReceiptV2` |

> Provider/resident warning: `833 /Library/PrivilegedHelperTools/io.darkbloom.fan-helper
1307 login -pf darkbloom
6525 /Users/darkbloom/Applications/oMLX.app/Contents/MacOS/oMLX
25317 sshd-session: darkbloom [postauth]
25320 sshd-session: darkbloom`. Treat these numbers as contended lab measurements.

## Validity and equality

**PASS** — 12 cells satisfy the v2 receipt contract, cell eligibility expectations and mirrored ABBA order.

**PASS** — greedy and fixed-seed sampled per-row outputs are token-identical to each config's baseline across all 12 cells.

## Results

| config | rep | ord | cell | rows | T-mode | greedy agg TPS | greedy per-row TPS | greedy steps/s | sampled agg TPS | peak GiB | cert steps/rows | offers/cert/fallback | sampled cert | cand rows last/sum |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| fallback-r1 | 1 | 1 | baseline | 1 | greedy | 74.89 | 74.89 | 74.89 | 71.95 | 25.32 | 0/0 | 0/0/0 | 0 | 0/0 |
| fallback-r1 | 1 | 2 | fallback | 1 | greedy | 72.14 | 72.14 | 72.14 | 72.11 | 25.32 | 0/0 | 128/0/128 | 0 | 0/0 |
| fallback-r1 | 1 | 3 | fallback | 1 | greedy | 71.97 | 71.97 | 71.97 | 71.59 | 25.32 | 0/0 | 128/0/128 | 0 | 0/0 |
| fallback-r1 | 1 | 4 | baseline | 1 | greedy | 70.20 | 70.20 | 70.20 | 70.95 | 25.33 | 0/0 | 0/0/0 | 0 | 0/0 |
| greedy-r2 | 1 | 1 | baseline | 2 | greedy | 123.58 | 61.80 | 61.79 | 121.49 | 25.49 | 0/0 | 0/0/0 | 0 | 0/0 |
| greedy-r2 | 1 | 2 | certified | 2 | greedy | 91.21 | 45.61 | 45.60 | 121.76 | 26.20 | 57/114 | 128/57/71 | 0 | 0/50109 |
| greedy-r2 | 1 | 3 | certified | 2 | greedy | 91.81 | 45.91 | 45.90 | 116.96 | 26.20 | 57/114 | 128/57/71 | 0 | 0/50109 |
| greedy-r2 | 1 | 4 | baseline | 2 | greedy | 122.12 | 61.07 | 61.06 | 120.48 | 25.60 | 0/0 | 0/0/0 | 0 | 0/0 |
| temp-r1 | 1 | 1 | baseline | 1 | temp-only | 71.67 | 71.67 | 71.67 | 72.60 | 25.33 | 0/0 | 0/0/0 | 0 | 0/0 |
| temp-r1 | 1 | 2 | certified | 1 | temp-only | 51.14 | 51.14 | 51.14 | 51.80 | 26.09 | 115/115 | 128/115/13 | 57 | 25/77729 |
| temp-r1 | 1 | 3 | certified | 1 | temp-only | 51.24 | 51.24 | 51.24 | 51.45 | 26.09 | 115/115 | 128/115/13 | 57 | 25/77729 |
| temp-r1 | 1 | 4 | baseline | 1 | temp-only | 71.46 | 71.46 | 71.46 | 70.90 | 25.32 | 0/0 | 0/0/0 | 0 | 0/0 |

`greedy agg TPS` counts generated tokens across all rows per second of decode wall span; `greedy per-row TPS` is the median per-row rate; `greedy steps/s` is decode steps per second. `sampled agg TPS` is the fixed-seed T=0.7 sampled run. For rows=1 all three rates coincide.

## Medians by config and cell

| config | rows | T-mode | cell | median greedy agg TPS | median greedy per-row TPS | median sampled agg TPS | median peak GiB | certified steps |
|---|---:|---|---|---:|---:|---:|---:|---:|
| fallback-r1 | 1 | greedy | baseline | 72.55 | 72.55 | 71.45 | 25.33 | 0 |
| fallback-r1 | 1 | greedy | fallback | 72.06 | 72.06 | 71.85 | 25.32 | 0 |
| greedy-r2 | 2 | greedy | baseline | 122.85 | 61.44 | 120.99 | 25.55 | 0 |
| greedy-r2 | 2 | greedy | certified | 91.51 | 45.76 | 119.36 | 26.20 | 57 |
| temp-r1 | 1 | temp-only | baseline | 71.56 | 71.56 | 71.75 | 25.33 | 0 |
| temp-r1 | 1 | temp-only | certified | 51.19 | 51.19 | 51.62 | 26.09 | 115 |

## Paired delta vs baseline (median of ratios over cells)

| config | treatment | greedy agg TPS ratio | greedy per-row TPS ratio | sampled agg TPS ratio | mean peak delta GiB |
|---|---|---:|---:|---:|---:|
| fallback-r1 | fallback | 0.994 | 0.994 | 1.006 | -0.00 |
| greedy-r2 | certified | 0.745 | 0.745 | 0.986 | +0.65 |
| temp-r1 | certified | 0.715 | 0.715 | 0.720 | +0.76 |

A ratio > 1 means the treatment was faster than the baseline for the same host/build/weights/prompt geometry. Ratios are paired within repetition; treat single-repetition numbers as provisional.

