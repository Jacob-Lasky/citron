# Pinned Citri pair for Tower

Build both forks at the tag `pinned-2026-12-23`.

| Repository | Release | Release commit | Tested cap commit |
|---|---|---|---|
| Jacob-Lasky/citri | 0.1.4 | `30c9da6220b851860c6f5ec7b3db3528c4962c25` | `f1c0e58742b292672f393f637a93d2bc94c30501` |
| Jacob-Lasky/citron | 0.1.3 | `c0b2cf28210c76cc6e01b47157295348b6f2400f` | `6a74711d42df4db1843846dc5eddc916870a24ae` |

Engine commit `3e8e3072f72d5089d573a2e2c400a5700dc46b78` updates the alias test to match core's single-model request handling. Across both suites, 77 tests passed, three hardware tests skipped, and zero failed (10,635 assertions).

On Tower's RX 7900 XTX, 54 calibration requests exercised three prompts at temperature zero with drafting on and off. All 27 paired outputs matched after excluding tool-call IDs. The CSV prompt reached both caps exactly (1,024 and 8,192 tokens). The easy prompt closed at 32. All six SQL requests at the forced 1,024-token close returned a valid edit call.
