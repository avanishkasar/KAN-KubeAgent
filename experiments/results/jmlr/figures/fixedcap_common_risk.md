# Descriptive LOBO LCBench comparison at common realized risks

Compare the full source-cap sweeps in `phase2c_paired_union.json` and `phase2c_paired_both.json`. Each cell takes the highest savings among policies calibrated for capped regret whose realized target risk meets the ceiling, with zero savings if none qualifies. The selection among archived policies uses observed LCBench outcomes and is retrospective.

| Realized capped-regret ceiling (%) | Matched-count saved (%) | Expanded-grid saved (%) |
|---:|---:|---:|
| 0.005 | 9.99 | 0.00 |
| 0.010 | 12.10 | 12.10 |
| 0.100 | 12.10 | 30.66 |
