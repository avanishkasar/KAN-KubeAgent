| Panel | KAN epoch grid (CR) | KAN epoch grid (PS) | KAN expanded grid (CR) | KAN expanded grid (PS) | 7-feature KAN (CR) | 7-feature KAN (PS) | Patience + KAN veto (CR) | Patience + KAN veto (PS) | Holm expanded | Holm 7-feature |
|---|---|---|---|---|---|---|---|---|---|---|
| lowo/own_v2 | -1.5 | +7.4 | -1.5 | +7.4 | -4.6 | -3.7 | -0.2 | -0.0 | 0 / 3 | 0 / 3 |
| lowo/lcbench | -11.1* | -16.6* | -11.1* | -18.0* | -4.7* | -8.2* | +0.2 | +0.0 | 0 / 22 | 0 / 16 |
| lowo/pd1 | +2.0 | +2.1 | -16.2* | -15.3* | -3.6 | -4.6 | +0.4 | +0.1 | 0 / 13 | 0 / 4 |
| lobo/own_v2 | -0.6 | +7.7* | -7.6* | -8.0* | -5.0* | -7.4* | -0.3 | -2.3* | 1 / 18 | 1 / 13 |
| lobo/lcbench | +24.5* | +13.1* | -17.8* | -19.3* | -9.8* | -6.9* | +2.2* | +4.4* | 4 / 15 | 6 / 13 |
| lobo/pd1 | +9.0 | +9.8* | -18.0* | -16.8* | -2.3 | -2.6 | +0.3 | +0.3 | 0 / 12 | 0 / 4 |
| lobo/nb201 | +0.0 | +0.0 | -1.4 | +0.0 | +0.3 | +0.7 | -0.1 | +0.0 | 0 / 0 | 1 / 0 |
| pooled | +11.5 | +14.9* | -11.4* | -12.2* | -7.5 | -12.1* | -0.3 | +0.3 | 0 / 14 | 0 / 7 |

CR is capped validation regret and PS is premature-stop rate. Each entry is the full-policy frontier-area difference against patience in the same input run. The epoch and expanded grids use 4-feature hindsight KAN. The 7-feature results also use hindsight KAN, and the veto uses 4 features. * marks Holm-adjusted p < 0.05 across all four risks. Holm columns count significant policy-risk comparisons as policy better / patience better for the expanded-grid and 7-feature runs.
