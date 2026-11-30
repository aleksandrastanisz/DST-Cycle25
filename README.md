# DST-Cycle25

[![DOI](https://zenodo.org/badge/1470490178.svg)](https://doi.org/10.5281/zenodo.24511113)

**Dst forecasts and their uncertainty in the intense storms of solar cycle 25: a pre-registered evaluation**

Do machine-learning forecasts of the Dst index add anything beyond persistence during intense storms of solar cycle 25, and do uncertainty-interval methods that aim to maintain coverage during storms keep it on a cycle they have not seen?

Models are trained on 1995–2009 (mainly solar cycle 23), conformal intervals are calibrated on 2010–2019 (cycle 24), and the main evaluation is run once, under a frozen protocol, on cycle 25 (2020–2025).

**Status:** completed. Protocol: [PROTOCOL_en.md](PROTOCOL_en.md) · [PROTOCOL_pl.md](PROTOCOL_pl.md) (Polish), version 1.3 ([10.5281/zenodo.24692215](https://doi.org/10.5281/zenodo.24692215)) with the final results and the deviations found after the test; version 1.2 ([10.5281/zenodo.24602843](https://doi.org/10.5281/zenodo.24602843)) was the last before the test period was opened, and version 1.1 was frozen on 2026-11-24 before any model was trained (all versions: [10.5281/zenodo.24511113](https://doi.org/10.5281/zenodo.24511113)). Every change after freezing is listed in the deviations log (protocol §13). All tables: [results/tables/tables.md](results/tables/tables.md).

## Summary

An XGBoost model (X) and an LSTM (L) were compared with persistence (P) and the empirical O'Brien–McPherron model (E) at horizons of 1 h and 6 h. Storms, not hours, are the unit of analysis.

- **Point forecasts.** In the intense storms of the test period (Dst ≤ −100 nT; 24 windows, 23 analysed) the LSTM kept or increased its advantage over persistence (skill 0.49 at 1 h, 0.34 at 6 h). A loss of skill in storms (H1) was supported only for XGBoost at 1 h, whose storm-time errors are larger (RMSE 11.8 against 8.3 nT for the LSTM). The likely cause is a defect of this XGBoost configuration, found after the test: the saved models never split a Dst lag below −128 nT, so below that level their forecast ignores how deep Dst is (see H1). Against model E, the ML advantage did shrink in storms in three of four cases.
- **Coverage across cycles.** Coverage of Mondrian conformal intervals in intense storms fell from cycle 24 to cycle 25 (H2, supported in three of four cases; e.g. from 0.76 to 0.69 for XGBoost at 6 h).
- **Adaptive intervals.** Adaptive conformal inference (DtACI) raised that coverage by 8.5–17 percentage points (H3, supported in three of four cases; the fourth missed the 0.85 coverage floor by 0.005).
- **Caveat.** Much of the DtACI gain comes from intervals that become infinite: 16–18% of intense-storm hours at 1 h and 31–33% at 6 h. This is consistent with a calibration set from the weak cycle 24 that contained no errors as large as those of cycle-25 storms; the adaptation settings may contribute as well: the step size clearly matters for single-step C-ACI (sensitivity analysis S1), while the window I was not tested.

![Coverage curves in intense storms](results/figures/fig1_coverage_curves.png)

*Figure 1. Empirical against nominal coverage in intense storms of cycle 25 (metric M13); the dotted line is perfect calibration.*

## Hypotheses

Fixed in advance (protocol §4). Each is tested for X and L at h = 1 h and 6 h, with Holm's correction within each family of four tests and a practical threshold:

- **H1.** The skill of ML over persistence is lower in intense storms than in quiet periods: Δ = M1(quiet) − M1(intense) ≥ 0.05.
- **H2.** Coverage of Mondrian conformal intervals (C-Mond) in intense storms drops from cycle 24 to cycle 25: δ = M9 − M2(test) ≥ 0.05, where M9 is the cross-fitted coverage on cycle 24.
- **H3.** Adaptive conformal inference (C-DtACI) restores coverage: D = M2(C-DtACI) − M2(C-Mond) ≥ 0.03, and the coverage of C-DtACI is at least 0.85.

## Study design

**Data.** Hourly Dst from the World Data Center for Geomagnetism, Kyoto (2015) and bow-shock-shifted solar wind from NASA OMNI2 (King and Papitashvili 2005), downloaded once on 2026-11-24 with SHA-256 checksums (`data/MANIFEST.json`). The data are split into:

| split | years | solar cycle |
|---|---|---|
| train | 1995–2009 | mainly 23 |
| calib | 2010–2019 | 24 |
| test | 2020–2025 | 25 |

Dst for 2021–2025 is provisional.

**Storms.**
- A storm minimum is an hour with Dst ≤ −50 nT that is the lowest value within ±24 h.
- Its window spans 24 h before to 48 h after the minimum; overlapping windows are merged.
- A window is moderate (−100, −50], intense ≤ −100 nT (Gonzalez et al. 1994) or superintense ≤ −250 nT (Echer et al. 2008).
- Hours outside all windows form 27-day quiet blocks.
- The test period contains 82 quiet blocks, 81 moderate and 24 intense windows, two of them superintense.
- A forecast belongs to the unit of its target hour. A unit enters the analysis when at least half of its hours have a forecast from every model.

**Models.**
- **P:** persistence.
- **E:** the O'Brien and McPherron (2000) ring-current model, integrated from the current pressure-corrected Dst under constant driving.
- **X:** XGBoost on 44 features: Dst lags, solar-wind lags, coupling functions (including Newell et al. 2007) and driving history.
- **L:** an LSTM on 24-hour windows of eight channels.

X and L were tuned by blocked cross-validation within train, and each final forecast is the mean of five seeds.

**Intervals.** All intervals have nominal coverage 90% and use calibration residuals from cycle 24.
- **C-split:** one quantile for all hours.
- **C-Mond:** separate quantiles for four classes of the current Dst. No class had fewer than 200 calibration hours, so none were merged, but the class Dst ≤ −100 nT had only 216.
- **C-DtACI:** the deterministic algorithm of Gibbs and Candès (2024) with eight step sizes, updated online from 2010 through 2025 with a feedback delay equal to the horizon. When its level α(t) falls to zero or below (in practice below 1/(n + 1) for n calibration residuals), the interval is infinite and counts as covered, as fixed in the protocol.

**Statistics.** Metrics are means over units:
- **M1:** 1 − mean MSE of the model / mean MSE of persistence, aggregated over units and not as a mean of ratios.
- **M2:** mean fraction of covered hours per unit.

p-values come from a bootstrap over storm windows and quiet blocks (10 000 replicates, seed 2026). H3 is also tested by a sign-flip permutation test. Sensitivity analysis S6 removes one intense storm window at a time and reports any decision that changes.

**Integrity.**
- Protocol version 1.1 was archived on Zenodo before any training.
- Tuning, the correctness checks R0, the final models, the C-Mond class sizes and the power analysis P0 were archived with version 1.2 before the test period was opened.
- Every later decision not fixed by the protocol was written, with its date, into the deviations log (§13), before the corresponding step was run, with two exceptions that the log states: the entry on tuning details was added while tuning of X was running, and the correction of M5 was recorded after the error was found.
- Before the main evaluation, the only use of test data was the Dst column, read to define storm windows and count units, and 8 hourly Dst values and the counts of Dst version codes seen while checking the downloaded files (both disclosed in §13). After it, the test data were read by five scripts, each recorded in `results/test_openings.json`: the main evaluation, secondary metrics, sensitivity analyses, ablations, and a correction of the interval score M5 after an implementation error (§13; no effect on H1–H3).

## Results

### Point forecasts

Skill M1 relative to persistence, test period:

| model | quiet | moderate | intense | superintense |
|---|---|---|---|---|
| E, 1 h | 0.15 | 0.33 | 0.36 | 0.27 |
| X, 1 h | 0.33 | 0.49 | −0.06 | −0.20 |
| L, 1 h | 0.35 | 0.50 | 0.49 | 0.42 |
| E, 6 h | −0.46 | −0.16 | 0.20 | 0.17 |
| X, 6 h | 0.18 | 0.37 | 0.39 | 0.34 |
| L, 6 h | 0.24 | 0.39 | 0.34 | 0.28 |

The LSTM beats persistence in every category at both horizons. XGBoost does so at 6 h but falls below persistence in intense storms at 1 h, where E is also better than it (M6 = −0.65). The R0 checks on all training hours had already shown a similar weakness overall: at 1 h XGBoost was worse than both E and L.

Errors in intense storms were 1.2–1.6 times larger in cycle 25 than in cycle 24 (M12). The ML models underestimated the depth of storm minima by a median of 1.5–2.5 nT at 1 h and 12–16 nT at 6 h, while E overestimated it by 18 nT at 6 h (M8).

### H1: skill in storms

| model | Δ | 95% CI | p (Holm) | decision |
|---|---|---|---|---|
| X, 1 h | 0.387 | [0.064, 0.594] | 0.033 | supported, fragile (6 storms) |
| L, 1 h | −0.141 | [−0.208, −0.085] | 1.000 | not supported |
| X, 6 h | −0.208 | [−0.302, −0.132] | 1.000 | not supported |
| L, 6 h | −0.099 | [−0.202, −0.016] | 1.000 | not supported |

H1 was supported only for XGBoost at 1 h, and removing any one of six storms changes that decision. In the other three cases skill relative to persistence was higher in intense storms than in quiet periods; the power analysis on cycle 24 had already shown the same pattern (P0, protocol §13). Persistence fails most where Dst changes fastest, so a model that tracks the solar-wind driving gains most there.

**Defect of model X (found after the test; protocol §13, 2026-11-30).** X uses `tree_method = hist` with the default number of bins, as registered, and forecasts the level Dst(t + h) rather than its change. Hours with Dst ≤ −100 nT are rare in training, so no split of any saved X model on a Dst lag lies below −128 nT (`scripts/x_split_thresholds.py`, model files only). For a lower Dst(t), X ignores the level of Dst and can follow only its recent 1 h and 3 h changes. This matches the storm phases: at 1 h, skill in the recovery phase of intense storms is −1.21 for X against 0.33 for the LSTM, while in the main phase, where Dst falls fast, X reaches 0.42. The H1 result for X at 1 h therefore describes this configuration, not tree ensembles or machine learning in general. A sign was visible before the test: in R0 at 1 h, X had a higher MSE than E. The decisions were left unchanged, and no corrected X was evaluated.

The answer depends on the reference. Relative to model E (sensitivity analysis S4), the ML advantage shrank in storms for X at 1 h, X at 6 h and L at 6 h: machine learning outperforms E mainly in quiet conditions, while in storms the simple injection–decay model captures much of what the ML models learn. Shorter storm windows (S3) and including every hour that X and P forecast (S5) left H1 unchanged.

### H2: Mondrian coverage from cycle 24 to cycle 25

| model | M9 (cycle 24) | M2 (cycle 25) | δ | 95% CI | p (Holm) | decision |
|---|---|---|---|---|---|---|
| X, 1 h | 0.834 | 0.775 | 0.059 | [0.010, 0.106] | 0.020 | supported, fragile (1 storm) |
| L, 1 h | 0.838 | 0.791 | 0.047 | [0.004, 0.089] | 0.020 | not supported (below 0.05), fragile (6 storms) |
| X, 6 h | 0.764 | 0.685 | 0.079 | [0.028, 0.132] | 0.007 | supported |
| L, 6 h | 0.753 | 0.677 | 0.075 | [0.017, 0.133] | 0.018 | supported |

C-Mond did not reach its nominal 90% even in cycle 24, when cross-fitted on two halves of the calibration period. Each storm window begins 24 h before the minimum, while Dst is still in the quiet class. The class of the current Dst therefore groups the hours of the sudden main-phase drop with the narrow quiet-time quantile, which gives main-phase coverage of 0.64–0.65 at 1 h and 0.46 at 6 h.

Coverage dropped further in cycle 25, by 4.7–7.9 percentage points. The drop persisted with shorter windows (S3: δ = 0.06–0.09, H2 supported in all four cases). It also persisted with quantiles from half of the calibration period only (S7: δ = 0.04–0.09), so it does not come from the difference in calibration sample size between M9 and the test period.

### H3: adaptive intervals

| model | M2 C-Mond | M2 C-DtACI | D | 95% CI | p (Holm) | p (permutation) | decision |
|---|---|---|---|---|---|---|---|
| X, 1 h | 0.775 | 0.872 | 0.097 | [0.054, 0.143] | 0.0004 | < 0.001 | supported |
| L, 1 h | 0.791 | 0.876 | 0.085 | [0.049, 0.123] | 0.0004 | < 0.001 | supported |
| X, 6 h | 0.685 | 0.852 | 0.167 | [0.115, 0.223] | 0.0004 | < 0.001 | supported, fragile (4 storms) |
| L, 6 h | 0.677 | 0.845 | 0.168 | [0.113, 0.226] | 0.0004 | < 0.001 | not supported (coverage < 0.85) |

C-DtACI improved coverage in intense storms by 8.5–16.8 percentage points, a large and significant effect in all four cases, and the permutation test agreed. The coverage curves in Figure 1 show it closest to nominal at every level from 50% to 95%. The median interval width in intense storms grew from 11.7 to 14.2–14.8 nT at 1 h and from 30 to 49–53 nT at 6 h, while widths in quiet periods were almost unchanged.

**Much of the gain comes from infinite intervals:**

| model | intense-storm hours | infinite interval | share | coverage on finite hours |
|---|---|---|---|---|
| X, 1 h | 2168 | 394 | 18.2% | 0.849 |
| L, 1 h | 2168 | 352 | 16.2% | 0.855 |
| X, 6 h | 2168 | 719 | 33.2% | 0.782 |
| L, 6 h | 2168 | 662 | 30.5% | 0.782 |

At 6 h C-DtACI gives no information in about a third of intense-storm hours, and on the remaining hours its coverage (0.78) is closer to C-Mond (0.68–0.69) than to 90%. An interval is infinite by definition when α(t) falls to (essentially) zero or below, which happens after a run of misses. The likely cause of those runs is the same as in H2: the calibration residuals come from a weak cycle whose errors never reached cycle-25 storm magnitudes. The adaptation settings may contribute too: the window I = 72 h and the largest step size γ = 0.128 make α(t) react fast. Among the single-step methods of sensitivity analysis S1, C-ACI with γ = 0.05 gave about eight times as many infinite hours in intense storms as γ = 0.005 at 1 h (671 against 80 for X), so the step size clearly matters; the effect of I was not tested. With infinite intervals scored as infinite, the interval score M5 of every adaptive method is infinite in intense storms (`results/e_main/m5_corrected.json`). We do not compare M5 on finite hours only, because that would drop the hardest storm hours from C-DtACI but not from C-Mond.

![The storm of May 2024](results/figures/fig2_may2024_storm.png)

*Figure 2. The storm of 10–12 May 2024 (minimum −406 nT): observed Dst, LSTM forecasts, the C-Mond band and the C-DtACI bounds; ticks at the bottom mark hours with an infinite C-DtACI interval.*

At 1 h the LSTM follows the timing of the main phase but underestimates the minimum by 39 nT, and C-DtACI is infinite for most of the main phase and much of the recovery. At 6 h the forecast minimum comes five hours after the observed one and reaches only −264 nT against −406 nT observed, and C-DtACI is infinite from the morning of 11 May to the end of the window. In the October 2024 storm (−333 nT) C-DtACI covered 91–93% of hours, and its median width stayed finite at 1 h.

### What drives the forecasts (ablations)

Change in M1 in intense storms relative to the full model, with 95% intervals:

| ablation | 1 h | 6 h |
|---|---|---|
| A1: X without Dst | −2.80 [−4.41, −1.93] | −0.14 [−0.23, −0.10] |
| A1: L without Dst | −2.22 [−3.03, −1.70] | −0.05 [−0.15, 0.00] |
| A2: X without coupling functions | −0.03 [−0.06, 0.00] | −0.01 [−0.02, 0.00] |
| A3: X without driving history | −0.13 [−0.37, 0.13] | 0.01 [−0.00, 0.01] |
| A4: X on Dst only | −1.10 [−2.16, −0.03] | −0.19 [−0.24, −0.14] |

- **Without the current Dst (A1)**, both models were several times worse than persistence at 1 h: the level of the index cannot be reconstructed from the solar wind alone.
- **With Dst alone (A4)**, XGBoost behaved like hidden persistence: its best-correlated lag equalled the horizon in 91% (1 h) and 65% (6 h) of intense storms, against 52% and 0% for the full model (M7). It also lost much of its storm-time skill, so the solar wind carries the information about what is coming.
- **Coupling functions and driving history (A2, A3)** added little beyond the raw solar-wind lags.
- **Repeat training (X4).** Retraining the LSTM with seed 42 gave identical forecasts, so CPU training was reproducible on this machine. A single seed reached a storm-time skill of 0.36 against 0.49 for the five-seed mean, so averaging over seeds mattered.

![Skill and coverage by storm depth](results/figures/fig3_dose_response.png)

*Figure 3. Skill and coverage by the depth of the storm minimum (metric M11); the deepest bins contain one to three storms each.*

## Discussion

**Point forecasts.** The concern that ML forecasts of Dst mostly extend persistence (Laperre et al. 2020) is partly supported: at 1 h about half of the intense storms show the hidden-persistence signature for both ML models. Without the Dst channel the LSTM loses most of its advantage (A1); its dependence on the solar-wind inputs was not tested, because the ablations without them were run only for XGBoost. A loss of skill relative to persistence (H1) was supported only for XGBoost at 1 h, most likely because of the defect described under H1; relative to model E (S4), the ML advantage shrank in storms in three of four cases. Which reference matters depends on the use: persistence is the operational fallback, while E is the cheapest model that already knows about driving.

**Uncertainty.** Both conformal methods that rely on a fixed calibration distribution undercover badly in intense storms. C-split covered 54–65% instead of 90%. C-Mond started from 75–84% already in cycle 24 and lost a further 4.7–7.9 points in cycle 25; its low main-phase coverage is consistent with conditioning on the current Dst failing to anticipate the main phase. Adaptive conformal inference restores nominal-looking coverage, but often only by giving up. This is consistent with a calibration set that holds no residuals as large as the current errors, which leaves an online method reweighting those residuals with no finite answer; the adaptation settings (I and the step sizes) may contribute, and separating the two would need a test with other settings or a calibration period that includes strong storms. The result also carries a practical warning: a coverage near 90% can hide a large share of uninformative intervals, so the share of infinite intervals should always be reported next to coverage.

**Limitations.** The scope of the conclusions is set by protocol §12.
- The test period has only 24 intense and two superintense storms. Several decisions are fragile under S6, and the bootstrap with so few units is slightly liberal (6.75% rejections at a nominal 5% on synthetic data).
- The models were trained on 1995–2009 and never saw cycle 24; an operational model retrained on recent data might behave differently.
- Skill at 1 h is an upper bound, because the Dst input is the final or provisional version rather than the real-time one.
- Dst for 2021–2025 is provisional.
- All results for XGBoost (H1–H3, M6, M7 and the ablations A2–A4) come from models that do not resolve Dst below −128 nT (see H1).
- The deepest bins in Figure 3 contain one to three storms each.
- The results concern these models and interval methods only. Comparisons with published models (e.g. Sandu and Beșliu-Ionescu 2026) would need matched periods, Dst versions and metrics.

## Conclusions

1. An LSTM using Dst and solar wind keeps its skill over persistence in the intense storms of cycle 25. XGBoost at 1 h does not, most likely because its configuration does not resolve Dst below −128 nT. Relative to a physics-based model, the ML advantage shrinks in storms.
2. Conformal intervals calibrated on cycle 24 undercover in cycle-25 storms. Mondrian classes by the current Dst help less than expected and lose 4.7–7.9 points of coverage between cycles.
3. Adaptive conformal inference raises coverage substantially, close to the nominal level at 1 h. At 6 h, however, a third of intense-storm hours get an infinite interval, consistent with cycle-24 residuals being too small, so coverage alone overstates its usefulness.

## Usage

```bash
pip install -r requirements-lock.txt   # exact versions used; requirements.txt gives minimum versions
python -m pytest                       # tests on synthetic data, no network needed
```

The full pipeline, in the order of protocol §15:

| step | script | reads test data |
|---|---|---|
| download data once, write `data/MANIFEST.json` with SHA-256 checksums | `download_data.py` | writes it to `data/sealed/` |
| storm windows and quiet blocks per split | `count_storms.py`, `count_units.py` | Dst only |
| blocked cross-validation tuning, correctness checks R0 | `tune.py`, `r0.py` | no |
| final models (5 seeds), calib forecasts, C-Mond class sizes | `train_final.py`, `forecast_calib.py`, `mondrian_classes.py` | no |
| power analysis P0 | `p0.py` | Dst only |
| main evaluation E-main (H1–H3) | `e_main.py` | yes |
| secondary metrics, sensitivity analyses | `secondary_metrics.py`, `sensitivity.py` | yes |
| ablations and repeat X4, coverage curves M13 | `train_ablations.py`, `ablations_eval.py` | evaluation only |
| correction of the interval score M5 | `m5_correction.py` | yes |
| lowest Dst split thresholds of the X models (defect found after the test) | `x_split_thresholds.py` | no (model files only) |
| tables and figures | `make_tables.py`, `make_figures.py` | no (saved results) |

Every script that reads the test data first checks the data checksums, that the commit descends from the latest protocol tag and that the repository is clean (`dstc25/guard.py`), and then records the opening in `results/test_openings.json`. Trained models are in `models/`. Large intermediate forecasts (`results/forecasts/*.parquet`) are not in the repository; they are recorded by SHA-256 and can be regenerated.

## Data sources

- [NASA OMNI2, hourly data](https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/)
- [Kyoto WDC, Dst index](https://wdc.kugi.kyoto-u.ac.jp/dstdir/): final version up to 2020, provisional from 2021

The data are not part of this repository and remain subject to their providers' terms. The Kyoto Dst index is for non-commercial use and should be cited as [doi:10.17593/14515-74000](https://doi.org/10.17593/14515-74000); OMNI data should be acknowledged as described by [NASA SPDF](https://omniweb.gsfc.nasa.gov/).

## References

- Echer, E., Gonzalez, W. D., Tsurutani, B. T. (2008). Interplanetary conditions leading to superintense geomagnetic storms (Dst ≤ −250 nT) during solar cycle 23. *Geophysical Research Letters*, 35. doi:10.1029/2007GL031755
- Gibbs, I., Candès, E. (2024). Conformal inference for online prediction with arbitrary distribution shifts. *Journal of Machine Learning Research*, 25(162), 1–36.
- Gonzalez, W. D., et al. (1994). What is a geomagnetic storm? *Journal of Geophysical Research*, 99(A4), 5771–5792. doi:10.1029/93JA02867
- King, J. H., Papitashvili, N. E. (2005). Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data. *Journal of Geophysical Research*, 110, A02104. doi:10.1029/2004JA010649
- Laperre, B., Amaya, J., Lapenta, G. (2020). Dynamic time warping as a new evaluation for Dst forecast with machine learning. arXiv:2006.04667
- Newell, P. T., et al. (2007). A nearly universal solar wind–magnetosphere coupling function inferred from 10 magnetospheric state variables. *Journal of Geophysical Research*, 112, A01206. doi:10.1029/2006JA012015
- O'Brien, T. P., McPherron, R. L. (2000). An empirical phase space analysis of ring current dynamics: Solar wind control of injection and decay. *Journal of Geophysical Research*, 105(A4), 7707–7719. doi:10.1029/1998JA000437
- Sandu, I. C., Beșliu-Ionescu, D. (2026). Operational Dst forecasting across solar cycle using physics-motivated gradient boosting. *Frontiers in Astronomy and Space Sciences*. doi:10.3389/fspas.2026.1835176
- World Data Center for Geomagnetism, Kyoto, Nose, M., et al. (2015). Geomagnetic Dst index. doi:10.17593/14515-74000

## License

Code and documentation in this repository: [MIT](LICENSE).
