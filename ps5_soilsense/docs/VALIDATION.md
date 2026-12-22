# How we tested it

Numbers are not written here. They live in the files below, so they cannot go out of date.

| Question | Test | Where the answer is |
|---|---|---|
| Are the formulas right? | L0, L1: each equation against a hand calculation | `reports/physics_checks.json` |
| Is the physics right? | L2: same sunlight through PVGIS, within ±5% | same file |
| Does one modelling choice drive it? | Yearly output with other sky, heat and tilt choices | same file, `sensitivity` |
| Does it work on a new home? | 165 sealed homes | `reports/<mode>/metrics.json`, `validation` |
| In a new division? | Leave one division out | `reports/<mode>/deep_checks.json`, `new_division` |
| Ahead in time? | Fit on earlier bills, score the last three months | same file, `ahead_in_time` |
| Does dust modelling help? | Same model with the dust layer off | same file, `dust` |
| What is the error in rupees? | Monthly saving, estimated against metered | same file, `rupees` |
| Is a bigger model better? | Nested comparison on training homes | `reports/<mode>/challenge.json` |
| Do alerts find faults? | Planted faults in simulated homes | `metrics.json`, and `facts.twin_alerts` |

## The sealed homes

`VAL_OPENED.json` records each time they are scored, and why. Scoring them again without `--force-val` stops the run.

## The second model's rule

Fixed in `config/soilsense.yaml` before the run on the challenge data. On training homes, with everything refitted inside each fold, the second model must

1. have lower error in at least 95% of resamples of whole homes,
2. keep 75–85% of bills inside its P10–P90 range,
3. stay within ±3% bias in total.

If one fails, the first model stays. We made two attempts. The first did not meet the rule; the second changed the model, not the rule, and both results are kept (`challenge_attempt1.json`, `challenge.json`). The first model keeps settings that were tuned on all training homes, which can only help it in this comparison.

## What we could not test

- Real bill amounts. The released data has none, so the slab arithmetic is tested by hand, and 20 sample bills are checked against a second method.
- Real faults. The data does not say which systems failed.
- The width of our ranges against ranges from weather history alone. The width is recorded (`intervals_M4`), the comparison is not made.
- People using the calculator. No usability test has been run yet.
- Homes without solar. None were released, so campaign targeting ranks levels of use.
