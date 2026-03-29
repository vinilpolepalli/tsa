# TSA Notebook — Round 2 Fixes & Improvements

## Context

Jupyter notebook `tsa_notebook.ipynb` with dataset `Main_Data.csv` (2,833,440 rows, 5 columns: UnitCode, Year, Month, Statistic, Value). Three parks: YELL, ZION, GLAC. After all changes, run the notebook top-to-bottom to verify no errors, then re-export all SVGs and the Folium map HTML.

---

## FIX 1 — SARIMAX Underperformance (CRITICAL)

### Problem

Current SARIMAX(1,1,1)x(0,1,0)12 with Fourier exogenous terms loses to a naive seasonal baseline by 35% MAE. All four Fourier coefficient p-values are 1.000 — they contribute nothing because the seasonal differencing (D=1) already handles seasonality.

### Solution

1. Remove the Fourier exogenous terms (sin_month, cos_month, sin_2month, cos_2month) from the SARIMAX model entirely. They are redundant with seasonal differencing.
2. Use `pmdarima.auto_arima` to find the optimal (p,d,q)x(P,D,Q,12) specification. Install pmdarima if needed (`pip install pmdarima`). Set `seasonal=True, m=12, stepwise=True, suppress_warnings=True, d=1, D=1, max_p=3, max_q=3, max_P=2, max_Q=2`.
3. Print the best order and seasonal_order found by auto_arima.
4. Refit using the best specification WITHOUT exogenous regressors.
5. Regenerate the forecast, confidence intervals, and all downstream plots.
6. Recompute the naive baseline comparison. The goal is for SARIMAX to beat or match the naive baseline. If it still doesn't beat naive after auto_arima, that's okay — frame the comparison honestly.
7. Update the SARIMAX markdown cell (the one starting with "2.1 SARIMAX with Fourier Exogenous Terms") to remove the Fourier justification paragraphs. Replace with an explanation of using auto_arima for automated model selection, and explain that seasonal differencing natively captures the 12-month cycle without requiring exogenous Fourier terms. Keep the general SARIMAX equation and the explanation of why SARIMAX outperforms OLS (autocorrelation, seasonality, non-stationarity).
8. Update the SARIMAX equation display to reflect the actual fitted order rather than hardcoding (1,1,1)x(0,1,0)12.
9. Store the `mae_naive`, `mae_sarimax`, `rmse_naive`, `rmse_sarimax` variables so they're available to the executive summary cell at the end.
10. Remove `exog_train`, `exog_test`, `exog_future` from the SARIMAX cells since exogenous regressors are no longer used. The forecast should use `results.get_forecast(steps=n_forecast)` without exog.

---

## FIX 2 — Load Balancing Data Inconsistency (CRITICAL)

### Problem

The dual capacity table (Cell 21) shows Yellowstone at 120% and Zion at 104% of K_infra using `df["TRV"].max()` across all years. But the load balancing (Cell 34) uses `hist[hist.index.year >= 2022].groupby(month).mean()` — averaging recent months, which produces lower values. Result: load balancing shows 0 visitors diverted for Yellowstone and Zion, contradicting the dual capacity findings.

### Solution

Change the load balancing cell (Cell 34) to use the most recent complete year (2024) of actual monthly data as the demand input instead of a 3-year average:

```python
for ax, park in zip(axes, PARKS):
    K_inf_monthly = K_INFRA_MONTHLY[park]
    hist = park_data[park]["TRV"]
    # Use 2024 actual monthly data (most recent complete year)
    recent = hist[hist.index.year == 2024]
    if len(recent) < 12:
        # Fallback: use most recent year with all 12 months
        for yr in sorted(hist.index.year.unique(), reverse=True):
            candidate = hist[hist.index.year == yr]
            if len(candidate) == 12:
                recent = candidate
                break
    demand_array = recent.values
    # ... rest of the loop stays the same
```

Make sure the bar chart x-axis labels match the months correctly.

Also make ALL peak utilization calculations consistent across the notebook. Everywhere that computes "peak utilization" should use `df[df["Year"] >= 2022]["TRV"].max()`. This applies to:
- The dual capacity table (Cell 21) — change `df["TRV"].max()` to `df[df["Year"] >= 2022]["TRV"].max()`
- The Folium map (Cell 31) — already uses `df[df["Year"] >= 2022]["TRV"].max()`, keep as-is
- The executive summary (Cell 47) — already uses `df[df["Year"] >= 2022]["TRV"].max()`, keep as-is

This ensures every "peak utilization" number in the notebook refers to the same data window (2022+), not all-time peaks that may include anomalous years.

---

## FIX 3 — Limitations Formatting

Assumptions 6 and 7 currently appear AFTER the "End of analysis" divider line in the limitations markdown cell (Cell 46). Move them into the numbered list BEFORE the divider so they read as items 6 and 7 in a continuous list of 7 assumptions. The cell should end with:

```markdown
7. **Constant infrastructure assumption for K_infra.** We assume infrastructure capacity does not change over the forecast horizon (2025–2028). This is necessary to produce a fixed benchmark. It is reasonable because major NPS infrastructure projects (road widening, new parking) take 5–10+ years from planning to completion due to environmental review requirements.

---

*End of analysis. All code, models, and visualizations are reproducible by running this notebook sequentially from top to bottom.*
```

---

## IMPROVEMENT 1 — Add Per-Park SARIMAX Forecasts

Currently SARIMAX only runs on Zion. After the Zion SARIMAX section (after the naive baseline comparison cell), add a new markdown cell and code cell that fits SARIMAX to Yellowstone and Glacier as well using the same auto_arima approach.

Generate 36-month forecasts for each park and create a 1x3 subplot figure showing all three parks' forecasts side by side (Yellowstone, Zion, Glacier). Each subplot should show training data, test data (if available), forecast line, and 95% confidence interval. Save as `sarimax_all_parks.svg`.

Store per-park SARIMAX results in a dictionary:
```python
sarimax_results = {}
# For each park, store: model order, seasonal_order, AIC, BIC, forecast_mean, forecast_ci
```

The markdown cell before the code should say something like:

```markdown
### Generalization Across Parks

To verify that our time-series methodology is not overfit to a single park's dynamics, we apply the same automated SARIMAX model selection procedure to all three parks. This demonstrates that the approach generalizes across parks with fundamentally different visitation patterns — Yellowstone's gradual plateau, Zion's rapid post-2010 surge, and Glacier's sharp seasonal spikes.
```

---

## IMPROVEMENT 2 — Add Coefficient of Variation and Gini Metrics to Load Balancing

The Social Impact section (Cell 44) mentions that the "coefficient of variation of monthly demand drops significantly after applying the reservation algorithm" but this is never actually computed. After the load balancing summary print in Cell 34, add this calculation:

```python
print("\nTEMPORAL EQUITY METRICS")
print("=" * 60)
for park in PARKS:
    hist = park_data[park]["TRV"]
    recent = hist[hist.index.year == 2024]
    if len(recent) < 12:
        for yr in sorted(hist.index.year.unique(), reverse=True):
            candidate = hist[hist.index.year == yr]
            if len(candidate) == 12:
                recent = candidate
                break
    demand = recent.values.astype(float)
    K_inf = K_INFRA_MONTHLY[park]
    smoothed_eq, _ = simulate_dynamic_reservations(demand, K_inf)

    cv_before = np.std(demand) / np.mean(demand) if np.mean(demand) > 0 else 0
    cv_after = np.std(smoothed_eq) / np.mean(smoothed_eq) if np.mean(smoothed_eq) > 0 else 0
    
    n = len(demand)
    gini_before = np.sum(np.abs(np.subtract.outer(demand, demand))) / (2 * n * np.sum(demand)) if np.sum(demand) > 0 else 0
    gini_after = np.sum(np.abs(np.subtract.outer(smoothed_eq, smoothed_eq))) / (2 * n * np.sum(smoothed_eq)) if np.sum(smoothed_eq) > 0 else 0

    print(f"  {PARK_NAMES[park]}:")
    print(f"    CV  (before): {cv_before:.3f}  ->  CV  (after): {cv_after:.3f}  ({(cv_after/cv_before - 1)*100:+.1f}%)")
    print(f"    Gini(before): {gini_before:.3f}  ->  Gini(after): {gini_after:.3f}  ({(gini_after/gini_before - 1)*100:+.1f}%)")
```

---

## IMPROVEMENT 3 — Add Comprehensive Model Comparison Table

After the XGBoost evaluation cell (Cell 25), add a new code cell that presents a unified comparison of ALL models:

```python
print("\nCOMPREHENSIVE MODEL COMPARISON")
print("=" * 65)
print(f"  {'Model':<28s} {'Metric':<8s} {'Value':>12s} {'Notes'}")
print(f"  {'─' * 60}")
print(f"  {'Naive Seasonal Baseline':<28s} {'MAE':<8s} {mae_naive:>12,.0f} {'Repeat last year same month'}")
print(f"  {'Naive Seasonal Baseline':<28s} {'RMSE':<8s} {rmse_naive:>12,.0f} {''}")
print(f"  {'SARIMAX (auto-selected)':<28s} {'MAE':<8s} {mae_sarimax:>12,.0f} {'Time-series, 36-mo forecast'}")
print(f"  {'SARIMAX (auto-selected)':<28s} {'RMSE':<8s} {rmse_sarimax:>12,.0f} {''}")
print(f"  {'XGBoost (16 features)':<28s} {'R²':<8s} {r2_test:>12.4f} {'Cross-park tabular regression'}")
print(f"  {'XGBoost (16 features)':<28s} {'RMSE':<8s} {rmse_test:>12,.0f} {''}")
print(f"  {'Verhulst Logistic':<28s} {'---':<8s} {'---':>12s} {'Long-run carrying capacity'}")
```

---

## IMPROVEMENT 4 — Quantify Environmental Impact

The Environmental Impact section (Cell 42) references trail erosion and RV emissions but never computes actual numbers. Add a code cell right AFTER the Environmental Impact markdown cell that computes:

```python
print("QUANTIFIED ENVIRONMENTAL IMPACT")
print("=" * 55)

for park in PARKS:
    df = park_data[park]
    recent = df[df["Year"] >= 2022]

    # Average monthly RV count and total visitors in peak season (Jun-Sep)
    peak_season = recent[(recent["Month"] >= 6) & (recent["Month"] <= 9)]
    peak_rv = peak_season["RV"].mean()
    peak_trv = peak_season["TRV"].mean()

    # CO2 estimate: assume avg 20 miles driven in park
    # Passenger vehicle: ~0.89 lbs CO2/mile (EPA, 2021)
    # RV: ~3.5x that = 3.1 lbs CO2/mile
    miles_in_park = 20
    co2_per_car_mile = 0.89  # lbs
    rv_multiplier = 3.5

    monthly_car_co2 = (peak_trv - peak_rv) * miles_in_park * co2_per_car_mile
    monthly_rv_co2 = peak_rv * miles_in_park * co2_per_car_mile * rv_multiplier
    total_monthly_co2 = monthly_car_co2 + monthly_rv_co2
    rv_share = monthly_rv_co2 / total_monthly_co2 * 100 if total_monthly_co2 > 0 else 0

    print(f"\n  {PARK_NAMES[park]} (peak season monthly avg):")
    print(f"    Avg peak-season monthly visitors:  {peak_trv:>10,.0f}")
    print(f"    Avg peak-season monthly RVs:       {peak_rv:>10,.0f}")
    print(f"    RV CO2 share of vehicle emissions:  {rv_share:>10.1f}%")
    print(f"    Total vehicle CO2/month:            {total_monthly_co2/2000:>10,.0f} tons")
```

---

## ORDER OF OPERATIONS

1. Fix 1 (SARIMAX overhaul with auto_arima) — affects many downstream cells
2. Improvement 1 (Per-park SARIMAX) — do right after Fix 1 since it uses same approach
3. Fix 2 (Load balancing data consistency)
4. Fix 3 (Limitations formatting)
5. Improvement 2 (CV/Gini temporal equity metrics)
6. Improvement 3 (Model comparison table)
7. Improvement 4 (Environmental quantification)
8. Re-export ALL SVGs and the Folium map HTML
9. Update the executive summary cell to reflect any changed SARIMAX numbers
10. Run full notebook top-to-bottom to verify

---

## DO NOT CHANGE

- The Verhulst logistic growth fitting and dual capacity framework — working correctly
- The XGBoost model, feature engineering, and SHAP analysis — working correctly (R² = 0.9522)
- The infrastructure sensitivity analysis (both Verhulst and K_infra perturbation)
- The Folium map visualization logic (just re-export after data fixes)
- The Environmental/Economic/Social/Ethical markdown narrative sections — only ADD code cells to quantify, do not modify the existing markdown text
- The overall Phase 1-5 structure
- The data dictionary
- The `simulate_dynamic_reservations` function
- The `K_INFRA_MONTHLY` values
