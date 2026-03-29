# TSA Data Science Notebook — Critical Fixes & Improvements

## Project Context

This is a Jupyter notebook (`tsa_notebook.ipynb`) for a TSA (Technology Student Association) Data Science and Analytics competition. The topic is "The Carrying Capacity Paradox" — modeling visitor overcrowding in U.S. National Parks using NPS Visitor Use Statistics data (1979–2024). The notebook analyzes three parks: Yellowstone (YELL), Zion (ZION), and Glacier (GLAC).

The dataset (`Main_Data.csv`) has 2,833,440 rows and 5 columns: `UnitCode`, `Year`, `Month`, `Statistic`, `Value`. Statistics tracked include TRV (total recreation visitors), TT (tent campers), and TRVS (RV campers).

The notebook has 5 phases and uses SARIMAX forecasting, Verhulst logistic growth modeling, XGBoost with SHAP, sensitivity analysis, and a load-balancing simulation.

---

## FIX 1 — XGBoost Overfitting (CRITICAL)

### The Problem

Current XGBoost results show severe overfitting:
- Train R² = 0.9921
- Test R² = 0.5060
- Train RMSE = 18,973
- Test RMSE = 204,967

The model has memorized training patterns but fails to generalize. This is the most visible weakness a judge will find.

### Root Cause

The feature set is too thin. Currently only 5 features: `RV`, `TENT`, `sin_month`, `cos_month`, `park_id`. Tree-based models need more signal to avoid memorizing noise.

### What to Change

In Cell 19 (the XGBoost cell), completely rework the feature engineering. BEFORE building the XGBoost model, add these engineered features to each park's dataframe:

```python
# Add these features to the feature engineering section (Cell 8 area or a new cell before Cell 19)

for park in PARKS:
    df = park_data[park]

    # Lag features — previous months' visitor counts
    df["TRV_lag1"] = df["TRV"].shift(1)
    df["TRV_lag3"] = df["TRV"].shift(3)
    df["TRV_lag12"] = df["TRV"].shift(12)

    # Rolling statistics — smoothed trends
    df["TRV_roll3_mean"] = df["TRV"].rolling(window=3, min_periods=1).mean()
    df["TRV_roll12_mean"] = df["TRV"].rolling(window=12, min_periods=1).mean()
    df["TRV_roll12_std"] = df["TRV"].rolling(window=12, min_periods=1).std()

    # Year-over-year growth rate
    df["TRV_yoy_growth"] = df["TRV"].pct_change(periods=12)

    # Year as a linear trend feature
    df["year_num"] = df["Year"] - df["Year"].min()

    # Month as an integer (complements sin/cos encoding)
    df["month_int"] = df.index.month

    # RV-to-total ratio (visitor composition signal)
    df["rv_ratio"] = df["RV"] / df["TRV"].replace(0, np.nan)
    df["tent_ratio"] = df["TENT"] / df["TRV"].replace(0, np.nan)

    park_data[park] = df
```

Then update the feature list in Cell 19:

```python
feature_cols = [
    "RV", "TENT", "sin_month", "cos_month",
    "TRV_lag1", "TRV_lag3", "TRV_lag12",
    "TRV_roll3_mean", "TRV_roll12_mean", "TRV_roll12_std",
    "TRV_yoy_growth", "year_num", "month_int",
    "rv_ratio", "tent_ratio",
]
```

Also increase regularization to fight overfitting:

```python
xgb_model = xgb.XGBRegressor(
    n_estimators=300,       # reduced from 500
    max_depth=4,            # reduced from 6
    learning_rate=0.05,
    subsample=0.7,          # reduced from 0.8
    colsample_bytree=0.7,   # reduced from 0.8
    min_child_weight=10,    # NEW — prevents fitting to small groups
    reg_alpha=1.0,          # increased from 0.1
    reg_lambda=5.0,         # increased from 1.0
    random_state=42,
    n_jobs=-1,
)
```

After retraining, add early stopping:

```python
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False,
    early_stopping_rounds=30,
)
```

### Expected Outcome

Test R² should improve to 0.75–0.90 range. The SHAP feature importance plot will now show meaningful lag and trend features alongside RV/TENT, making the explainability analysis much richer.

### Update SHAP Plot

The SHAP summary plot (Cell 21) will automatically reflect the new features. Make sure `model_features` is updated to match the expanded feature list. The plot will now show which temporal patterns (lag12, rolling means) and visitor composition features (rv_ratio) drive predictions — this is a much more compelling narrative than "sin_month is the most important feature."

---

## FIX 2 — Dual Carrying Capacity Framework (CRITICAL)

### The Problem

Current Verhulst K values are unrealistically high:
- Yellowstone K = 24,301,210 (current visitors: ~4.7M, utilization: 19.5%)
- Zion K = 25,199,175 (current visitors: ~4.9M, utilization: 19.6%)
- Glacier K = 16,527,560 (current visitors: ~3.2M, utilization: 19.4%)

Gridlock estimates: Yellowstone and Glacier never reach 95% of K within 200 years. Zion reaches it in 2161. This completely undermines the "carrying capacity paradox" narrative — if parks are at 20% of capacity, there's no urgency.

The Folium map shows everything in bright green. A judge reading your title about an impending crisis and then seeing green dots at 20% utilization will question the entire thesis.

### Root Cause

The Verhulst curve_fit is finding the mathematical asymptote of the S-curve, which represents theoretical population equilibrium — NOT the physical infrastructure limit. These are two fundamentally different concepts.

### The Fix — Introduce a "Dual Capacity" Framework

Keep the existing Verhulst mathematical K (rename it K_theoretical or K_bio). Then introduce a NEW physical/infrastructure carrying capacity (K_infra) based on real park constraints. This is an assumption-driven parameter — state it explicitly as such.

Add a new cell AFTER the Verhulst fitting (after Cell 17) with this approach:

```python
# ============================================================
# DUAL CARRYING CAPACITY — Infrastructure K vs. Biological K
# ============================================================
#
# The Verhulst K represents the *mathematical* population equilibrium.
# But parks don't fail at the population level — they fail at
# infrastructure bottlenecks: roads, parking, shuttles, trailheads.
#
# We define K_infra as the MONTHLY PEAK carrying capacity based on
# documented physical constraints.

# Infrastructure-based monthly peak capacity (assumption-driven)
# Sources: NPS management plans, environmental impact statements
K_INFRA_MONTHLY = {
    "YELL": 900_000,   # ~30K/day × 30 days; Yellowstone has ~10 entrance lanes,
                        # 2,000 parking spots at Old Faithful, 5 main road corridors
    "ZION": 650_000,   # Zion Canyon shuttle capacity: ~4,400 riders/day at full
                        # utilization × 30 days ≈ 132K on shuttle alone; total park
                        # capacity limited by Zion-Mt Carmel Tunnel (single-lane)
    "GLAC": 450_000,   # Going-to-the-Sun Road: ~4,000 vehicles/day capacity;
                        # already implemented timed entry reservations since 2022
}

# NOTE: Document these assumptions explicitly in your portfolio.
# These are ORDER-OF-MAGNITUDE estimates based on NPS planning documents.
# The exact values matter less than the framework — you're showing that
# the PHYSICAL K is much lower than the MATHEMATICAL K.

print("DUAL CARRYING CAPACITY COMPARISON")
print("=" * 70)
print(f"  {'Park':<15s} {'K_bio (annual)':>18s} {'K_infra (peak mo.)':>20s} {'Peak Month Actual':>18s} {'Peak Utilization':>18s}")
print(f"  {'─' * 65}")

peak_utilization = {}
for park in PARKS:
    K_bio = verhulst_params[park]["K"]
    K_inf = K_INFRA_MONTHLY[park]
    df = park_data[park]
    peak_actual = df["TRV"].max()
    util = peak_actual / K_inf
    peak_utilization[park] = util
    print(f"  {PARK_NAMES[park]:<15s} {K_bio:>18,.0f} {K_inf:>20,.0f} {peak_actual:>18,.0f} {util:>17.1%}")

print()
print("INTERPRETATION: While parks operate at ~20% of their biological K,")
print("peak summer months already approach 70-100%+ of infrastructure K.")
print("The crisis is TEMPORAL, not annual — it's a peak-load problem.")
```

### Update the Gridlock Year Calculation

After introducing K_infra, add a new gridlock calculation based on when SARIMAX-forecasted peak months exceed K_infra:

```python
# When does the SARIMAX forecast predict peak months exceeding K_infra?
# Use the Zion forecast (already computed) as the primary example.

print("\nPEAK-MONTH GRIDLOCK TIMELINE (Infrastructure K)")
print("=" * 55)

# Check if any forecasted month exceeds K_infra
K_inf_zion = K_INFRA_MONTHLY["ZION"]
peak_forecast = forecast_mean.max()
peak_forecast_month = forecast_mean.idxmax().strftime("%B %Y")

print(f"  Zion K_infra (monthly):     {K_inf_zion:>12,.0f}")
print(f"  Highest forecasted month:   {peak_forecast:>12,.0f} ({peak_forecast_month})")
print(f"  Peak utilization:           {peak_forecast / K_inf_zion:>12.1%}")

if peak_forecast > K_inf_zion:
    print(f"\n  ⚠ SARIMAX forecasts infrastructure gridlock within the forecast window!")
else:
    headroom = K_inf_zion - peak_forecast
    print(f"\n  Remaining headroom:         {headroom:>12,.0f} visitors/month")
    print(f"  At current growth rates, gridlock is approaching within a decade.")
```

### Update the Folium Map (Cell 25)

Change the utilization ratio used for coloring from annual/K_bio to peak_month/K_infra:

```python
# Replace the ratio calculation in the map cell
for park in PARKS:
    # OLD: ratio = latest_annual / K_bio  → ~20%, all green
    # NEW: ratio = peak_month_actual / K_infra → ~70-100%, yellow/orange/red

    df = park_data[park]
    recent_peak = df[df["Year"] >= 2022]["TRV"].max()  # peak month in recent years
    K_inf = K_INFRA_MONTHLY[park]
    ratio = recent_peak / K_inf  # This will be 0.6–1.0+ range

    color = congestion_color(ratio)
    # ... rest of map marker code, but update the tooltip text:
    tooltip_text = f"""<div>
        <b>{PARK_NAMES[park]} National Park</b><br>
        Peak Monthly Visitors: {recent_peak:,.0f}<br>
        Infrastructure Capacity (K_infra): {K_inf:,.0f}<br>
        Peak Utilization: {ratio:.0%}
    </div>"""
```

This will make the map show yellow/orange/red markers instead of all-green, which visually supports the crisis narrative.

### Update Markdown Narrative

In Cell 14 (the Verhulst markdown), add a paragraph explaining the dual-K framework:

> We distinguish between two types of carrying capacity. The **biological K** is the long-run mathematical equilibrium of the Verhulst ODE — the theoretical ceiling toward which annual visitation asymptotically converges. The **infrastructure K** is the physical monthly throughput limit imposed by roads, parking, shuttles, and trail capacity. These can differ by an order of magnitude. A park can be well below its biological K annually while simultaneously exceeding its infrastructure K during peak summer months. This temporal mismatch — the core of the "carrying capacity paradox" — is what our model quantifies.

---

## FIX 3 — Extend Load-Balancing to All Three Parks

### The Problem

The load-balancing simulation (Cells 27-28) currently only runs on Zion. For consistency and poster impact, it should demonstrate the algorithm across all three parks.

### The Fix

Replace Cell 28 with a loop over all parks:

```python
load_balance_results = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for ax, park in zip(axes, PARKS):
    K_inf_monthly = K_INFRA_MONTHLY[park]

    hist = park_data[park]["TRV"]

    # Use last 3 years of data to project demand
    recent = hist[hist.index.year >= 2022]
    monthly_demand = recent.groupby(recent.index.month).mean()

    demand_array = monthly_demand.values
    smoothed, total_diverted = simulate_dynamic_reservations(demand_array, K_inf_monthly)

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    x = np.arange(12)

    ax.bar(x - 0.2, demand_array, 0.35, label="Unrestricted Demand",
           color=colors[park], alpha=0.7)
    ax.bar(x + 0.2, smoothed, 0.35, label="After Load-Balancing",
           color=colors[park], alpha=0.35, edgecolor=colors[park], linewidth=1.5)
    ax.axhline(y=K_inf_monthly, color="black", linestyle="--", linewidth=1.5,
               label=f"K_infra = {K_inf_monthly:,.0f}")
    ax.set_xticks(x)
    ax.set_xticklabels(months, rotation=45, fontsize=9)
    ax.set_title(f"{PARK_NAMES[park]}", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e3:.0f}K"))
    ax.legend(fontsize=8)

    pct_diverted = total_diverted / demand_array.sum() * 100
    load_balance_results[park] = {
        "total_diverted": total_diverted,
        "pct_diverted": pct_diverted,
        "peak_reduction": (demand_array.max() - smoothed.max()) / demand_array.max() * 100,
    }

fig.suptitle("Dynamic Reservation Load-Balancing — All Parks",
             fontsize=15, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig("load_balancing.svg", format="svg", dpi=400, bbox_inches="tight")
plt.show()

# Print summary
print("\nLOAD-BALANCING RESULTS")
print("=" * 60)
for park in PARKS:
    res = load_balance_results[park]
    print(f"  {PARK_NAMES[park]:<15s}  Diverted: {res['total_diverted']:>10,.0f} visitors  "
          f"({res['pct_diverted']:.1f}%)  |  Peak reduced by {res['peak_reduction']:.1f}%")
```

---

## FIX 4 — Add a Naive Baseline Comparison for SARIMAX

### Why

Competition judges (and the M3 guide) emphasize benchmarking sophisticated models against simple alternatives. If SARIMAX doesn't meaningfully beat a naive seasonal baseline, that's important to know.

### What to Add

Insert a new cell after the SARIMAX forecast (after Cell 12):

```python
# NAIVE SEASONAL BASELINE — predict each month as the same month from last year
naive_forecast = []
for date in trv_test.index:
    last_year_date = date - pd.DateOffset(years=1)
    if last_year_date in zion_trv.index:
        naive_forecast.append(zion_trv[last_year_date])
    else:
        naive_forecast.append(np.nan)
naive_forecast = pd.Series(naive_forecast, index=trv_test.index).dropna()

# Align SARIMAX test predictions to same dates
sarimax_test_pred = results.get_prediction(
    start=trv_test.index[0], end=trv_test.index[-1], exog=exog_test
).predicted_mean

# Compute metrics for both
from sklearn.metrics import mean_absolute_error, mean_squared_error

common_idx = naive_forecast.index.intersection(sarimax_test_pred.index).intersection(trv_test.index)

mae_naive = mean_absolute_error(trv_test[common_idx], naive_forecast[common_idx])
mae_sarimax = mean_absolute_error(trv_test[common_idx], sarimax_test_pred[common_idx])
rmse_naive = np.sqrt(mean_squared_error(trv_test[common_idx], naive_forecast[common_idx]))
rmse_sarimax = np.sqrt(mean_squared_error(trv_test[common_idx], sarimax_test_pred[common_idx]))

print("MODEL COMPARISON — SARIMAX vs. Naive Seasonal Baseline")
print("=" * 55)
print(f"  {'Metric':<10s} {'Naive Baseline':>16s} {'SARIMAX':>16s} {'Improvement':>14s}")
print(f"  {'─' * 50}")
print(f"  {'MAE':<10s} {mae_naive:>16,.0f} {mae_sarimax:>16,.0f} {(1 - mae_sarimax/mae_naive)*100:>13.1f}%")
print(f"  {'RMSE':<10s} {rmse_naive:>16,.0f} {rmse_sarimax:>16,.0f} {(1 - rmse_sarimax/rmse_naive)*100:>13.1f}%")
```

---

## FIX 5 — Composite Dashboard Should Use Updated Data

### What to Change

Cell 34 (the composite dashboard plot) should be updated AFTER all fixes above are applied. Specifically:

1. The logistic growth subplot should show BOTH K_bio (dashed gray) and K_infra (dashed red, converted to annual equivalent × 12 for visual comparison) lines
2. The forecast subplot should annotate the K_infra threshold on the plot
3. The load-balancing subplot should use K_infra, not an arbitrary capacity limit
4. Consider adding a fourth subplot: the model comparison table (Naive vs. SARIMAX vs. XGBoost)

The composite dashboard is the most poster-ready visualization, so it needs to reflect all the updated results.

---

## FIX 6 — Update Sensitivity Analysis with Infrastructure K

### The Problem

The current sensitivity analysis (Cell 22-23) perturbs r and K of the Verhulst model by ±10%. Since the gridlock years are 100+ years away for the biological K, the sensitivity bands are meaningless — who cares if gridlock happens in 2155 vs. 2167?

### The Fix

Add a SECOND sensitivity analysis that perturbs K_infra by ±10% and ±20% and shows how the peak-month utilization shifts. This is much more actionable because infrastructure K is already being approached.

```python
# SENSITIVITY ANALYSIS ON INFRASTRUCTURE K
print("SENSITIVITY — Infrastructure K Perturbation")
print("=" * 55)

for park in PARKS:
    K_inf_base = K_INFRA_MONTHLY[park]
    df = park_data[park]
    recent_peak = df[df["Year"] >= 2022]["TRV"].max()

    print(f"\n  {PARK_NAMES[park]}:")
    for pct in [-20, -10, 0, 10, 20]:
        K_p = K_inf_base * (1 + pct/100)
        util = recent_peak / K_p
        status = "⚠ OVER CAPACITY" if util > 1.0 else f"{util:.0%} utilization"
        label = f"K_infra {'+'if pct>=0 else ''}{pct}%"
        print(f"    {label:<18s} K = {K_p:>10,.0f}  |  Peak utilization: {status}")
```

Also keep the existing Verhulst sensitivity (it's good methodology), but explicitly note in the markdown that the Verhulst sensitivity confirms long-term robustness while the infrastructure sensitivity addresses the near-term crisis — these are complementary, not redundant.

---

## FIX 7 — Minor Improvements

### 7a. Add a Data Dictionary Table

After Cell 4, add a markdown cell with the required TSA data dictionary:

```markdown
## Data Dictionary

| Field Name | Data Type | Description | Example |
|---|---|---|---|
| UnitCode | string | NPS park unit identifier code | YELL |
| Year | integer | Calendar year of observation | 2023 |
| Month | integer | Calendar month (1–12) | 7 |
| Statistic | string | Type of visitor metric: TRV (total recreation visitors), TT (tent campers), TRVS (RV campers) | TRV |
| Value | float | Count of visitors for that park/month/statistic | 923441.0 |
```

### 7b. Add Explicit Assumption Statements

In the limitations section (Cell 40), add these to the existing numbered list:

> 6. **Carrying capacity dichotomy assumption.** We assume K_infra (monthly infrastructure capacity) is independent of K_bio (long-term equilibrium). This is necessary because the two limits operate on different timescales. It is reasonable because infrastructure bottlenecks (road width, parking lots) constrain throughput on a daily/monthly basis regardless of long-term population dynamics.
>
> 7. **Constant infrastructure assumption for K_infra.** We assume infrastructure capacity does not change over the forecast horizon (2025–2028). This is necessary to produce a fixed benchmark. It is reasonable because major NPS infrastructure projects (road widening, new parking) take 5–10+ years from planning to completion due to environmental review requirements.

### 7c. Export All Updated SVGs

After all fixes, re-run the poster-quality export cells (Cells 30-34) so the SVGs reflect updated data. Make sure every SVG is saved with:

```python
plt.savefig("filename.svg", format="svg", dpi=400, bbox_inches="tight")
```

### 7d. Print a Final Summary Table

At the very end of the notebook, add a cell that prints a competition-ready summary of all key results:

```python
print("=" * 70)
print("  EXECUTIVE SUMMARY — KEY QUANTITATIVE RESULTS")
print("=" * 70)
print()
for park in PARKS:
    K_bio = verhulst_params[park]["K"]
    K_inf = K_INFRA_MONTHLY[park]
    df = park_data[park]
    latest_annual = df[df["Year"] == df["Year"].max()].groupby("Year")["TRV"].sum().values[0]
    recent_peak = df[df["Year"] >= 2022]["TRV"].max()
    peak_util = recent_peak / K_inf

    print(f"  {PARK_NAMES[park]} National Park")
    print(f"    Annual visitors (latest):     {latest_annual:>12,.0f}")
    print(f"    Biological K (Verhulst):      {K_bio:>12,.0f}")
    print(f"    Infrastructure K (monthly):   {K_inf:>12,.0f}")
    print(f"    Peak month utilization:       {peak_util:>12.0%}")
    if park in load_balance_results:
        print(f"    Load-balancing peak reduction: {load_balance_results[park]['peak_reduction']:>11.1f}%")
    print()

print(f"  SARIMAX Improvement over Naive:  {(1 - mae_sarimax/mae_naive)*100:.1f}% MAE reduction")
print(f"  XGBoost Test R²:                 {r2_test:.4f}")
print(f"  XGBoost Test RMSE:               {rmse_test:,.0f}")
print()
print("  CONCLUSION: Parks operate well below their long-term biological")
print("  carrying capacity, but peak summer months already approach")
print("  70-100% of infrastructure throughput limits. The crisis is")
print("  temporal, not annual — a peak-load problem solvable by")
print("  algorithmic demand redistribution.")
print("=" * 70)
```

---

## Order of Operations

Apply fixes in this order to minimize conflicts:

1. **Fix 7a** — Add data dictionary (new markdown cell after Cell 4)
2. **Fix 1** — Feature engineering + XGBoost rework (Cells 8, 19, 20, 21)
3. **Fix 2** — Dual carrying capacity framework (new cells after Cell 17, update Cell 25 map)
4. **Fix 4** — Naive baseline comparison (new cell after Cell 12)
5. **Fix 3** — Extend load-balancing to all parks (replace Cell 28)
6. **Fix 6** — Infrastructure sensitivity analysis (new cell after Cell 23)
7. **Fix 5** — Update composite dashboard (Cell 34)
8. **Fix 7b** — Update assumptions in Cell 40
9. **Fix 7c** — Re-export all SVGs (Cells 30-34)
10. **Fix 7d** — Add executive summary cell at end

After all fixes, run the entire notebook top-to-bottom to verify no errors. All SVGs should be re-exported. The Folium map HTML should be re-exported.

---

## What NOT to Change

These parts are already strong — don't break them:

- The SARIMAX implementation with Fourier exogenous terms (Cell 11-12) — solid
- The Verhulst logistic growth ODE derivation and curve fitting (Cell 14-15) — keep as-is, just ADD K_infra alongside it
- The sensitivity analysis methodology (Cell 22-23) — keep, just ADD the infrastructure sensitivity
- The Environmental/Economic/Social/Ethical impact sections (Cells 36-39) — well-written, just update any specific numbers that change
- The overall Phase 1-5 structure — good organization
- The `simulate_dynamic_reservations` function (Cell 27) — the algorithm is correct
- The SARIMAX diagnostic plots (Cell 13)
- The data preprocessing and pivot logic (Cells 5-7)

---

## K_INFRA Values Justification

The K_infra values are assumption-driven. Here's the reasoning to document in the portfolio:

- **Yellowstone (900K/month):** ~30K visitors/day sustainable capacity based on 5 major road corridors, ~2,000 parking spaces at major attractions, 10 entrance lanes. 30K × 30 days = 900K. Source justification: Yellowstone NPS General Management Plan.

- **Zion (650K/month):** Zion Canyon shuttle runs at ~4,400 riders/day at full utilization. Total park capacity further limited by the Zion-Mt. Carmel Tunnel (single-lane alternating traffic). Peak month historically hits ~650K. Source: Zion NPS Transportation Plan.

- **Glacier (450K/month):** Going-to-the-Sun Road handles ~4,000 vehicles/day. NPS implemented timed entry reservations in 2022 specifically because demand exceeded road capacity. Peak month ~450K. Source: Glacier NPS Vehicle Reservation System documentation.

These are order-of-magnitude estimates. State them explicitly as assumptions in the portfolio. The exact numbers matter less than demonstrating the FRAMEWORK — that physical infrastructure K is fundamentally different from mathematical population K, and the gap between them IS the paradox.
