"""FIN 394 Project 2: CAPM and Fama-French tests, step by step like the Excel workbook.

Run with:  streamlit run app.py
"""
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import ff_core as core

st.set_page_config(page_title="FIN 394 Asset-Pricing Tests", layout="wide")
st.title("Asset-Pricing Tests: CAPM and Fama-French")
st.caption("Same steps as the Part 1 workbook: data, descriptive statistics, time-series "
           "regressions, residual covariance, GRS, one-shot and Fama-MacBeth, pricing errors, checks.")


# ------------------------------------------------------------------ helpers
def fmt(table, decimals=3):
    """t-statistics to 2 decimals, everything else to `decimals`, like the workbook."""
    formats = {}
    for column in table.columns:
        if pd.api.types.is_float_dtype(table[column]):
            name = str(column)
            if name.startswith("t") and not name.startswith("t (") or name == "t":
                formats[column] = "{:.2f}"
            elif name == "p-value":
                formats[column] = "{:.2e}"
            else:
                formats[column] = "{:." + str(decimals) + "f}"
    return table.style.format(formats, na_rep="")


def method_note(what, formula, why):
    st.markdown(f"**What:** {what}  \n**Formula:** {formula}  \n**Why:** {why}")


def parse_month(text):
    text = text.strip()
    if not re.fullmatch(r"\d{6}|\d{4}-\d{2}", text):
        return None, "Use YYYYMM or YYYY-MM, for example 199610 or 1996-10."
    digits = text.replace("-", "")
    if not 1 <= int(digits[4:]) <= 12:
        return None, "The month must be from 01 to 12."
    try:
        return pd.Timestamp(datetime.strptime(digits, "%Y%m")), None
    except ValueError:
        return None, "Please enter a valid year and month."


@st.cache_data(show_spinner="Downloading and parsing the Ken French files...")
def get_data(use_network):
    messages, ok = [], True
    for name in core.FILENAMES.values():
        good, message = core.download_or_cache(name, use_network=use_network)
        messages.append(message)
        ok = ok and good
    if not ok:
        return None, None, messages
    try:
        all_factors, portfolios = core.load_tables()
    except (OSError, ValueError, KeyError, IndexError) as error:
        messages.append(f"Data check failed: {error}")
        return None, None, messages
    return all_factors, portfolios, messages


# ------------------------------------------------------------------ sidebar inputs
with st.sidebar:
    st.header("Inputs")
    use_network = st.checkbox("Download fresh files (uncheck to use the cache only)", value=True)
    if st.button("Reload data"):
        get_data.clear()

    all_factors, portfolios, data_messages = get_data(use_network)

    factors = st.multiselect("Factors", core.VALID_FACTORS, default=["RMRF", "SMB", "HML"],
                             help="RMRF alone = CAPM; RMRF, SMB, HML = FF3F; all four = with momentum.")
    factors = [x for x in core.VALID_FACTORS if x in factors]  # keep a fixed order
    start_text = st.text_input("Start month", "1996-10")
    end_text = st.text_input("End month", "2026-09")

if all_factors is None:
    st.error("The data could not be loaded. Check the messages below, then press "
             "**Reload data** in the sidebar.")
    for message in data_messages:
        st.write("- " + message)
    st.stop()

# Validate inputs: every problem is shown, and the user simply edits the sidebar.
problems = []
start, problem = parse_month(start_text)
if problem:
    problems.append(f"Start month: {problem}")
end, problem = parse_month(end_text)
if problem:
    problems.append(f"End month: {problem}")

sample, warnings = None, []
if not problems:
    window_problems, warnings, sample = core.check_window(all_factors, portfolios, factors, start, end)
    problems += window_problems

for warning in warnings:
    st.warning(warning)
if problems:
    for problem in problems:
        st.error(problem)
    st.info("Fix the inputs in the sidebar and the results update automatically.")
    st.stop()


@st.cache_data(show_spinner="Running the tests...")
def cached_run(factors, start, end, _sample):
    return core.run_all(_sample, list(factors))


r = cached_run(tuple(factors), sample["start"], sample["end"], sample)
T, N, K = r["T"], r["N"], r["K"]
context = (f"Model: {r['model']} ({', '.join(factors)}) | Window: {sample['start']:%Y-%m} to "
           f"{sample['end']:%Y-%m} | T={T}, N={N}, K={K}")

# ------------------------------------------------------------------ headline
st.subheader(context)
grs = r["grs"]
c1, c2, c3, c4 = st.columns(4)
if grs["Status"] == "Computed":
    c1.metric("GRS F", f"{grs['GRS F-statistic']:.3f}", f"critical {grs['5% critical value']:.3f}",
              delta_color="off")
    c2.metric("GRS p-value", f"{grs['p-value']:.2e}",
              "Reject" if grs["Reject at 5%"] else "Fail to reject", delta_color="off")
else:
    c1.metric("GRS", "Not computed")
    c2.write(grs["Status"])
c3.metric("Mean |α| (%/mo)", f"{r['mean_abs_alpha']:.3f}")
c4.metric("Cross-sectional R²", f"{r['one_shot']['r_squared']:.3f}")
st.info(core.summary_text(r, factors))

steps = st.tabs(["1. Data", "2. Descriptive stats", "3. Time-series", "4. Residuals & covariance",
                 "5. GRS", "6. Cross-section", "7. Pricing errors & charts", "8. Checks", "9. Download"])

# ------------------------------------------------------------------ 1. Data
with steps[0]:
    method_note("Monthly factors, RF and the 25 value-weighted size and book-to-market portfolios.",
                "Downloaded from the Ken French Data Library (3 tries, then the cached copy).",
                "Same inputs as the Data sheet in Part 1.")
    for message in data_messages:
        st.write("- " + message)
    info = pd.DataFrame({
        "File": list(core.FILENAMES.values()),
        "Download time (UTC)": [core.download_date(n) for n in core.FILENAMES.values()],
    })
    st.dataframe(info, hide_index=True)
    st.write(f"First month **{sample['start']:%Y-%m}**, last month **{sample['end']:%Y-%m}**, "
             f"**{T}** months. No missing values in the window.")
    with st.expander("Factors and RF in the window"):
        st.dataframe(sample["factors"].style.format("{:.2f}"))
    with st.expander("Excess returns (raw portfolio return minus that month's RF)"):
        st.dataframe(r["excess"].style.format("{:.3f}"))

# ------------------------------------------------------------------ 2. Descriptive
with steps[1]:
    method_note("Mean, SD and Sharpe ratio, monthly and annualized.",
                "Mean × 12, SD × √12, Sharpe = mean / SD (portfolios: mean raw return − mean RF).",
                "Shows the spread in average returns the models must explain.")
    st.markdown("**Table 1, Panel A: factors and RF**")
    st.dataframe(fmt(r["factor_stats"]))
    st.markdown("**Table 1, Panel B: mean monthly excess returns (%/mo)**")
    st.dataframe(fmt(r["mean_excess_grid"]))
    with st.expander("All 25 portfolios"):
        st.dataframe(fmt(r["portfolio_stats"]))

# ------------------------------------------------------------------ 3. Time-series
with steps[2]:
    method_note("One regression per portfolio of its excess return on the factors.",
                "Rᵉᵢₜ = αᵢ + Σ βᵢₖ fₖₜ + εᵢₜ; t = estimate / SE.",
                "If the model holds, every alpha is zero; the loadings feed the cross-section.")
    st.markdown(f"**Table 2: time-series regressions, {r['model']}** "
                f"(alpha in %/mo; t-tests use {r['ts_df']} df; * 10%, ** 5%, *** 1%)")
    st.dataframe(fmt(r["ts_table"]), height=920)
    a, b = st.columns(2)
    a.markdown("**Alphas (%/mo)**")
    a.dataframe(fmt(r["alpha_grid"]))
    b.markdown("**t(alpha)**")
    b.dataframe(r["t_alpha_grid"].style.format("{:.2f}"))
    top = r["ts_table"]["t(α)"].abs().sort_values(ascending=False).index[:3]
    st.markdown("**Three largest |t(α)|:** " + "; ".join(
        f"{p}: α = {r['ts_table'].loc[p, 'Alpha (%/mo)']:.3f}%, t = {r['ts_table'].loc[p, 't(α)']:.2f}"
        for p in top))

# ------------------------------------------------------------------ 4. Residuals
with steps[3]:
    method_note("Residual (E) matrix and the 25 × 25 residual covariance matrix.",
                "Σ = EᵀE / (T − K − 1); factor covariance Ω uses T − 1.",
                "GRS needs Σ to weigh the alphas by their noise and co-movement.")
    resid = r["ts"]["residuals"]
    st.write(f"E matrix: {resid.shape[0]} months × {resid.shape[1]} portfolios. "
             f"Largest |residual mean| = {resid.mean().abs().max():.2e} (zero up to rounding, "
             "because each regression has an intercept).")
    with st.expander("E matrix"):
        st.dataframe(resid.style.format("{:.3f}"))
    if grs["Status"] == "Computed":
        cov = pd.DataFrame(grs["residual_cov"], index=resid.columns, columns=resid.columns)
        st.markdown("**Residual covariance Σ**")
        st.dataframe(cov.style.format("{:.3f}").background_gradient(cmap="Blues"))
        st.markdown("**Factor covariance Ω**")
        st.dataframe(pd.DataFrame(grs["factor_cov"], index=factors, columns=factors).style.format("{:.3f}"))

# ------------------------------------------------------------------ 5. GRS
with steps[4]:
    method_note("Joint test that all 25 alphas are zero.",
                "F = [(T−N−K)/N] · α′Σ⁻¹α / (1 + f̄′Ω⁻¹f̄) ~ F(N, T−N−K).",
                "25 separate t-tests cannot test all alphas at once, and the alphas are correlated.")
    st.markdown("**Table 3: GRS test**")
    st.dataframe(fmt(r["grs_table"]), hide_index=True)
    if grs["Status"] == "Computed":
        parts = pd.DataFrame({
            "Piece": ["First term (T−N−K)/N", "Second numerator α′Σ⁻¹α",
                      "Second denominator 1 + f̄′Ω⁻¹f̄", "GRS F"],
            "Value": [grs["First term"], grs["Second numerator"],
                      grs["Second denominator"], grs["GRS F-statistic"]]})
        st.dataframe(parts.style.format({"Value": "{:.4f}"}), hide_index=True)
        st.write("Computed with `np.linalg.solve` rather than an explicit inverse, for accuracy.")
    else:
        st.warning(grs["Status"] + " The other tests still ran.")

# ------------------------------------------------------------------ 6. Cross-section
with steps[5]:
    method_note("Regress the 25 mean excess returns on the estimated loadings (one-shot), "
                "and the same regression every month, averaged (Fama-MacBeth).",
                "R̄ᵢ = γ₀ + γ′βᵢ + uᵢ; FM SE = SD(γₜ)/√T.",
                "Tests whether each exposure is rewarded: γ₀ ≈ 0 and each γ ≈ its factor's mean.")
    st.markdown(f"**Table 4: cross-sectional tests** (one-shot df = {N - K - 1}, FM df = {T - 1})")
    st.dataframe(fmt(r["cross_section"], 4), hide_index=True)
    st.write(f"Cross-sectional R² = {r['one_shot']['r_squared']:.3f}. Largest |FM − one-shot gamma| = "
             f"{r['checks'].loc[2, 'Value']:.1e}, so only the standard errors differ.")
    st.markdown("**Premium comparison** (descriptive, not a significance test)")
    st.dataframe(fmt(r["premium_comparison"], 4))
    with st.expander("Monthly Fama-MacBeth gammas"):
        st.dataframe(r["fm"]["monthly_gammas"].style.format("{:.3f}"))
        st.line_chart(r["fm"]["monthly_gammas"])

# ------------------------------------------------------------------ 7. Pricing errors
with steps[6]:
    method_note("Fitted mean excess return from the one-shot gammas, and actual minus fitted.",
                "R̂ᵢ = γ₀ + γ′βᵢ; eᵢ = R̄ᵢ − R̂ᵢ; mean |e|.",
                "Shows which portfolios the model misprices.")
    st.write(f"Mean absolute pricing error = **{r['mean_abs_pricing_error']:.4f}% per month**")
    st.dataframe(fmt(r["pricing_error_grid"]))
    pe = r["pricing_errors"]

    fig, ax = plt.subplots(figsize=(7, 7))
    lo = min(pe["Actual (%/mo)"].min(), pe["Fitted (%/mo)"].min())
    hi = max(pe["Actual (%/mo)"].max(), pe["Fitted (%/mo)"].max())
    pad = max((hi - lo) * 0.1, 0.01)
    bounds = [lo - pad, hi + pad]
    ax.scatter(pe["Actual (%/mo)"], pe["Fitted (%/mo)"], label="Portfolios")
    ax.plot(bounds, bounds, "--", color="gray", label="Fitted = actual")
    for p in pe.index:
        ax.annotate(p, (pe.loc[p, "Actual (%/mo)"], pe.loc[p, "Fitted (%/mo)"]),
                    xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set(xlim=bounds, ylim=bounds, xlabel="Actual mean excess return (%/mo)",
           ylabel="Fitted mean excess return (%/mo)", title=f"Fitted vs actual, {r['model']}")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=0.25)

    fig2, ax2 = plt.subplots(figsize=(10, 4))
    alphas = r["ts"]["coefficients"]["const"]
    ax2.bar(alphas.index, alphas.values)
    ax2.axhline(0, color="black", linewidth=1)
    ax2.set(ylabel="Alpha (%/mo)", title=f"Time-series alphas, {r['model']}")
    ax2.tick_params(axis="x", labelrotation=90)
    ax2.grid(axis="y", alpha=0.25)

    left, right = st.columns(2)
    left.pyplot(fig)
    right.pyplot(fig2)

# ------------------------------------------------------------------ 8. Checks
with steps[7]:
    method_note("The six checks from the Part 1 Checks sheet.",
                "Pass if the gap is below 1e-8.",
                "Confirms the regressions, covariance and cross-section tie out.")
    checks = r["checks"].copy()
    checks["Value"] = [f"{v:.2e}" if v < 1 else f"{v:.0f}" for v in checks["Value"]]
    st.dataframe(checks, hide_index=True)
    if r["checks"]["Pass"].all():
        st.success("All checks passed.")
    else:
        st.error("At least one check failed.")

# ------------------------------------------------------------------ 9. Download
with steps[8]:
    label = f"{'-'.join(factors)}_{sample['start']:%Y%m}-{sample['end']:%Y%m}"
    st.download_button("Download Excel results workbook", core.excel_bytes(r, factors, context),
                       file_name=f"FF_Tests_{label}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.write("One titled sheet per table, the same tables shown in steps 2 to 8.")
