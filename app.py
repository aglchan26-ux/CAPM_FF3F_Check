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

# ------------------------------------------------------------------ colors and style
DARK = "#2F5D3A"     # dark green
SAGE = "#9CAF88"     # sage green
LIGHT = "#DCE6D3"    # light sage
PAPER = "#F4F7F1"    # background
INK = "#1E2B21"      # text

st.set_page_config(page_title="FIN 394 Asset-Pricing Tests", layout="wide")
st.markdown(f"""
<style>
html, body, [class*="css"] {{ font-size: 17px; }}
h1, h2, h3 {{ color: {DARK}; }}
.stTabs [data-baseweb="tab"] {{ font-size: 1.05rem; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ color: {DARK}; }}
.note {{ background: {LIGHT}; border-left: 6px solid {DARK}; padding: 0.7rem 1rem;
         border-radius: 6px; margin-bottom: 1rem; color: {INK}; }}
.verdict-reject {{ background: {DARK}; color: white; padding: 0.15rem 0.6rem; border-radius: 4px; }}
.verdict-fail {{ background: {SAGE}; color: {INK}; padding: 0.15rem 0.6rem; border-radius: 4px; }}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({"axes.facecolor": PAPER, "figure.facecolor": PAPER, "axes.edgecolor": SAGE,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.titlecolor": DARK, "axes.titleweight": "bold"})

st.title("Asset-Pricing Tests: CAPM and Fama-French")
st.caption("Same steps as the Part 1 workbook. Choose the model and window in the sidebar.")


# ------------------------------------------------------------------ helpers
def is_t_column(name):
    name = str(name)
    return name == "t" or bool(re.match(r"^t\(", name))


def highlight_t(value):
    # Dark green cell for |t| > 2, the rough 5% cutoff.
    if isinstance(value, (int, float)) and pd.notna(value) and abs(value) > 2:
        return f"background-color: {DARK}; color: white; font-weight: 600"
    return ""


def fmt(table, decimals=3, all_t=False):
    """t-stats to 2 decimals and highlighted if |t| > 2; other numbers to `decimals`."""
    formats, t_cols = {}, []
    for column in table.columns:
        if not pd.api.types.is_float_dtype(table[column]):
            continue
        if all_t or is_t_column(column):
            formats[column] = "{:.2f}"
            t_cols.append(column)
        elif str(column) == "p-value":
            formats[column] = "{:.2e}"
        else:
            formats[column] = "{:." + str(decimals) + "f}"
    styler = table.style.format(formats, na_rep="")
    if t_cols:
        styler = styler.map(highlight_t, subset=t_cols)
    return styler


def note(what, formula, why):
    st.markdown(f"<div class='note'><b>What:</b> {what}<br><b>Formula:</b> {formula}"
                f"<br><b>Why:</b> {why}</div>", unsafe_allow_html=True)


def verdict(reject):
    cls, text = ("verdict-reject", "Reject") if reject else ("verdict-fail", "Fail to reject")
    return f"<span class='{cls}'>{text}</span>"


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
    factors = st.multiselect("Factors", core.VALID_FACTORS, default=["RMRF", "SMB", "HML"],
                             help="RMRF alone = CAPM; RMRF, SMB, HML = FF3F; all four adds momentum.")
    factors = [x for x in core.VALID_FACTORS if x in factors]
    start_text = st.text_input("Start month", "1996-10")
    end_text = st.text_input("End month", "2026-09")
    st.divider()
    use_network = st.checkbox("Download fresh files (uncheck = cache only)", value=True)
    if st.button("Reload data"):
        get_data.clear()

all_factors, portfolios, data_messages = get_data(use_network)
if all_factors is None:
    st.error("The data could not be loaded. Check the messages below, then press "
             "**Reload data** in the sidebar.")
    for message in data_messages:
        st.write("- " + message)
    st.stop()

# Validate inputs: every problem is shown and the user edits the sidebar.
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
grs = r["grs"]
context = (f"{r['model']} ({', '.join(factors)}) · {sample['start']:%Y-%m} to "
           f"{sample['end']:%Y-%m} · T={T}, N={N}, K={K}")
st.subheader(context)

# ------------------------------------------------------------------ hypothesis table
fm_g = r["fm"]["gamma_table"]
os_g = r["one_shot"]["gamma_table"]
t_alpha = r["ts"]["t_statistics"]["const"]
n_sig_alpha = int((t_alpha.abs() > 2).sum())

hyp = []
if grs["Status"] == "Computed":
    hyp.append({"Test": "GRS", "Null hypothesis (H₀)": "All 25 alphas are jointly zero "
                "(the model explains average returns)",
                "Statistic": f"F = {grs['GRS F-statistic']:.2f}", "p-value": grs["p-value"]})
for term in fm_g.index:
    if term == "const":
        text = "γ0 = 0: no return left over at zero factor exposure"
    else:
        text = f"γ_{term} = 0: exposure to {term} earns no premium"
    hyp.append({"Test": f"Fama-MacBeth {core.gamma_label(term)}", "Null hypothesis (H₀)": text,
                "Statistic": f"t = {fm_g.loc[term, 't-statistic']:.2f}",
                "p-value": fm_g.loc[term, "p-value"]})
hyp = pd.DataFrame(hyp)
hyp["Significant at 5%"] = hyp["p-value"] < 0.05
hyp["Decision"] = np.where(hyp["Significant at 5%"], "Reject H₀", "Fail to reject H₀")

main_tabs = st.tabs(["📊 Summary", "🔎 Data Breakdown", "⬇️ Download"])

# ================================================================== SUMMARY
with main_tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    if grs["Status"] == "Computed":
        c1.metric("GRS F (5% critical)", f"{grs['GRS F-statistic']:.2f}",
                  f"critical {grs['5% critical value']:.2f}", delta_color="off")
        c2.metric("GRS p-value", f"{grs['p-value']:.2e}")
    else:
        c1.metric("GRS", "Not computed")
        c2.write(grs["Status"])
    c3.metric("Mean |α| (%/month)", f"{r['mean_abs_alpha']:.3f}")
    c4.metric("Portfolios with |t(α)| > 2", f"{n_sig_alpha} of {N}")

    st.markdown("### Null hypotheses and decisions")
    st.caption("Reject H₀ when the p-value is below 0.05.")
    rows_html = "".join(
        f"<tr><td><b>{row['Test']}</b></td><td>{row['Null hypothesis (H₀)']}</td>"
        f"<td>{row['Statistic']}</td><td>{row['p-value']:.3g}</td>"
        f"<td>{verdict(row['Significant at 5%'])}</td></tr>"
        for _, row in hyp.iterrows())
    st.markdown(
        f"<table style='width:100%; border-collapse:collapse'>"
        f"<tr style='background:{LIGHT}; text-align:left'><th>Test</th><th>Null hypothesis (H₀)</th>"
        f"<th>Statistic</th><th>p-value</th><th>Decision at 5%</th></tr>{rows_html}</table>",
        unsafe_allow_html=True)

    # Plain-language takeaways.
    st.markdown("### What it means")
    lines = []
    if grs["Status"] == "Computed":
        if grs["Reject at 5%"]:
            lines.append(f"The **GRS test rejects** the model: the alphas are jointly too large "
                         f"to be chance (p = {grs['p-value']:.2e}).")
        else:
            lines.append(f"The **GRS test does not reject** the model (p = {grs['p-value']:.2f}). "
                         "This means there is not enough evidence against it, not that it is proven.")
    else:
        lines.append(f"The GRS test could not be computed: {grs['Status']}")
    lines.append(f"**{n_sig_alpha} of {N}** portfolios have an individual alpha with |t| > 2.")
    sig_premia = [core.gamma_label(t) for t in fm_g.index if t != "const" and fm_g.loc[t, "p-value"] < 0.05]
    lines.append("Significant Fama-MacBeth premiums: **" + ", ".join(sig_premia) + "**."
                 if sig_premia else "**No factor premium is significant** under Fama-MacBeth.")
    if fm_g.loc["const", "p-value"] < 0.05:
        lines.append(f"The intercept γ0 is significant ({fm_g.loc['const', 'Gamma (%/month)']:.2f}%/month), "
                     "so returns are left over that the factors do not explain.")
    for factor in factors:
        lines.append(f"{core.gamma_label(factor)} is {fm_g.loc[factor, 'Gamma (%/month)']:.3f}%/month "
                     f"versus a factor average of {r['factor_means'][factor]:.3f}%/month.")
    for line in lines:
        st.markdown("- " + line)

    st.markdown("### Charts")
    left, right = st.columns(2)

    # p-value chart: longer bars are more significant; past the line = significant.
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(hyp) + 1.5))
    logp = -np.log10(hyp["p-value"].clip(lower=1e-300))
    colors = [DARK if s else SAGE for s in hyp["Significant at 5%"]]
    ax.barh(hyp["Test"], logp, color=colors)
    ax.axvline(-np.log10(0.05), color=INK, linestyle="--", linewidth=1)
    ax.text(-np.log10(0.05), len(hyp) - 0.4, " p = 0.05", va="bottom", fontsize=9)
    for i, p in enumerate(hyp["p-value"]):
        ax.text(logp.iloc[i], i, f"  p={p:.2g}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="−log10(p-value)  (bars past the line are significant)",
           title="Which tests are significant?")
    ax.set_xlim(0, max(logp.max() * 1.35, 2))
    fig.tight_layout()
    left.pyplot(fig)

    # t(alpha) chart with ±2 lines.
    fig2, ax2 = plt.subplots(figsize=(7, 4.6))
    colors = [DARK if abs(v) > 2 else SAGE for v in t_alpha]
    ax2.bar(t_alpha.index, t_alpha.values, color=colors)
    for y in (2, -2):
        ax2.axhline(y, color=INK, linestyle="--", linewidth=1)
    ax2.axhline(0, color=INK, linewidth=0.8)
    ax2.tick_params(axis="x", labelrotation=90, labelsize=8)
    ax2.set(ylabel="t(alpha)", title="Alpha t-statistics (dark = |t| > 2)")
    fig2.tight_layout()
    right.pyplot(fig2)

    left2, right2 = st.columns(2)
    # One-shot vs Fama-MacBeth t-stats.
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    labels = [core.gamma_label(t) for t in fm_g.index]
    x = np.arange(len(labels))
    ax3.bar(x - 0.2, os_g["t-statistic"], 0.4, color=SAGE, label="One-shot")
    ax3.bar(x + 0.2, fm_g["t-statistic"], 0.4, color=DARK, label="Fama-MacBeth")
    for y in (2, -2):
        ax3.axhline(y, color=INK, linestyle="--", linewidth=1)
    ax3.axhline(0, color=INK, linewidth=0.8)
    ax3.set_xticks(x, labels)
    ax3.set(ylabel="t-statistic", title="Premium t-stats: one-shot vs Fama-MacBeth")
    ax3.legend()
    fig3.tight_layout()
    left2.pyplot(fig3)

    # Gamma vs factor mean.
    fig4, ax4 = plt.subplots(figsize=(7, 4))
    x = np.arange(len(factors))
    ax4.bar(x - 0.2, r["factor_means"][factors], 0.4, color=SAGE, label="Factor average")
    ax4.bar(x + 0.2, fm_g.loc[factors, "Gamma (%/month)"], 0.4, color=DARK, label="FM gamma")
    ax4.axhline(0, color=INK, linewidth=0.8)
    ax4.set_xticks(x, factors)
    ax4.set(ylabel="% per month", title="Estimated premium vs factor average")
    ax4.legend()
    fig4.tight_layout()
    right2.pyplot(fig4)

# ================================================================== DATA BREAKDOWN
with main_tabs[1]:
    st.caption("Cells with |t| > 2 are highlighted in dark green.")
    sub = st.tabs(["1 · Data", "2 · Descriptive stats", "3 · Time-series", "4 · Residuals & covariance",
                   "5 · GRS", "6 · Cross-section", "7 · Pricing errors", "8 · Checks"])

    with sub[0]:
        note("Monthly factors, RF and the 25 value-weighted size and book-to-market portfolios.",
             "Downloaded from the Ken French Data Library (3 tries, then the cached copy).",
             "Same inputs as the Data sheet in Part 1.")
        for message in data_messages:
            st.write("- " + message)
        st.dataframe(pd.DataFrame({
            "File": list(core.FILENAMES.values()),
            "Download time (UTC)": [core.download_date(n) for n in core.FILENAMES.values()],
        }), hide_index=True)
        st.write(f"Window **{sample['start']:%Y-%m} to {sample['end']:%Y-%m}**, **{T}** months, "
                 "no missing values.")
        with st.expander("Factors and RF in the window"):
            st.dataframe(sample["factors"].style.format("{:.2f}"))
        with st.expander("Excess returns (raw return minus that month's RF)"):
            st.dataframe(r["excess"].style.format("{:.3f}"))

    with sub[1]:
        note("Mean, standard deviation and Sharpe ratio, monthly and annualized.",
             "Mean × 12, SD × √12, Sharpe = mean / SD (portfolios use mean raw return − mean RF).",
             "Shows the spread in average returns the models must explain.")
        st.markdown("#### Table 1, Panel A: factors and RF")
        st.dataframe(fmt(r["factor_stats"]))
        st.markdown("#### Table 1, Panel B: mean monthly excess returns (%/month)")
        st.dataframe(fmt(r["mean_excess_grid"]).background_gradient(cmap="Greens"))
        with st.expander("All 25 portfolios"):
            st.dataframe(fmt(r["portfolio_stats"]))

    with sub[2]:
        note("One regression per portfolio of its excess return on the factors.",
             "Rᵉᵢₜ = αᵢ + Σ βᵢₖ fₖₜ + εᵢₜ; t = estimate / SE.",
             "If the model holds every alpha is zero; the loadings feed the cross-section.")
        st.markdown(f"#### Table 2: time-series regressions, {r['model']}")
        st.caption(f"Alpha in %/month · t-tests use {r['ts_df']} df · * 10%, ** 5%, *** 1%")
        st.dataframe(fmt(r["ts_table"]), height=920)
        a, b = st.columns(2)
        a.markdown("#### Alphas (%/month)")
        a.dataframe(fmt(r["alpha_grid"]))
        b.markdown("#### t(alpha)")
        b.dataframe(fmt(r["t_alpha_grid"], all_t=True))
        top = r["ts_table"]["t(α)"].abs().sort_values(ascending=False).index[:3]
        st.markdown("**Three largest |t(α)|:** " + "; ".join(
            f"{p}: α = {r['ts_table'].loc[p, 'Alpha (%/mo)']:.3f}%, t = {r['ts_table'].loc[p, 't(α)']:.2f}"
            for p in top))

    with sub[3]:
        note("Residual (E) matrix and the 25 × 25 residual covariance matrix.",
             "Σ = EᵀE / (T − K − 1); factor covariance Ω uses T − 1.",
             "GRS needs Σ to weigh the alphas by their noise and co-movement.")
        resid = r["ts"]["residuals"]
        st.write(f"E matrix: {resid.shape[0]} months × {resid.shape[1]} portfolios. "
                 f"Largest |residual mean| = {resid.mean().abs().max():.2e}, zero up to rounding "
                 "because each regression has an intercept.")
        with st.expander("E matrix"):
            st.dataframe(resid.style.format("{:.3f}"))
        if grs["Status"] == "Computed":
            st.markdown("#### Residual covariance Σ")
            cov = pd.DataFrame(grs["residual_cov"], index=resid.columns, columns=resid.columns)
            st.dataframe(cov.style.format("{:.2f}").background_gradient(cmap="Greens"))
            st.markdown("#### Factor covariance Ω")
            st.dataframe(pd.DataFrame(grs["factor_cov"], index=factors, columns=factors)
                         .style.format("{:.3f}"))

    with sub[4]:
        note("Joint test that all 25 alphas are zero.",
             "F = [(T−N−K)/N] · α′Σ⁻¹α / (1 + f̄′Ω⁻¹f̄) ~ F(N, T−N−K).",
             "25 separate t-tests cannot test all alphas at once, and the alphas are correlated.")
        st.markdown("**H₀:** all 25 alphas are jointly zero.")
        st.markdown("#### Table 3: GRS test")
        st.dataframe(fmt(r["grs_table"]), hide_index=True)
        if grs["Status"] == "Computed":
            st.markdown(f"Decision at 5%: {verdict(grs['Reject at 5%'])}", unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({
                "Piece": ["First term (T−N−K)/N", "Second numerator α′Σ⁻¹α",
                          "Second denominator 1 + f̄′Ω⁻¹f̄", "GRS F"],
                "Value": [grs["First term"], grs["Second numerator"],
                          grs["Second denominator"], grs["GRS F-statistic"]],
            }).style.format({"Value": "{:.4f}"}), hide_index=True)
            st.caption("Computed with np.linalg.solve rather than an explicit inverse, for accuracy.")
        else:
            st.warning(grs["Status"] + " The other tests still ran.")

    with sub[5]:
        note("Regress the 25 mean excess returns on the estimated loadings once (one-shot), "
             "and every month then average (Fama-MacBeth).",
             "R̄ᵢ = γ₀ + γ′βᵢ + uᵢ; FM SE = SD(γₜ)/√T.",
             "Tests whether each exposure is rewarded: γ₀ ≈ 0 and each γ ≈ its factor's average.")
        st.markdown("#### Table 4: cross-sectional tests")
        st.caption(f"One-shot df = {N - K - 1} · Fama-MacBeth df = {T - 1}")
        st.dataframe(fmt(r["cross_section"], 4), hide_index=True)
        st.write(f"Cross-sectional R² = **{r['one_shot']['r_squared']:.3f}**. Largest |FM − one-shot "
                 f"gamma| = {r['checks'].loc[2, 'Value']:.1e}, so only the standard errors differ.")
        st.markdown("#### Premium comparison (descriptive)")
        st.dataframe(fmt(r["premium_comparison"], 4))
        with st.expander("Monthly Fama-MacBeth gammas"):
            st.line_chart(r["fm"]["monthly_gammas"])
            st.dataframe(r["fm"]["monthly_gammas"].style.format("{:.3f}"))

    with sub[6]:
        note("Fitted mean excess return from the one-shot gammas, and actual minus fitted.",
             "R̂ᵢ = γ₀ + γ′βᵢ; eᵢ = R̄ᵢ − R̂ᵢ; mean |e|.",
             "Shows which portfolios the model misprices.")
        st.write(f"Mean absolute pricing error = **{r['mean_abs_pricing_error']:.4f}% per month**")
        st.dataframe(fmt(r["pricing_error_grid"]))
        pe = r["pricing_errors"]
        fig5, ax5 = plt.subplots(figsize=(7, 7))
        lo = min(pe["Actual (%/mo)"].min(), pe["Fitted (%/mo)"].min())
        hi = max(pe["Actual (%/mo)"].max(), pe["Fitted (%/mo)"].max())
        pad = max((hi - lo) * 0.1, 0.01)
        bounds = [lo - pad, hi + pad]
        ax5.scatter(pe["Actual (%/mo)"], pe["Fitted (%/mo)"], color=DARK, label="Portfolios")
        ax5.plot(bounds, bounds, "--", color=SAGE, label="Fitted = actual")
        for p in pe.index:
            ax5.annotate(p, (pe.loc[p, "Actual (%/mo)"], pe.loc[p, "Fitted (%/mo)"]),
                         xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax5.set(xlim=bounds, ylim=bounds, xlabel="Actual mean excess return (%/month)",
                ylabel="Fitted mean excess return (%/month)", title=f"Fitted vs actual, {r['model']}")
        ax5.set_aspect("equal")
        ax5.legend()
        chart_col, _ = st.columns([3, 2])
        chart_col.pyplot(fig5)

    with sub[7]:
        note("The six checks from the Part 1 Checks sheet.", "Pass if the gap is below 1e-8.",
             "Confirms the regressions, covariance and cross-section tie out.")
        checks = r["checks"].copy()
        checks["Value"] = [f"{v:.2e}" if v < 1 else f"{v:.0f}" for v in checks["Value"]]
        checks["Pass"] = checks["Pass"].map({True: "✅ Pass", False: "❌ Fail"})
        st.dataframe(checks, hide_index=True)
        if r["checks"]["Pass"].all():
            st.success("All checks passed.")
        else:
            st.error("At least one check failed.")

# ================================================================== DOWNLOAD
with main_tabs[2]:
    label = f"{'-'.join(factors)}_{sample['start']:%Y%m}-{sample['end']:%Y%m}"
    st.download_button("Download Excel results workbook", core.excel_bytes(r, factors, context),
                       file_name=f"FF_Tests_{label}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.write("One titled sheet per table, the same tables shown in the Data Breakdown.")
