"""Core data and test functions for the FIN 394 Project 2 Streamlit app.

Same calculations as the notebook; nothing here asks for input or stops the
program. Problems come back as messages so the app can show them and let the
user fix the inputs.
"""
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy.stats import f, t as student_t

DATA_DIR = Path(__file__).parent / "data"
BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILENAMES = {
    "factors": "F-F_Research_Data_Factors_CSV.zip",
    "portfolios": "25_Portfolios_5x5_CSV.zip",
    "momentum": "F-F_Momentum_Factor_CSV.zip",
}
VALID_FACTORS = ["RMRF", "SMB", "HML", "MOM"]
EXPECTED_PORTFOLIO_NAMES = (
    ["SMALL LoBM", "ME1 BM2", "ME1 BM3", "ME1 BM4", "SMALL HiBM"]
    + [f"ME{i} BM{j}" for i in range(2, 5) for j in range(1, 6)]
    + ["BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM"]
)
PORTFOLIO_LABELS = [f"ME{i} BM{j}" for i in range(1, 6) for j in range(1, 6)]


# ------------------------------------------------------------------ data
def validate_zip(contents):
    with zipfile.ZipFile(BytesIO(contents)) as archive:
        if not any(n.lower().endswith(".csv") for n in archive.namelist()):
            raise ValueError("ZIP contains no CSV.")
        if archive.testzip() is not None:
            raise ValueError("ZIP contains a damaged file.")


def download_or_cache(filename, attempts=3, use_network=True):
    """Returns (ok, message). Three attempts, then the validated cache."""
    DATA_DIR.mkdir(exist_ok=True)
    file_path = DATA_DIR / filename
    errors = []
    if use_network:
        for attempt in range(1, attempts + 1):
            try:
                response = requests.get(BASE_URL + filename, timeout=30)
                response.raise_for_status()
                validate_zip(response.content)
            except (requests.RequestException, zipfile.BadZipFile, ValueError) as error:
                errors.append(f"attempt {attempt}: {error}")
                if attempt < attempts:
                    time.sleep(attempt)
                continue
            file_path.write_bytes(response.content)
            (DATA_DIR / (filename + ".downloaded_at.txt")).write_text(
                datetime.now(timezone.utc).isoformat(), encoding="utf-8")
            return True, f"{filename}: downloaded."
    try:
        validate_zip(file_path.read_bytes())
        note = " after failed downloads" if errors else ""
        return True, f"{filename}: using cached copy{note}."
    except (OSError, zipfile.BadZipFile, ValueError) as error:
        return False, f"{filename}: no download and no usable cached copy ({error})."


def download_date(filename):
    path = DATA_DIR / (filename + ".downloaded_at.txt")
    return path.read_text(encoding="utf-8").strip() if path.exists() else "Not recorded"


def _read_csv_text(zip_name):
    with zipfile.ZipFile(DATA_DIR / zip_name) as archive:
        name = [n for n in archive.namelist() if n.lower().endswith(".csv")][0]
        with archive.open(name) as csv_file:
            return csv_file.read().decode("utf-8-sig")


def _find_line(lines, test, message):
    for i, line in enumerate(lines):
        if test(line):
            return i
    raise ValueError(message)


def _collect_monthly(lines, header_index, label):
    block = [lines[header_index]]
    for line in lines[header_index + 1:]:
        date_text = line.split(",")[0].strip()
        if len(date_text) == 6 and date_text.isdigit():
            block.append(line)
        else:
            break
    if len(block) == 1:
        raise ValueError(f"{label}: no monthly rows found under the header.")
    table = pd.read_csv(StringIO("\n".join(block)), index_col=0)
    table.columns = table.columns.str.strip()
    table.index = pd.to_datetime(table.index.astype(str).str.strip(), format="%Y%m")
    table.index.name = "Month"
    return table


def load_tables():
    """Parse the three files. Raises ValueError naming the check that failed."""
    lines = _read_csv_text(FILENAMES["factors"]).splitlines()
    i = _find_line(lines, lambda l: all(x in l for x in ["Mkt-RF", "SMB", "HML", "RF"]),
                   "Factors file: header with Mkt-RF, SMB, HML, RF not found.")
    factors = _collect_monthly(lines, i, "Factors").rename(columns={"Mkt-RF": "RMRF"})

    lines = _read_csv_text(FILENAMES["momentum"]).splitlines()
    i = _find_line(lines, lambda l: [x.strip().lower() for x in l.split(",")] == ["", "mom"],
                   "Momentum file: header ',Mom' not found.")
    momentum = _collect_monthly(lines, i, "Momentum")
    momentum.columns = ["MOM"]

    lines = _read_csv_text(FILENAMES["portfolios"]).splitlines()
    i = _find_line(lines, lambda l: l.strip() == "Average Value Weighted Returns -- Monthly",
                   "Portfolio file: monthly value-weighted table not found.")
    portfolios = _collect_monthly(lines, i + 1, "Portfolios")
    if list(portfolios.columns) != EXPECTED_PORTFOLIO_NAMES:
        raise ValueError("Portfolio file: the 25 portfolio names changed.")
    portfolios.columns = PORTFOLIO_LABELS

    all_factors = factors.join(momentum, how="outer").sort_index()
    return all_factors, portfolios


def missing_locations(frame):
    missing = frame.isna() | frame.isin([-99.99, -999])
    spots = missing.stack()
    return [f"{m:%Y-%m} {c}" for m, c in spots[spots].index]


def check_window(all_factors, portfolios, factors, start, end):
    """Returns (problems, warnings, sample) for the chosen window."""
    problems, warnings = [], []
    if not factors:
        return ["Choose at least one factor."], warnings, None
    required = all_factors[factors + ["RF"]]
    available = required.dropna().index.intersection(portfolios.index)
    a_start, a_end = available.min(), available.max()
    N, K = portfolios.shape[1], len(factors)

    if start > end:
        problems.append("Start month must be on or before the end month.")
    elif end < a_start or start > a_end:
        problems.append(f"No overlap with the available data ({a_start:%Y-%m} to {a_end:%Y-%m}).")
    if problems:
        return problems, warnings, None

    if start < a_start or end > a_end:
        start, end = max(start, a_start), min(end, a_end)
        warnings.append(f"Window clipped to the available data ({a_start:%Y-%m} to {a_end:%Y-%m}); "
                        f"running {start:%Y-%m} to {end:%Y-%m}.")

    months = pd.date_range(start, end, freq="MS")
    T = len(months)
    if T <= N + K + 1:
        problems.append(f"Sample too short: {T} months. GRS needs more than N + K + 1 = "
                        f"{N + K + 1}, so choose at least {N + K + 2} months.")
        return problems, warnings, None
    if T < 60:
        warnings.append(f"{T} months is under 60, so the tests have little power.")

    sample_factors = required.reindex(months)
    sample_portfolios = portfolios.reindex(months)
    gaps = missing_locations(sample_factors) + missing_locations(sample_portfolios)
    if gaps:
        shown = ", ".join(gaps[:10]) + (f" (+{len(gaps) - 10} more)" if len(gaps) > 10 else "")
        problems.append(f"Missing values in this window: {shown}. Months are never dropped "
                        "silently, so choose a window without them.")
        return problems, warnings, None

    return problems, warnings, {"factors": sample_factors, "portfolios": sample_portfolios,
                                "start": start, "end": end, "T": T, "N": N, "K": K}


# ------------------------------------------------------------------ labels
def model_name(factors):
    return {("RMRF",): "CAPM", ("RMRF", "SMB", "HML"): "FF3F",
            ("RMRF", "SMB", "HML", "MOM"): "Four-factor"}.get(tuple(factors), " + ".join(factors))


def loading_symbol(factor, factors):
    if factors == ["RMRF"]:
        return "β"
    return {"RMRF": "b", "SMB": "s", "HML": "h", "MOM": "m"}[factor]


def gamma_label(term):
    return "γ0 (intercept)" if term == "const" else f"γ_{term}"


def stars(p):
    if pd.isna(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def grid(values, label):
    table = pd.DataFrame(values.reindex(PORTFOLIO_LABELS).to_numpy().reshape(5, 5),
                         index=[f"ME{i}" for i in range(1, 6)],
                         columns=[f"BM{j}" for j in range(1, 6)])
    table.index.name = label
    return table


# ------------------------------------------------------------------ tests
def run_time_series(excess_returns, factor_returns):
    X = sm.add_constant(factor_returns, has_constant="add")
    out = {k: {} for k in ["coefficients", "standard_errors", "t_statistics", "r_squared", "residuals"]}
    for p in excess_returns.columns:
        fit = sm.OLS(excess_returns[p], X).fit()
        out["coefficients"][p] = fit.params
        out["standard_errors"][p] = fit.bse
        out["t_statistics"][p] = fit.tvalues
        out["r_squared"][p] = fit.rsquared
        out["residuals"][p] = fit.resid
    return {
        "expret": excess_returns.mean(),
        "coefficients": pd.DataFrame(out["coefficients"]).T,   # "const" = alpha
        "standard_errors": pd.DataFrame(out["standard_errors"]).T,
        "t_statistics": pd.DataFrame(out["t_statistics"]).T,
        "r_squared": pd.Series(out["r_squared"], name="R²"),
        "residuals": pd.DataFrame(out["residuals"]),
    }


def run_grs(alphas, residuals, factor_returns):
    T, N = residuals.shape
    K = factor_returns.shape[1]
    if T <= N + K + 1:
        return {"Status": f"Not computed: {T} months is not more than N + K + 1 = {N + K + 1}."}
    if not alphas.index.equals(residuals.columns):
        return {"Status": "Not computed: alpha order does not match residual order."}
    if not residuals.index.equals(factor_returns.index):
        return {"Status": "Not computed: residual months do not match factor months."}

    alpha, E, F = alphas.to_numpy(), residuals.to_numpy(), factor_returns.to_numpy()
    residual_cov = (E.T @ E) / (T - K - 1)
    factor_mean = F.mean(axis=0)
    Fd = F - factor_mean
    factor_cov = (Fd.T @ Fd) / (T - 1)
    if any(not np.isfinite(c) or c > 1e12 for c in [np.linalg.cond(residual_cov), np.linalg.cond(factor_cov)]):
        return {"Status": "Not computed: singular or ill-conditioned covariance matrix."}
    try:
        first = (T - N - K) / N
        num = alpha @ np.linalg.solve(residual_cov, alpha)
        den = 1 + factor_mean @ np.linalg.solve(factor_cov, factor_mean)
        F_stat = first * num / den
        df1, df2 = N, T - N - K
        crit, p = f.isf(0.05, df1, df2), f.sf(F_stat, df1, df2)
    except (np.linalg.LinAlgError, ValueError) as error:
        return {"Status": f"Not computed: {error}"}
    return {"Status": "Computed", "First term": first, "Second numerator": num,
            "Second denominator": den, "GRS F-statistic": F_stat, "Numerator df": df1,
            "Denominator df": df2, "5% critical value": crit, "p-value": p,
            "Reject at 5%": bool(p < 0.05),
            "residual_cov": residual_cov, "factor_cov": factor_cov, "factor_mean": factor_mean}


def run_one_shot(expret, loadings):
    fit = sm.OLS(expret.reindex(loadings.index), sm.add_constant(loadings, has_constant="add")).fit()
    table = pd.DataFrame({"Gamma (%/month)": fit.params, "SE (%/month)": fit.bse,
                          "t-statistic": fit.tvalues, "p-value": fit.pvalues})
    return {"gamma_table": table, "r_squared": fit.rsquared,
            "fitted_returns": fit.fittedvalues, "pricing_errors": fit.resid}


def run_fama_macbeth(excess_returns, loadings):
    returns = excess_returns.loc[:, loadings.index]
    X = sm.add_constant(loadings, has_constant="add")
    monthly = pd.DataFrame({m: sm.OLS(r, X).fit().params for m, r in returns.iterrows()}).T
    monthly.index.name = "Month"
    T = len(monthly)
    mean, se = monthly.mean(), monthly.std(ddof=1) / np.sqrt(T)
    tstat = mean / se.replace(0, np.nan)
    p = pd.Series(2 * student_t.sf(np.abs(tstat), df=T - 1), index=mean.index)
    table = pd.DataFrame({"Gamma (%/month)": mean, "SE (%/month)": se, "t-statistic": tstat, "p-value": p})
    return {"gamma_table": table, "monthly_gammas": monthly}


# ------------------------------------------------------------------ full run
def run_all(sample, factors):
    """Runs every step and returns the tables the app shows, Excel-style."""
    sf, sp = sample["factors"], sample["portfolios"]
    T, N, K = sample["T"], sample["N"], sample["K"]
    r = {"T": T, "N": N, "K": K, "model": model_name(factors)}

    # Step 1-2: excess returns and descriptive statistics (Table 1)
    excess = sp.sub(sf["RF"], axis=0)
    rf_mean = sf["RF"].mean()
    series = sf[factors + ["RF"]]
    fs = pd.DataFrame({"Mean (%/mo)": series.mean(), "SD (%/mo)": series.std(ddof=1)})
    fs["Sharpe (monthly)"] = fs["Mean (%/mo)"] / fs["SD (%/mo)"].replace(0, np.nan)
    fs.loc["RF", "Sharpe (monthly)"] = np.nan
    fs["Mean (%/yr)"] = fs["Mean (%/mo)"] * 12
    fs["SD (%/yr)"] = fs["SD (%/mo)"] * np.sqrt(12)
    fs.index.name = "Series"
    ps = pd.DataFrame({"Mean (%/mo)": sp.mean(), "SD (%/mo)": sp.std(ddof=1)})
    ps["Sharpe (monthly)"] = (ps["Mean (%/mo)"] - rf_mean) / ps["SD (%/mo)"].replace(0, np.nan)
    ps["Mean (%/yr)"] = ps["Mean (%/mo)"] * 12
    ps["SD (%/yr)"] = ps["SD (%/mo)"] * np.sqrt(12)
    ps["Sharpe (annual)"] = ps["Sharpe (monthly)"] * np.sqrt(12)
    ps.index.name = "Portfolio"
    r.update(excess=excess, factor_stats=fs, portfolio_stats=ps,
             mean_excess_grid=grid(excess.mean(), "Mean excess (%/mo)"))

    # Step 3: time-series regressions (Table 2)
    ts = run_time_series(excess, sf[factors])
    ts_df = T - K - 1
    table = pd.DataFrame(index=ts["coefficients"].index)
    for factor in factors:
        s = loading_symbol(factor, factors)
        table[f"{s} ({factor})"] = ts["coefficients"][factor]
        table[f"SE({s})"] = ts["standard_errors"][factor]
        table[f"t({s})"] = ts["t_statistics"][factor]
    table["Alpha (%/mo)"] = ts["coefficients"]["const"]
    table["SE(α)"] = ts["standard_errors"]["const"]
    table["t(α)"] = ts["t_statistics"]["const"]
    table["Sig."] = [stars(2 * student_t.sf(abs(v), df=ts_df)) for v in table["t(α)"]]
    table["R²"] = ts["r_squared"]
    table.index.name = "Portfolio"
    r.update(ts=ts, ts_df=ts_df, ts_table=table,
             alpha_grid=grid(ts["coefficients"]["const"], "Alpha (%/mo)"),
             t_alpha_grid=grid(ts["t_statistics"]["const"], "t(Alpha)"),
             mean_abs_alpha=ts["coefficients"]["const"].abs().mean())

    # Step 4-5: residual matrix, covariance and GRS (Table 3)
    grs = run_grs(ts["coefficients"]["const"], ts["residuals"], sf[factors])
    r["grs"] = grs
    if grs["Status"] == "Computed":
        r["grs_table"] = pd.DataFrame([{
            "Model": r["model"], "GRS F": grs["GRS F-statistic"], "Num. df": grs["Numerator df"],
            "Denom. df": grs["Denominator df"], "5% critical value": grs["5% critical value"],
            "p-value": grs["p-value"], "Mean |α| (%/mo)": r["mean_abs_alpha"],
            "Decision": "Reject" if grs["Reject at 5%"] else "Fail to reject"}])
    else:
        r["grs_table"] = pd.DataFrame([{"Model": r["model"], "Status": grs["Status"]}])

    # Step 6-7: one-shot and Fama-MacBeth (Table 4)
    loadings = ts["coefficients"][factors]
    one = run_one_shot(ts["expret"], loadings)
    fm = run_fama_macbeth(excess, loadings)
    means = sf[factors].mean()

    def rows(res, method):
        g = res["gamma_table"]
        return pd.DataFrame({
            "Method": method, "Parameter": [gamma_label(t) for t in g.index],
            "Estimate (%/mo)": g["Gamma (%/month)"].to_numpy(), "SE": g["SE (%/month)"].to_numpy(),
            "t": g["t-statistic"].to_numpy(), "Sig.": [stars(p) for p in g["p-value"]],
            "Factor mean (%/mo)": [np.nan if t == "const" else means[t] for t in g.index]})

    r.update(one_shot=one, fm=fm, factor_means=means,
             cross_section=pd.concat([rows(one, "One-shot"), rows(fm, "Fama-MacBeth")], ignore_index=True))
    prem = pd.DataFrame({"Factor mean (%/mo)": means,
                         "FM gamma (%/mo)": fm["gamma_table"].loc[factors, "Gamma (%/month)"]})
    prem["Gamma minus mean (%/mo)"] = prem["FM gamma (%/mo)"] - prem["Factor mean (%/mo)"]
    prem.index.name = "Factor"
    r["premium_comparison"] = prem

    # Step 8: pricing errors
    pe = pd.DataFrame({"Actual (%/mo)": ts["expret"], "Fitted (%/mo)": one["fitted_returns"],
                       "Pricing error (%/mo)": one["pricing_errors"]})
    pe["|Error| (%/mo)"] = pe["Pricing error (%/mo)"].abs()
    pe.index.name = "Portfolio"
    r.update(pricing_errors=pe, mean_abs_pricing_error=pe["|Error| (%/mo)"].mean(),
             pricing_error_grid=grid(pe["Pricing error (%/mo)"], "Pricing error (%/mo)"))

    # Step 9: checks (Part 1 Checks sheet)
    E = ts["residuals"].to_numpy()
    cov = (E.T @ E) / (T - K - 1)
    X = sm.add_constant(sf[factors], has_constant="add")
    fitted = X @ ts["coefficients"].T.to_numpy()
    r2_gap = max(abs(ts["r_squared"][p] - np.corrcoef(excess[p], fitted.iloc[:, i])[0, 1] ** 2)
                 for i, p in enumerate(excess.columns))
    gamma_gap = (fm["gamma_table"]["Gamma (%/month)"] - one["gamma_table"]["Gamma (%/month)"]).abs().max()
    crit_gap = (abs(grs["5% critical value"] - f.ppf(0.95, N, T - N - K))
                if grs["Status"] == "Computed" else np.nan)
    checks = pd.DataFrame([
        ["(i) Residuals average to zero (max |mean|)", ts["residuals"].mean().abs().max()],
        ["(ii) R² equals squared corr. of actual and fitted (max gap)", r2_gap],
        ["(iii) Average FM gamma equals one-shot gamma (max gap)", gamma_gap],
        ["(iv) Residual covariance symmetric (max gap)", np.abs(cov - cov.T).max()],
        ["(iv) Covariance diagonal equals SSR / (T-K-1) (max gap)",
         np.abs(np.diag(cov) - (E ** 2).sum(axis=0) / (T - K - 1)).max()],
        ["(v) GRS critical value matches F table (gap)", crit_gap],
    ], columns=["Check", "Value"])
    checks["Pass"] = checks["Value"].apply(lambda v: bool(v < 1e-8) if pd.notna(v) else False)
    ok = T == len(excess) and excess.index[0] == sample["start"] and excess.index[-1] == sample["end"]
    checks.loc[len(checks)] = [f"(vi) T = {T}, first {excess.index[0]:%Y-%m}, last {excess.index[-1]:%Y-%m}",
                               float(T), ok]
    r["checks"] = checks
    return r


def summary_text(r, factors):
    grs = r["grs"]
    if grs["Status"] != "Computed":
        s = "The GRS test could not be computed. "
    elif grs["Reject at 5%"]:
        s = "The GRS test rejects jointly zero alphas at 5%. "
    else:
        s = "The GRS test does not reject jointly zero alphas at 5%. "
    sig = [x for x in factors if r["fm"]["gamma_table"].loc[x, "p-value"] < 0.05]
    s += f"Mean absolute alpha is {r['mean_abs_alpha']:.3f}% per month. "
    s += ("Significant Fama-MacBeth premiums at 5%: " + ", ".join(sig) + ". ") if sig \
        else "No Fama-MacBeth premium is significant at 5%. "
    s += "All checks passed. " if r["checks"]["Pass"].all() else "At least one check failed. "
    return s + "Failure to reject a hypothesis does not establish that it is true."


def excel_bytes(r, factors, context):
    """One titled sheet per table, like the Part 1 workbook."""
    from openpyxl.styles import Font
    sections = [
        ("Factor Statistics", r["factor_stats"].reset_index(), "Table 1 Panel A."),
        ("Portfolio Statistics", r["portfolio_stats"].reset_index(), "Raw returns; Sharpe uses mean RF."),
        ("Mean Excess Grid", r["mean_excess_grid"].reset_index(), "Table 1 Panel B (%/mo)."),
        ("Time-Series Regressions", r["ts_table"].reset_index(), f"Table 2. t-tests use {r['ts_df']} df."),
        ("Alpha Grid", r["alpha_grid"].reset_index(), "Alphas (%/mo)."),
        ("t(Alpha) Grid", r["t_alpha_grid"].reset_index(), "t-statistics of alphas."),
        ("GRS Test", r["grs_table"], "Table 3. Residual cov. T-K-1; factor cov. T-1."),
        ("Cross-Section", r["cross_section"], "Table 4."),
        ("Monthly Gammas", r["fm"]["monthly_gammas"].rename(columns={"const": "γ0"}).reset_index(), "%/mo."),
        ("Premium Comparison", r["premium_comparison"].reset_index(), "Descriptive only."),
        ("Pricing Errors", r["pricing_errors"].reset_index(), "Actual minus one-shot fitted."),
        ("Checks", r["checks"], "Pass if gap below 1e-8."),
    ]
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"Summary": [context, summary_text(r, factors)]}).to_excel(
            writer, sheet_name="Summary", index=False)
        for title, table, note in sections:
            table.to_excel(writer, sheet_name=title, startrow=3, index=False)
            ws = writer.sheets[title]
            ws["A1"], ws["A2"], ws["A3"] = title, context, note
            ws["A1"].font = Font(bold=True, size=14)
            for cell in ws[4]:
                cell.font = Font(bold=True)
    return buffer.getvalue()
