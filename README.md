# FIN 394 Project 2: Streamlit app

Runs the CAPM / Fama-French tests step by step, in the same order as the Part 1 Excel workbook.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Choose factors and a start/end month in the sidebar. Bad inputs show a message and the results
update as soon as they are fixed; nothing stops the app.

## Files
- `ff_core.py`: download (3 tries, then cache), parsing with layout checks, window checks, and the
  test functions (time-series, GRS with T-K-1, one-shot, Fama-MacBeth, checks, Excel export).
- `app.py`: the interface. Tabs 1-9 follow the workbook: Data, Descriptive stats (Table 1),
  Time-series (Table 2), Residuals & covariance, GRS (Table 3), Cross-section (Table 4),
  Pricing errors & charts, Checks, Download.
- `data/`: cached ZIP files and their download dates (created on first run).
