# Gold Price Analytics — 25 Years of Price Behaviour, Modelled and Forecaster-Compared

**An end-to-end analytics project on 6,399 daily observations (2000–2026): data cleaning, feature engineering, model comparison, time-series forecasting, back-testing, and an interactive dashboard.**

Built as a portfolio piece for Data Analyst and Business Analyst roles — the emphasis is on **decision-relevant output and honest model evaluation**, not on a headline accuracy number.

---

## 1. Executive Summary

Gold is a hedge, a store of value, and a macro sentiment proxy at the same time, which makes it a useful test case for a full analytics pipeline: the data is long, mostly clean, and contains genuine regime changes (2008, 2011, 2013, 2020, 2024–2026).

**Business question:** how has gold behaved across 25 years, and how well can the near-term path be forecast from price history alone?

The project answers that in four stages:

1. **Clean and profile** — parse, validate, and summarise the series.
2. **Engineer time and price features** — calendar structure, returns, rolling statistics.
3. **Model and forecast** — compare a supervised price model against three classical forecasters.
4. **Back-test and report** — measure forecast error out of sample, then surface findings in a dashboard.

**Headline result:** gold rose from ~\$279 (2000) to ~\$3,400 (2026), roughly **+2,008%** total return, with the largest sustained advances in 2006–2011 and 2024–2026.

---

## 2. Key Impact & Metrics

| Metric | Value | Why it matters |
|---|---|---|
| Observations analysed | **6,399 daily records** | Enough history to span multiple regimes, not just one trend |
| Coverage | **2000 → 2026** | Includes 2008, 2011, 2013, 2020 and the 2024–2026 run |
| Total return | **≈ +2,008%** | Frames the long-run trend before any modelling |
| Best year | **2006 (+35.7%)** | Regime identification, not a single average |
| Worst year | **2013 (−15.4%)** | Downside is reported, not smoothed away |
| Forecasters compared | **3** (exponential smoothing, ARIMA, moving average) | A comparison, not a single fit |
| Out-of-sample evaluation | **Back-test on held-out tail** | The only number that speaks to forecast quality |
| Deliverable | **Interactive Streamlit dashboard** | Analysts can interrogate the series themselves |

### An honest note on the model score

The supervised price model reports **R² ≈ 0.9999** in-sample. That number is **not** evidence of forecasting skill: gold price is a smooth, strongly trending series, and a model that has seen the trend can reproduce it almost exactly.

It is reported here deliberately, alongside the out-of-sample back-test, because **the contrast between the two is the actual finding**: a near-perfect in-sample fit with markedly worse out-of-sample error demonstrates why a back-test is mandatory and why in-sample accuracy should never be presented to a business stakeholder as predictive performance. See [Limitations](#7-limitations-and-what-id-do-next).

---

## 3. Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Input
        A[data/GoldUSD.csv<br/>6,399 daily records<br/>Date · Open · High · Low · Close]
    end

    subgraph Validate["Clean & Validate"]
        B1[Parse DD-MM-YY dates<br/>→ datetime]
        B2[Type coercion<br/>null / duplicate audit]
        B3[Schema summary<br/>row count · range]
    end

    subgraph Features["Feature Engineering"]
        C1[Calendar<br/>Year · Month · Quarter]
        C2[Returns<br/>daily · rolling]
        C3[Rolling stats<br/>mean · volatility]
    end

    subgraph Model["Modelling"]
        D1[Supervised price model<br/>in-sample R² ≈ 0.9999]
        D2[Exp. smoothing]
        D3[ARIMA]
        D4[Moving average]
    end

    subgraph Evaluate["Back-test"]
        E1[Held-out tail<br/>forecast error]
        E2[Forecast comparison<br/>selected forecaster]
    end

    subgraph Output
        F1[results/*.png<br/>7 figures]
        F2[dashboard.py<br/>Streamlit]
        F3[sample_data/<br/>annual metrics]
    end

    A --> B1 --> B2 --> B3 --> C1
    B3 --> C2 --> C3
    C1 --> D1
    C3 --> D2 & D3 & D4
    D1 --> E1
    D2 --> E1
    D3 --> E1
    D4 --> E1
    E1 --> E2 --> F1 & F2 & F3
```

**Pipeline stages, in the order they run:**

| Stage | Script | Output |
|---|---|---|
| Analyse and model | `run_analysis.py` | `results/*.png`, `models/gold_price_model.pkl` |
| Forecast and back-test | `run_forecast.py` | `results/forecast_*.png`, comparison tables |
| Explore | `notebooks/01_exploratory_analysis.ipynb` | Narrative EDA |
| Present | `dashboard.py` | Interactive Streamlit app |

---

## 4. What the Analysis Found

**Structural, not anecdotal:**

| Observation | Evidence | Business reading |
|---|---|---|
| Long-run upward trend | \$279 → \$3,400 | Gold behaves as a long-horizon store of value |
| Volatility clusters | 2008, 2011, 2020 spikes | Risk is regime-dependent, not constant |
| Sharp drawdowns exist | 2013 −15.4%, 2015 −8.4% | Trend-following carries real drawdown risk |
| Returns are not normal | Fat tails in the distribution figure | Mean–variance assumptions understate tail risk |
| Forecasting is hard | Out-of-sample error ≫ in-sample error | Simple extrapolation is not a decision tool |

---

## 5. Repository Structure

```
gold-price-analysis/
├── data/
│   └── GoldUSD.csv                  # public daily gold prices, 2000-2026
├── sample_data/
│   └── gold_annual_metrics.csv      # 27-row aggregated output sample
├── src/
│   ├── data_processing.py           # load, clean, engineer features, summary stats
│   ├── visualization.py             # static and interactive chart builders
│   ├── model.py                     # feature prep, train, evaluate, save
│   └── forecasting.py               # exp. smoothing, ARIMA, moving average + back-test
├── notebooks/
│   └── 01_exploratory_analysis.ipynb  # narrative EDA
├── results/                          # 7 committed figures
├── models/                           # trained artefact (gitignored, regenerable)
├── run_analysis.py                   # full analysis pipeline
├── run_forecast.py                   # forecasting + back-test pipeline
├── dashboard.py                      # Streamlit dashboard
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Data flow in one concrete example

`data/GoldUSD.csv` (6,399 rows, daily) → `src/data_processing.py` (parse, clean, add Year/Month/Quarter/returns) → `src/model.py` / `src/forecasting.py` (fit, predict, score) → `results/*.png` + `dashboard.py` → `sample_data/gold_annual_metrics.csv` (27-row aggregated summary of the same flow).

### A note on the data

`data/GoldUSD.csv` is **public commodity price data** — no personal, customer, or business records. It is committed so the project runs out of the box. The trained model (44 MB) is deliberately **not** committed; it is regenerable with `run_analysis.py`, which is the correct treatment for a binary artefact.

---

## 6. Tech Stack

| Layer | Tools |
|---|---|
| Data manipulation | pandas, NumPy |
| Modelling | scikit-learn |
| Forecasting | Exponential smoothing, ARIMA, moving average (implemented in `src/forecasting.py`) |
| Visualisation | matplotlib, seaborn, Plotly |
| Dashboard | Streamlit |
| Notebooks | Jupyter |

---

## 7. Limitations and What I'd Do Next

Stated plainly, because a portfolio project that hides its limits is not a useful signal.

| Limitation | Why it matters | Next step |
|---|---|---|
| In-sample R² is not forecast skill | It rewards trend memorisation | Report only out-of-sample metrics to stakeholders |
| Price-only features | Ignores the macro drivers of gold | Add real yields, DXY, CPI, ETF flows as exogenous regressors |
| No probabilistic forecast | A point estimate hides uncertainty | Prediction intervals, or a quantile model |
| No walk-forward validation | A single split can be lucky | Rolling-origin evaluation across many windows |
| No transaction-cost model | Return figures overstate a tradable strategy | Add costs and slippage before any strategy claim |

---

## 8. Quickstart

```bash
git clone https://github.com/xaxxcfx/gold-price-analysis.git
cd gold-price-analysis

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
python run_analysis.py            # analysis + model + 6 figures
python run_forecast.py            # forecasting comparison + back-test
streamlit run dashboard.py        # interactive dashboard
```

Outputs are written to `results/`. The model artefact is written to `models/` and is gitignored.

---

## License

MIT
