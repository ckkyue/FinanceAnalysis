# MPF 策略技術筆記 — 動量傾斜 HRP × 代理回填

> 建立日期：2026-12-16\
> 對應程式：`Program/mpf_analysis.py`\
> 資料：`eMPF/fidelity_funds.md`、`eMPF/funds_cache_2026-12-16.pkl`、`Price data/parquet/`\
> 輸出：`eMPF/Figures/*.png`、`eMPF/Results/mpfs_comparison.csv`（未啟用）\
> 運行：`~/.venv/jupyter/bin/python Program/mpf_analysis.py`

---

## 0. 一句話概覽

把強積金（eMPF）五隻候選基金與市場代理（ETF / 指數）拉齊到同一條時間軸 → 用代理把基金成立前（pre-inception）的歷史回填 → 在「已回填的 4 隻模擬基金」上做 **HRP（Hierarchical Risk Parity）** 資產配置 → 再用 **波動調整動量**（12-1 momentum / 60 日波動）做指數傾斜（exponential tilt） → 用 **walk-forward**（每年再平衡）回測，並用「λ 敏感度 × 4 個再平衡月份」平均來選參數 → 用最近 5 年窗口輸出今日建議權重。

整條 pipeline 的資料流：

```
fidelity_funds.md  ──parse──▶ funds metadata (ISIN, type, FER)
                     │
                     ▼
       price provider (core.data) ──▶ 各基金 / 代理 / FX 的 OHLCV
                     │
      ┌──────────────┼───────────────────────────────┐
      ▼              ▼                               ▼
  基金原始 NAV    市場代理 (STOXX 600, SPY, AAXJ, ...)   合成代理 (Asia Mix, Stock-Bond Mix)
      │              │                               │
      └──────────────┴─────────── splice_fund_with_proxy (FER 調整 + 錨定) ──▶ 4 隻模擬基金
                                                                             │
                                                       ┌─────────────────────┴──────────────────┐
                                                       ▼                                        ▼
                                              compute_tilted_hrp_weights            run_walk_forward_backtest
                                              (HRP + momentum tilt)                 (annual rebalance, NAV)
                                                                                                 │
                                                                                   evaluate_lambda_robustness
                                                                                   (λ grid × rebalance months)
                                                                                                 │
                                                                                                 ▼
                                                                            今日建議權重（trailing 5Y）
```

---

## 1. 輸入與資料層

### 1.1 基金清單（`eMPF/fidelity_funds.md`）

Markdown 用 `### <名稱>` 分塊，每塊有 `ISIN:`、`Type:`、可選 `FER:`（%）與 `Comments:`。
`parse_markdown_funds()` 用 regex 逐塊解析成 dict：

- `isin`：基金 ISIN（例如 `HK0000936119`）
- `type`：`股票基金` / `混合資產基金`
- `fer`：管理費百分比，例如歐洲股票基金 `1.53465%`
- `notes`：`Rejected` 等人工備註（僅供參考）

本次分析實際用到的 5 隻基金（及其 FER，用於回填時扣費）：

| 基金 | ISIN | Type | FER (%) |
|---|---|---|---|
| 歐洲股票基金 | HK0000936119 | 股票基金 | 1.53465 |
| 美洲股票基金 | HK0000936085 | 股票基金 | 1.38237 |
| 亞太股票基金 | HK0000844248 | 股票基金 | 1.51720 |
| 環球股票基金 | HK0000844255 | 股票基金 | —（無 FER，不參與回填） |
| 核心累積基金 | HK0000844438 | 混合資產基金 | 0.79130 |

### 1.2 價格資料來源（OOP 重構層）

`Program/mpf_analysis.py` 已把舊 `helper_functions.get_df()` 換成 `core.data` 的 provider chain：

```
CachedPriceProvider(                 # 最外：DiskCache（Parquet + TTL 1 日）
    RateLimitedProvider(             # 中間：min_interval = 0.2s
        YFinanceProvider(...),       # 最內：yfinance download
        min_interval=0.2,
    ),
    DiskCache(),
)
```

- `build_price_provider()`（`core/data/factory.py`）建立上述鏈。
- `get_prices(ticker, start, end)`：先查 cache → miss 才落 rate limiter → Yahoo Finance。
- `YFinanceProvider` 以 `adj=False` 放出 `Adj Close` 欄；下游一律用 `price_col="Adj Close"`（找不到才 fallback 到 `"Close"`）。
- **日期**：`current_date = MarketClock("^GSPC").latest_trading_date()`（`core/data/calendar.py`）。規則：以市場本地時區判斷（NY 16:00 cutoff）、週六→週五、週日→週五、未收市→前一個交易日。取代舊 `modify_current_date()`。
- **基金 NAV 快取**：`eMPF/funds_cache_{valuation_date}.pkl`（`valuation_date = "2026-12-16"`）。存在就直接 `pickle.load`；否則解析 markdown 並用 provider 逐隻 ISIN 抓，再寫回 pickle。

### 1.3 市場代理（benchmark proxies）

| 變數 | Ticker | 用途 |
|---|---|---|
| `stoxx600_df` | `^STOXX` | 歐洲股票基金 benchmark |
| `exsa_df` | `EXSA.DE` | 歐洲股票基金回填代理（EUR 計價） |
| `sp500_df` | `^GSPC` | 美洲股票基金 benchmark |
| `spy_df` | `SPY` | 美洲股票基金回填代理（USD） |
| `msci_asia_df` | `AAXJ` | 亞太股票基金 benchmark + 回填代理 |
| `eurhkd_df` | `EURHKD=X` | 把 EUR 計價代理換算做 HKD |

**HKD 換算**（`stoxx600_eurhkd_df`、`exsa_eurhkd_df`）：

```python
fx = eurhkd_df["Adj Close"].copy()
stoxx600_eurhkd_df = stoxx600_df.copy()
stoxx600_eurhkd_df["Adj Close"] *= fx.reindex(stoxx600_df.index).ffill()
```

即 `P^{HKD}_t = P^{EUR}_t × FX_t`（EURHKD 為 1 EUR 兌 HKD）。原因是 MPF 基金以 HKD 計價，未對沖的歐股基金實際回報包含 EUR/HKD 匯率變動；benchmark 比較要用同一貨幣單位才公平。`reindex(...).ffill()` 處理兩地假期不對齊。

### 1.4 合成代理（synthetic proxies）

把一籃子 ETF 按權重合成一條「假基金」NAV（base = 100），代替不存在的指數：

```python
asia_weights = {"EWT": 0.25, "EWY": 0.25, "EWA": 0.20, "INDA": 0.20}   # 台 / 韓 / 澳 / 印
stock_bond_mix_weights = {"VT": 0.60, "BND": 0.35, "BIL": 0.05}        # 全球股 / 全球債 / 短債
```

---

## 2. 基礎量與風險指標

### 2.1 日回報、累積回報、回撤

對價格序列 $P_t$：

$$
r_t = \frac{P_t}{P_{t-1}} - 1
$$

累積回報（以首日為 1）：

$$
CR_t = \prod_{s \le t} (1 + r_s), \qquad CR_0 = 1
$$

（實現上 `pct_change()` 首格是 NaN，`fillna(0)` 後 `cumprod()`。）

回撤：令 $M_t = \max_{s \le t} CR_s$ 為 running peak，

$$
DD_t = \frac{CR_t - M_t}{M_t} \le 0, \qquad MDD = \min_t DD_t
$$

`_compute_window_risk_metrics()` 把 $MDD$ 乘 100 變成百分比。

### 2.2 CAGR

`calc_cagr(start_px, end_px, n_days)`：

$$
CAGR = \left(\frac{P_{end}}{P_{start}}\right)^{252/N} - 1
$$

$N$ = **交易日數**（`n_days`），年數 = $N/252$。價格或 $N$ 非正時回傳 `NaN`。

> ⚠️ **Convention 注意**：`summarize_backtest()` 的 docstring 寫「Uses calendar days for CAGR」，但實際係 `calc_cagr(nav.iloc[0], nav.iloc[-1], len(nav))` —— 即以 **252 交易日/年** 計年數。同一條 NAV 兩法差約 0.1pp（實測 EW 7.712% vs 曆日 7.816%）。讀數字時要知道用的是交易日 convention。

### 2.3 年化波動、Sharpe、Sortino、Calmar

$\mu = \text{mean}(r)$、$\sigma = \text{std}(r)$（樣本標準差，ddof=1）、$r_f = 3\%$（`RISK_FREE_RATE`），交易日數 252（`TRADING_DAYS`）：

$$
\sigma_{ann} = \sigma\sqrt{252}
$$

$$
\text{Sharpe} = \frac{252\mu - r_f}{\sigma\sqrt{252}} = \frac{\mu - r_f/252}{\sigma/\sqrt{252}}
$$

$$
\text{Sortino} = \frac{252\mu - r_f}{\sigma_-\sqrt{252}}, \qquad \sigma_- = \text{std}\big(\{r_t : r_t < 0\}\big)
$$

$$
\text{Calmar} = \frac{252\mu - r_f}{|MDD|}\qquad (MDD \text{ 用小數，即 } mdd\%/100)
$$

- Sortino 的「下行波動」以「負回報子集」的標準差計（不是 $\sqrt{\mathbb{E}[\min(r,0)^2]}$ 的定義）——是這份 code 的 convention。
- 若分母為 0 或 NaN（例如樣本太短），`calc_sharpe/calc_sortino/calc_calmar` 回傳 `NaN`。

### 2.4 波動調整動量（Volatility-Adjusted Momentum）

$$
m = \frac{P_{t-21}/P_{t-252} - 1}{\sigma_{60}},
\qquad
\sigma_{60} = \text{std}(r_{t-59}, \dots, r_t)
$$

- 分子 = 12-min-1 個月動量：由一年前（$t-252$）到一個月前（$t-21$）的漲幅（跳過最近一個月，避開短期反轉）。
- 分母 = 最近 60 個交易日的日回報標準差。
- 條件：`len(daily_rets) >= 252` 且 $P_{t-252} \ne 0$；否則 `NaN`。
- 這個量同時用於單資產表（`Vol-Adj Momentum` 欄）和 HRP 的 tilt signal。

### 2.5 單一資產指標表

`_compute_single_asset_metrics()` 回傳的欄位：

| 欄位 | 說明 |
|---|---|
| `Identifier`, `Type`, `Inception Date` | 來自 metadata / `df.index[0].date()` |
| `Vol-Adj Momentum` | §2.4 |
| `1/3/5/10/20 Year CAGR (%)` | 若 `len(df) >= 252×k` 才計，否則 `NaN` |
| `Max Period CAGR (%)` | 全歷史，$N = len(df)$ |
| `Max Period Annual Volatility (%)`, `Sharpe`, `Sortino`, `MDD (%)`, `Calmar` | 全歷史 |
| `5 Year Annual Volatility (%)`, `Sharpe`, `Sortino`, `MDD (%)`, `Calmar` | 最近 $252\times 5$ 日窗口 |
| `5 Year Peak Date` | 5 年最大回撤前的（最後一個）歷史高點 |
| `5 Year Recovery Date`, `5 Year Recovery Period (days)` | 回撤後首次回到該高點水平的日期；期間 = `(rec - peak).days` |

5 年窗口需要至少 `PERIOD_5Y = 1260` 行；不足則整組 5-Year 欄位設 `NaN`。

**5 年回撤恢復的實作**：

```python
mdd_date_5y = drawdowns_5y.idxmin()
peak_date_5y = df.index[(df.index <= mdd_date_5y) & (cum_ret == peak)][-1]
rec_dates = df.index[(df.index > mdd_date_5y) & (cum_ret >= cum_ret.loc[peak_date_5y])]
```

- 「peak」定義為回撤日期或之前的**最後**一個 `cum_ret == running max` 的日子（`[-1]`）。
- 恢復：trough 之後首次 `cum_ret >= peak 當日水平`。

`generate_performance_metrics(assets)` 把每個資產跑一次上述，砌成 DataFrame（一次分析實際輸出 32 行 × 23 欄，包含所有基金與代理）。

---

## 3. 合成代理（`build_synthetic_proxy`）

### 3.1 推導：每日再平衡的加權回報

給定權重 $w_i$（先正規化 $w_i = \tilde{w}_i / \sum_j \tilde{w}_j$，和為 1）。若每日收市把組合重置回固定權重 $w$，則**當日**組合回報

$$
r^{proxy}_t = \sum_{i} w_i\, r_{i,t}
$$

（因為是每日再平衡，沒有權重漂移項；買賣成本假設為 0。）NAV：

$$
V_t = 100 \prod_{s \le t} \left(1 + r^{proxy}_s\right), \qquad V_0 = 100
$$

### 3.2 對齊與實作

```python
price_map = {}
for ticker in weights.index:
    df = price_provider.get_prices(ticker, start=PRICE_HISTORY_START, end=current_date)
    price_map[ticker] = _extract_clean_price_series(df, price_col=price_col)

# Align on strictly common trading dates so daily rebalancing has all legs
prices = pd.DataFrame(price_map).sort_index().dropna()

daily_rets = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
daily_rets.iloc[0] = 0.0

portfolio_rets = daily_rets.dot(weights)                 # r_proxy = R @ w
synthetic_px = 100.0 * (1.0 + portfolio_rets).cumprod()
return pd.DataFrame({price_col: synthetic_px}, index=prices.index)
```

- **對齊**：`dropna()` 取所有成分股**共同**有交易日的交集 → 最短歷史那隻（例如 INDA 2012-02-03 成立）決定 proxy 起始日。這樣每日再平衡的每條腿都存在，沒有前向填充污染。
- `daily_rets.iloc[0] = 0.0`：首日沒有回報，設 0 令 `cumprod()` 由 1.0 起；`pct_change()` 首格 NaN 不影響其他行。
- `dot(weights)`：`DataFrame.dot(Series)` = 對每個日期計 $\sum_i w_i r_{i,t}$；**索引必須對齊**（columns 與 weights 的 index 要一致，否則 pandas 會 raise `ValueError: matrices are not aligned`）。

---

## 4. 成立前代理回填（`splice_fund_with_proxy`）

目的：基金只有成立後才有 NAV，但回測需要更早歷史 → 用市場代理回填成立前部分，並把費用（FER）扣入。

### 4.1 每日費用拖累的推導

年費 $f = FER(\%)/100$，按年 252 日攤分：

$$
f_d = \frac{f}{252}
$$

日回報由 $r$ 改為 $r' = r - f_d$（等價於把每日增減乘 $(1 - f_d)$，一階近似：$(1+r)(1-f_d) = 1 + r - f_d - r f_d \approx 1 + r - f_d$；誤差 $O(r f_d) \sim 10^{-5}$ 量級）。

曲線（起始 1.0）：

$$
S_t = \prod_{s \le t} (1 + r_s - f_d)
$$

### 4.2 錨定（避免 splice 跳價）

在 splice 日 $T$（基金第一個真實觀測日）為止，代理曲線值 $S_T^{last}$ 未必等於基金當日 NAV $P_T^{fund}$。縮放因子

$$
k = \frac{P^{fund}_T}{S_T^{last}}
$$

令合成部分 $P_s^{sim} = k\,S_s$（只保留 $s < T$ 的日期），再與真實基金序列 $P_s^{fund}$ ($s \ge T$) 接駁：

$$
P_s = \begin{cases} k S_s, & s < T \\ P_s^{fund}, & s \ge T \end{cases}
$$

回傳三欄：`Adj Close`、`Close`、`Is_Simulated`（True=代理回填、False=真實 NAV）。

### 4.3 實作

```python
fund_s = _extract_clean_price_series(fund_df, price_col=price_col)
proxy_s = _extract_clean_price_series(proxy_df, price_col=price_col)
splice_date = fund_s.index[0]

proxy_pre = proxy_s.loc[:splice_date]
if len(proxy_pre) < 2 or proxy_pre.index[0] >= splice_date:
    return pd.DataFrame({"Adj Close": fund_s, "Close": fund_s, "Is_Simulated": False})

daily_fee_drag = ((fer_pct or 0.0) / 100.0) / TRADING_DAYS
adj_rets = proxy_pre.pct_change(fill_method=None).dropna() - daily_fee_drag

init_pt = pd.Series([1.0], index=[proxy_pre.index[0]])
synth_curve = pd.concat([init_pt, (1.0 + adj_rets).cumprod()])

scale_factor = fund_s.iloc[0] / synth_curve.iloc[-1]
synth_pre = (synth_curve * scale_factor).loc[lambda s: s.index < splice_date]

combined_s = pd.concat([synth_pre, fund_s])
is_sim = pd.Series([True] * len(synth_pre) + [False] * len(fund_s), index=combined_s.index)
```

- `proxy_pre = proxy_s.loc[:splice_date]`：取到 splice 日（含）令 `pct_change` 有完整最後一步；之後 `.loc[lambda s: s.index < splice_date]` 只留嚴格早於 $T$ 的日期 → 不會與真實第一日重複。
- 若 proxy 在 $T$ 之前沒有足夠歷史（`< 2` 行或首日不早於 $T$）→ 原樣返回真實基金序列（無回填）。

實際 splice 組合：

| 模擬基金 | 真實基金 | 回填代理 | FER 拖累 |
|---|---|---|---|
| EUR Equity Fund (Sim) | 歐洲股票基金 | `exsa_eurhkd_df`（EXSA × EURHKD） | 1.53465% |
| US Equity Fund (Sim) | 美洲股票基金 | `spy_df` | 1.38237% |
| Asia Equity Fund (Sim) | 亞太股票基金 | `msci_asia_df` (AAXJ) | 1.51720% |
| Core Acc Fund (Sim) | 核心累積基金 | `stock_bond_mix_df`（VT/BND/BIL 合成） | 0.79130% |

> Note：`funds["歐洲股票基金"]["fer"]` 等從 markdown 的 `FER:` 欄讀出；`環球股票基金` 無 FER 欄（`None`），所以 `fer_pct or 0.0` → 0。

---

## 5. 非同步市場的回報與相關性

UCITS 基金 / 美股 / 歐股 / 亞洲 ETF 的收市時間不同（時區 lead-lag），用同日 1-day return 計相關性會被低估。`_get_aligned_returns()` 提供三種模式：

| `return_mode` | 定義 | 用途 |
|---|---|---|
| `"daily"` | $r_t = P_t/P_{t-1}-1$ | 基準 |
| `"2day_smoothed"` | $r^{(2)}_t = P_t/P_{t-2}-1$（重疊 2 日） | HRP 預設、資產相關矩陣預設 |
| `"weekly"` | `resample("W-FRI").last().ffill(limit=1)` 後 `pct_change()`，週五→週五 | 跨時區長期相關性、correlation stability |

共同前置：`prices.ffill(limit=ffill_limit)`（預設 5 日；填補短假期），`replace([inf, -inf], nan)`。

相關性 = Pearson，`min_periods=30`（每對資產最少 30 個共同觀測；不足 → NaN）：

```python
corr = rets.corr(method=corr_method, min_periods=min_periods)
```

`analyze_corr_stability()` 對 3Y / 5Y / 10Y / Max Overlap 四個 lookback 各計一次相關矩陣，並印出與 Max Overlap 的漂移指標：

- **Frobenius 距離**：$\|\Delta\|_F = \sqrt{\sum_{i,j} \Delta_{ij}^2}$，$\Delta = C^{lookback} - C^{max}$（NaN 以 0 計）
- **Mean Abs Shift**：非對角元素 $|\Delta_{ij}|$ 的平均
- **Max Pairwise Shift**：非對角最大 $|\Delta_{ij}|$

`slice_dfs_by_lookback()` 先把全部資產切到共同區間 $[start_{cutoff}, common\_end]$，`start_cutoff = common_end - DateOffset(years=k)`（若早於共同起點則以共同起點為準並印 warning）。

實際輸出（weekly returns，4 隻模擬基金）：

```
3 Years  | Frobenius Dist: 0.5490 | Mean Abs Shift: 0.1411 | Max Pairwise Shift: 0.2295
5 Years  | Frobenius Dist: 0.4573 | Mean Abs Shift: 0.1183 | Max Pairwise Shift: 0.1787
10 Years | Frobenius Dist: 0.2286 | Mean Abs Shift: 0.0572 | Max Pairwise Shift: 0.0982
```

---

## 6. HRP（Hierarchical Risk Parity）權重

`compute_tilted_hrp_weights(prices_window, lam, ...)`。核心步驟（López de Prado 的三步）：

### 6.1 相關性 → 距離

$$
d_{ij} = \sqrt{\tfrac{1}{2}(1 - C_{ij})}
$$

**推導**：把每條資產回報序列 $r_i$ 中心化標準化為單位向量 $u_i$（$u_i \cdot u_i = 1$），則 $C_{ij} = u_i \cdot u_j$。

$$
\|u_i - u_j\|^2 = \|u_i\|^2 + \|u_j\|^2 - 2\,u_i \cdot u_j = 2(1 - C_{ij})
\implies d_{ij} = \frac{1}{2}\|u_i - u_j\| = \sqrt{0.5(1 - C_{ij})}
$$

$d \in [0, 1]$ 且滿足度量條件，可用於 clustering。

實作：

```python
dist_mat = np.sqrt(np.clip(0.5 * (1.0 - corr.to_numpy(dtype=float)), 0.0, 1.0))
dist_mat = 0.5 * (dist_mat + dist_mat.T)
np.fill_diagonal(dist_mat, 0.0)
link = linkage(squareform(dist_mat, checks=True), method=linkage_method)   # default "ward"
```

### 6.2 層次聚類 + 準對角化

- **Ward linkage**：每次合併令「組內平方和（方差）」增量最小的兩個 cluster，得 dendrogram `link`。
- **Quasi-diagonalization**：`leaves_list(link)` 給出 leaf 次序，把相關矩陣的相似資產排在一起（block-diagonal 化）：

```python
sorted_names = corr.index[leaves_list(link)].tolist()
```

### 6.3 遞迴二分（recursive bisection）

先定初始權重 $w_i = 1$，對 cluster 序列（由整個 universe 開始）遞迴：

1. 把 cluster 按 quasi-diag 順序切成兩半：`mid = len(cluster) // 2` → $L$（前段）、$R$（後段）。
2. 用 **IVP（inverse-variance portfolio）** 計各半分 variance：

$$
\tilde{w}^{IVP}_i \propto \frac{1}{\Sigma_{ii}}
\qquad
V(C) = \tilde{w}^{IVP\top} \Sigma_{CC}\, \tilde{w}^{IVP}
$$

   `_get_cluster_var(cov, cluster_items)` 計的正是 $V(C)$。

3. 分配係數：

$$
\alpha = 1 - \frac{V(L)}{V(L) + V(R)} \quad\Longrightarrow\quad w_L \leftarrow \alpha w_L,\quad w_R \leftarrow (1-\alpha) w_R
$$

   （$V(L)+V(R)=0$ 時取 $\alpha=0.5$。）

4. 重複直至每個 cluster 只剩一個資產。

**IVP 的推導**：在 cluster 的協方差矩陣 $\Sigma$ 下最小化組合方差

$$
\min_w w^\top \Sigma w \quad \text{s.t.} \quad \mathbf{1}^\top w = 1
$$

Lagrangian $\mathcal{L} = w^\top\Sigma w - \lambda(\mathbf{1}^\top w - 1)$，一階條件 $2\Sigma w = \lambda\mathbf{1}$ → $w^\star \propto \Sigma^{-1}\mathbf{1}$（全局最小方差組合）。實作採近似 $w_i \propto 1/\Sigma_{ii}$（忽略 cluster 內相關性；「naive risk parity / inverse variance」），再用完整 $\Sigma$ 計回實際 variance $V(C)$。

`w_hrp` 最終乘上所有路徑上的 $\alpha$ 因子，再 `reindex(prices_window.columns)` 對齊輸出順序。單一資產時直接 return 1.0（權重 1）。

> 若相關矩陣有 NaN（重疊不足；`min_periods=30` 門檻），`compute_tilted_hrp_weights` 會 raise `ValueError("Correlation matrix contains NaNs...")`。

---

## 7. 動量傾斜（exponential tilt）

`lam = 0.0` 時 `compute_tilted_hrp_weights` 直接回傳純 HRP 權重。`lam > 0` 時：

### 7.1 信號與 z-score

在 $t$ 日換倉時用**截至 $t$** 的估計窗口（5 年，見 §8）計 signal：

- `tilt_metric = "vol_adj_momentum"`（預設）：$m_i = \frac{P_{i,t-21}/P_{i,t-252}-1}{\sigma_{i,60}}$（§2.4）
- `tilt_metric = "sortino_252"`：$m_i = \text{Sortino}\big(r_i^{last\,252}\big)$（code 內提供但預設未用）

橫截面標準化：

$$
z_i = \frac{m_i - \bar{m}}{s_m}, \qquad s_m = \text{std}(m, ddof=1)
$$

`clip(-z_clip, z_clip)`（`z_clip=np.inf` 預設即不設界）後 `fillna(0.0)`。若 $s_m = 0$ 或 NaN → 全部 $z_i = 0$。窗口日回報不足 252 日 → 不 tilt（回傳純 HRP）。

### 7.2 傾斜公式

$$
w_i^{tilt} = \frac{w_i^{HRP}\, e^{\lambda z_i}}{\sum_j w_j^{HRP}\, e^{\lambda z_j}}
$$

**推導／解讀**：

1. 兩資產權重比：$\log\frac{w_i^{tilt}}{w_j^{tilt}} = \log\frac{w_i^{HRP}}{w_j^{HRP}} + \lambda(z_i - z_j)$ —— 動量 z 差 1 的資產，權重比乘 $e^\lambda$（$\lambda=0.8$ → 2.23×）；$\lambda=0$ 還原 HRP。
2. 指數確保權重恆正，正規化後仍在 simplex 上（$\sum w_i = 1$）。
3. 亦等於「指數族 / KL 投影」：$\min_{p} KL(p \,\|\, w^{HRP})$ s.t. $\sum_i p_i = 1,\ \sum_i p_i z_i = \theta$ 的解就是 $p_i \propto w_i^{HRP} e^{\lambda z_i}$ —— 即以最小 KL 失真把組合的平均動量 z 推向 $\theta$。

---

## 8. Walk-forward 回測（`run_walk_forward_backtest`）

### 8.1 時間安排

```
prices 由 T_start 開始（4 隻模擬基金共同日期：2008-08-15 → 2026-12-14，4688 交易日）
  ├─ warmup：頭 3 年（warmup_years=3）不交易，只用來估權重
  ├─ 第 4 年起，每年 rebalance_month(1/4/7/10) 的第一個交易日收市換倉
  │      → 用 [d − 5y, d] 的價格窗計 HRP(+tilt) 目標權重（hrp_lookback_years=5）
  │      → 新權重由 d+1 交易日起生效
  └─ NAV 由 t0（第一個換倉日）以 1.0 起計，逐日複合至最後一日
```

- `min_start = prices.index[0] + DateOffset(years=warmup_years)`；`valid_dates = index >= min_start`。
- 換倉日：對 `valid_dates` 每個年份取該月的第一個交易日。
- 少於 2 個換倉日 → raise `ValueError("Insufficient history...")`。
- 若 `hrp_lookback_years=None` → 用 expanding window（`prices.loc[:as_of_date]`）。

### 8.2 逐日 NAV 與權重漂移

$t$ 日收市前持有權重 $w_{i,t-1}$，$t$ 日資產回報 $r_{i,t}$：

$$
NAV_t = NAV_{t-1} \left(1 + \sum_i w_{i,t-1} r_{i,t}\right)
$$

收市後（未換倉）權重隨價格漂移成：

$$
w_{i,t}^{drift} = \frac{w_{i,t-1}(1 + r_{i,t})}{\sum_j w_{j,t-1}(1 + r_{j,t})}
$$

（給資產價值 $V_i$ 增長 $(1+r_i)$，組合價值同比例 → 佔比是上式。）

```python
for d in daily_rets.index[daily_rets.index > t0]:
    day_r = daily_rets.loc[d]
    nav *= 1.0 + float((current_weights * day_r).sum())
    nav_records.append((d, nav))

    drifted = current_weights * (1.0 + day_r)
    current_weights = drifted / drifted.sum()

    if d in rebalance_set:
        new_weights = _get_target_weights(d)
        turnovers.append(0.5 * float(np.abs(new_weights - current_weights).sum()))
        current_weights = new_weights
        weight_history.append((d, current_weights.copy()))
```

### 8.3 換手率（turnover）

每次換倉的單邊換手率：

$$
TO = \tfrac{1}{2}\sum_i \left|w_i^{new} - w_i^{drift}\right|
$$

**為何有 ½**：$\sum_i |\Delta w_i|$ 同時計入買入同賣出（總交易權重 = 2×單邊），除以 2 得單邊（one-way）換手率。

輸出 `avg_annual_turnover_pct = mean(turnovers) × 100`（每年一次換倉，所以平均值即年化）。

### 8.4 NAV 摘要（`summarize_backtest`）

輸入 NAV series（DatetimeIndex）、avg turnover：

- `rets = nav.pct_change(fill_method=None).dropna()`
- `CAGR (%) = calc_cagr(nav.iloc[0], nav.iloc[-1], len(nav))`（252 交易日 convention；見 §2.2 的 ⚠️）
- `Ann Vol (%) = rets.std()*√252*100`
- `Sharpe/Sortino/Calmar` 用 §2.3 的函數
- `MDD (%) = ((nav - nav.cummax()) / nav.cummax()).min() * 100`
- 回傳 `pd.Series`（round 2–3 位）

> ⚠️ `nav[0]` 在 pandas 3.0 會 raise `KeyError: 0`（整數索引現在當 label）。正確寫法：`nav.iloc[0]` / `nav.iloc[-1]`。

---

## 9. 穩健性與 λ 敏感度（`evaluate_lambda_robustness`）

- **λ grid**：`DEFAULT_LAMBDAS = 0.0, 0.1, ..., 2.0`（21 個，`np.round(np.arange(0.0, 2.1, 0.1), 2)`）
- **再平衡月份**：`DEFAULT_REBALANCE_MONTHS = (1, 4, 7, 10)`（Jan/Apr/Jul/Oct）→ 4 條 schedule
- 對每個 month、每個策略/λ，跑一次 `run_walk_forward_backtest`：

  ```
  for month in months:
      EW   → summarize_backtest → all_runs.append({... "Model": "Equal Weight", "Lambda": nan, "Rebal_Month": month})
      for lam in lambda_grid:
          HRP(lam) → summarize_backtest → all_runs.append({... "Model": "Pure HRP" if lam==0 else f"HRP (λ={lam:g})", ...})
  ```

- `full_df = pd.DataFrame(all_runs)`：每次 run 一行（4 months × 22 models = 88 行）
- `avg_summary = full_df.groupby("Model", sort=False).mean(numeric_only=True).drop(columns=["Rebal_Month"]).round(3)`
  → 對 4 個再平衡月份**平均**，減少「換倉月份運氣」；`Lambda` 欄是該 model 的 λ 值（平均不變）。
- 繪圖（雙 y 軸）：左軸 `Sortino` 及 `Sharpe` vs λ；右軸 `Avg Annual Turnover (%)` vs λ（紅虛線）；標題「Method 1 Sensitivity Sweep (Averaged Across N Annual Schedules)」。
- 注意：`avg_summary` 的 `CAGR (%)` 是 `calc_cagr`（交易日）convention。

實際輸出（節錄，4 months 平均）：

| Model | CAGR (%) | Ann Vol (%) | Sharpe | Sortino | MDD (%) | Calmar | Avg Turnover (%) |
|---|---|---|---|---|---|---|---|
| Equal Weight | 7.658 | 12.260 | 0.419 | 0.520 | -29.685 | 0.173 | 2.432 |
| Pure HRP (λ=0) | 7.398 | 10.772 | 0.438 | 0.540 | -25.918 | 0.182 | 3.020 |
| HRP (λ=0.5) | 7.460 | 10.593 | 0.450 | 0.558 | -24.780 | 0.193 | 13.810 |
| HRP (λ=0.8) | 7.538 | 10.660 | 0.454 | 0.568 | -24.590 | 0.198 | 20.838 |
| HRP (λ=1.0) | 7.598 | 10.748 | 0.457 | 0.572 | -24.610 | 0.201 | 25.080 |
| HRP (λ=1.5) | 7.742 | 11.073 | 0.461 | 0.581 | -24.790 | 0.208 | 34.082 |
| HRP (λ=2.0) | 7.877 | 11.430 | 0.463 | 0.584 | -25.040 | 0.215 | 40.895 |

**讀法**：

- 比起 Equal Weight，Pure HRP 波動低 ~1.5pp、MDD 淺 ~3.8pp（0.520 → 0.540 Sortino）。
- 對 λ：Sharpe / Sortino 隨 λ 上升但**邊際遞減**（λ=0→0.8：Sharpe +0.016；λ=0.8→2.0：+0.009，換手率卻由 20.8% 升到 40.9%）。
- 因此 `chosen_lam = 0.8` 係「Sharpe/Sortino 貼近平台、換手率未失控」的折衷（code 最後直接寫死 `chosen_lam = 0.8`；背景是這張表的 kink）。

---

## 10. 今日建議權重（trailing 5Y）

```python
chosen_lam = 0.8
prices = prepare_aligned_prices(selected_sim_funds)

latest_window = prices.loc[prices.index >= (prices.index[-1] - pd.DateOffset(years=5))]
w_std_now = compute_tilted_hrp_weights(latest_window, lam=0.0) * 100
w_tilt_now = compute_tilted_hrp_weights(latest_window, lam=chosen_lam) * 100
```

- `prices`：4 隻模擬基金在共同交易日的對齊價格（`prepare_aligned_prices`：`pd.DataFrame(series_map).sort_index().ffill(limit=5).dropna()`）。
- `latest_window`：最新日期往前推 5 年（`DateOffset(years=5)`）。
- 兩欄輸出（%）：

| 資產 | Standard HRP (%) | Tilted HRP (λ=0.8) (%) |
|---|---|---|
| EUR Equity Fund (Sim) | 19.10 | 31.82 |
| US Equity Fund (Sim) | 15.35 | 5.45 |
| Asia Equity Fund (Sim) | 15.50 | 29.92 |
| Core Acc Fund (Sim) | 50.05 | 32.81 |

（λ=0.8 下，過去一年弱的美股被大幅削權；亞洲/歐洲被加權；核心累積基金由 50% 降至 33%。）

---

## 11. 數值參數總表（`Program/mpf_analysis.py` 的 module constants）

| 參數 | 值 | 用於 |
|---|---|---|
| `RISK_FREE_RATE` | 0.03 | Sharpe / Sortino / Calmar |
| `TRADING_DAYS` | 252 | 年化、CAGR、FER 每日攤分 |
| `PERIOD_5Y` | 1260 | 5 年窗口門檻（metrics、5-Year block） |
| `CAGR_PERIODS` | 1/3/5/10/20 年（252×k） | 標準 look-back CAGR |
| `PRICE_HISTORY_START` | `"1986-01-01"` | 傳入 provider（實際 40 年 rolling lookback） |
| `VALUATION_DATE` | `"2026-12-16"` | funds pickle cache 的日期 |
| `DEFAULT_STABILITY_LOOKBACKS` | 3Y / 5Y / 10Y / Max Overlap | correlation stability |
| `DEFAULT_LAMBDAS` | 0.0→2.0, step 0.1 | λ 敏感度網格 |
| `DEFAULT_REBALANCE_MONTHS` | (1, 4, 7, 10) | 年均換倉月份 |
| `warmup_years` | 3 | 回測暖身期 |
| `hrp_lookback_years` | 5 | HRP 估計窗（trailing） |
| `return_mode`（HRP/回測預設） | `"2day_smoothed"` | 收益對齊 |
| `linkage_method` | `"ward"` | 聚類 |
| `min_periods` | 30 | 相關性最少觀測 |
| `ffill_limit` | 5 | 假期 gap 填補上限 |
| `z_clip` | `np.inf`（不設界） | z-score 截尾 |
| `fer_pct` | 每隻基金 FER（§1.1） | 回填 fee drag |
| `chosen_lam` | 0.8 | 今日建議權重 tilt |
| `valuation_date`（fund cache） | 2026-12-16 | pickle |

---

## 12. 模型假設與限制

1. **代理假設**：用 ETF / 指數代理回填基金成立前歷史 —— 假設 tracking error ≈ 0；已扣 FER 作費用，但無 model 稅、認購費、行政費、bid-ask、交易成本。
2. **FER 拖累**：每日線性扣減 $FER/252$（一階近似），複合誤差可忽略；實際 MPF 費用可能按月計。
3. **換手率**：只計 one-way、假設按換倉日權重差異 ∝ 交易額，無成本；`Avg Annual Turnover (%)` 顯示 λ 的實際成本（λ=0.8 → 20.8%/年）。
4. **無前視（no lookahead）**：換倉日 d 用截至 d（收市）的 5 年窗計權重，新權重由 d+1 起生效；warmup 3 年。但**選代理的選擇**（用 EXSA / SPY / AAXJ / stock-bond mix 對應某基金）是事後判斷；4 隻模擬基金樣本只有 1 個共同起點（2008-08：AAXJ、EXSA ETF 才有數據）→ 實際 OOS 期約 12 年。
5. **λ 的選擇**：`chosen_lam=0.8` 是**同一樣本內**平均指標的 kink（不是獨立 holdout 驗證）。4 個再平衡月份平均只能減少時點運氣，不是 time-series CV。
6. **平均相關性估計**：`2day_smoothed` 重疊窗口會引入自相關（樣本有效自由度較少）；`weekly` 作 cross-check；`min_periods=30`。
7. **HRP 的限制**：只用協方差（不用預期回報），4 個資產令 dendrogram 只有 4 leaves，遞迴二分很粗（2+2 之後逐個）；IVP 忽略組內相關性只是近似（但 variance 用完整 $\Sigma$ 計）。
8. **CAGR convention**：`summarize_backtest` docstring 寫 calendar days，但實際用 `calc_cagr`（252 交易日/年）。
9. **交易日曆**：所有 price data 用 `_extract_clean_price_series` 去掉 tz/time、normalize date；跨市場用 `ffill(limit=5).dropna()` 對齊（回測），`ffill(limit=5)`（相關性）。
10. **資料細節**：`get_prices` 的 provider 用 40 年 rolling lookback（`YFinanceProvider` 沒有向 yfinance 傳 `period="max"`），所以 `^GSPC` 的歷史由 1986 開始（不是 1928）；其餘資產全歷史。基金 NAV 來自 `funds_cache_*.pkl`（固定 2026-12-16）；`Adj Close` 為首選價格欄。
11. **幣種**：`EXSA` 及 `^STOXX` 原為 EUR，benchmark 比較版乘了 EURHKD；`AAXJ`/`SPY` 為 USD 計價但 yfinance 回報已以 USD，基金 NAV 為 HKD —— 只有 EUR 做了匯率換算（`EURHKD=X`），USD/HKD 匯率未處理（回測只作用在基金本身的 NAV 上，無匯率問題；benchmark 比較才受影響）。

---

## 13. 程式對照表（`Program/mpf_analysis.py`）

| Section | Function / 內容 | 作用 |
|---|---|---|
| 0 | bootstrap | `ROOT = Path(__file__).resolve().parent.parent`；`os.chdir(ROOT)` |
| 1 | imports | stdlib + numpy/pandas/matplotlib/seaborn/scipy/tqdm；`core.data`（MarketClock、build_price_provider、PriceProvider） |
| 2 | constants + type aliases | 見 §11；`_FUND_BLOCK_SPLIT`、`_FIELD_PATTERNS` |
| 3 | `parse_markdown_funds` | `fidelity_funds.md` → `{name: {isin,type,fer,notes}}` |
| 4 | `calc_cagr/sharpe/sortino/calmar/vol_adj_momentum` | §2 |
| 5 | `_compute_window_risk_metrics`, `_compute_single_asset_metrics` | §2.5 |
| 6 | `generate_performance_metrics` | §2.5（統一表：funds + proxies） |
| 7 | `_extract_clean_price_series`, `_get_aligned_returns`, `calc_corr_matrix` | §5 |
| 8 | `build_synthetic_proxy` | §3 |
| 9 | `plot_normalized_comparison`, `plot_corr_matrix` | 正規化比較圖、相關矩陣 heatmap |
| 10 | `splice_fund_with_proxy` | §4 |
| 11 | `slice_dfs_by_lookback`, `analyze_corr_stability` | §5 stability |
| 12 | `_get_cluster_var`, `compute_tilted_hrp_weights` | §6 + §7 |
| 13 | `prepare_aligned_prices`, `run_walk_forward_backtest`, `summarize_backtest` | §8 |
| 14 | `evaluate_lambda_robustness` | §9 |
| 15 | `main()` | 全部執行步驟：載入 funds cache → 抽 5 隻基金 → 抓代理 → 圖表 → 合成代理 → `generate_performance_metrics` → 相關矩陣 → splice 4 隻 sim funds → correlation stability → λ grid → NAV 圖 → 今日權重 |

**舊 helper → 新 OOP 層的對應**：

- `get_df(...)` → `price_provider.get_prices(ticker, start=PRICE_HISTORY_START, end=...)`（provider instance 在 `main()` 內建 `build_price_provider()`，再傳入 `build_synthetic_proxy(..., price_provider)`）。
- `modify_current_date(start, index_name)` → `MarketClock(index_name).latest_trading_date()`。
- `get_ipython()` autoreload block 及 `from helper_functions import *` 等 wildcard imports 已由實際用到的 import 取代（`core.data`、`seaborn`、`scipy` 等）。

---

## 14. 輸出清單

| 輸出 | 內容 |
|---|---|
| `mpfs_data`（32×23） | 每隻基金/代理的 Identifier、Type、Inception Date、Vol-Adj Momentum、1/3/5/10/20Y CAGR、Max Period 6 項、5-Year 8 項 |
| `eMPF/Figures/*.png`（savefig 行預設註釋） | `us_equity_vs_sp500/spy`、`eur_equity_vs_stoxx600(/eurhkd)`、`eur_equity_vs_exsa(/eurhkd)`、`asia_equity_vs_msci_asia(/asia_mix)`、`core_acc_vs_stock_bond_mix`、`asset_correlation_matrix`、`asia_correlation_matrix`、`sim_funds_corr_stability` |
| 主控台 | correlation stability 表（§5）；`Common backtest pool: 2008-08-15 to 2026-12-14 (4688 trading days)`；`avg_summary` 全表（§9）；今日權重表（§10） |
| `eMPF/Results/mpfs_comparison.csv` | `mpfs_data.to_csv`（目前註釋，未寫出） |
