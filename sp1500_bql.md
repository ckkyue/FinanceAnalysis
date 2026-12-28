# S&P 1500 (`SPR Index`) Quarterly Constituent Extraction — Bloomberg BQL & VBA

## Overview
This Excel VBA macro generates separate yearly worksheets (`1995`–`2026`) populated with Bloomberg BQL `members()` formulas to pull quarterly constituent lists for the **S&P Composite 1500 (`SPR Index`)**.

- **Verified working range:** `2002`–`2026` (quarterly: Jan 31, Apr 30, Jul 31, Oct 31)
- **Known limitation:** `1995`–`2001` returns no constituent data in Bloomberg for `SPR Index` (see [Data Coverage Issue](#data-coverage-issue) below).

---

## VBA Code

```vba
Sub BuildSP1500QuarterlySheets()
    Dim yr As Long, q As Variant, col As Long
    Dim dt As String, ws As Worksheet
    Dim qEnds As Variant

    qEnds = Array("01-31", "04-30", "07-31", "10-31")
    Application.ScreenUpdating = False

    For yr = 1995 To 2026
        Set ws = ThisWorkbook.Worksheets.Add(After:=ThisWorkbook.Worksheets(ThisWorkbook.Worksheets.Count))
        ws.Name = CStr(yr)
        col = 1

        For Each q In qEnds
            dt = yr & "-" & q
            If dt >= "1995-07-31" And dt <= "2026-10-31" Then
                ws.Cells(1, col).Value = dt
                ws.Cells(2, col).Resize(1, 4).Value = Array("Ticker", "Bloomberg Name", "Company Name", "ISIN")
                ws.Cells(3, col).Formula = "=BQL(""members('SPR Index', dates='" & dt & "')"", ""ticker, id, name, id_isin"", ""showids=false, showheaders=false"")"
                col = col + 4
            End If
        Next q
    Next yr

    Application.ScreenUpdating = True
End Sub
```

---

## What the Code Does

1. **Creates yearly worksheets:** Loops from `1995` to `2026`, adding one tab per year named after that year (`1995`, `1996`, ..., `2026`).
2. **Generates quarterly blocks:** For each year, iterates through four quarter-end dates (`01-31`, `04-30`, `07-31`, `10-31`) filtered between `1995-07-31` and `2026-10-31`.
3. **Formats headers and inserts BQL formulas:** Each quarter occupies 4 columns (`A:D`, `E:H`, `I:L`, `M:P`):
   - **Row 1:** Quarter-end date (`YYYY-MM-DD`).
   - **Row 2:** Column headers — `Ticker`, `Bloomberg Name`, `Company Name`, `ISIN`.
   - **Row 3:** Inserts the BQL formula `=BQL("members('SPR Index', dates='YYYY-MM-DD')", "ticker, id, name, id_isin", "showids=false, showheaders=false")`, which spills across the 4 columns and ~1,500 constituent rows.
4. **Optimizes execution:** Temporarily disables `Application.ScreenUpdating` while building sheets for faster execution.

### Usage Notes
- Run in a **fresh workbook** (re-running on a workbook that already contains `1995`–`2026` sheets will raise a duplicate sheet name error).
- To skip empty pre-2002 tabs, change `For yr = 1995 To 2026` to `For yr = 2002 To 2026`.
- Once Bloomberg finishes loading, copy and **Paste Values** to freeze the data and avoid re-querying Bloomberg on reopen.

---

## Data Coverage Issue (`1995`–`2001`)

- **Symptom:** Both the VBA macro and a standalone single-cell formula (`=BQL("members('SPR Index', dates='1995-05-31')", ...)`) fail for dates between **1995 and 2001**, while **2002 to 2026** populate as expected.
- **Root Cause:** Although the S&P Composite 1500 launched in May 1995 and Bloomberg carries historical *price levels* back to 1995, Bloomberg's point-in-time historical *constituent* database (`members()` / `MEMB`) for `SPR Index` only starts in **2002**. (By contrast, flagship indices such as the S&P 500 `SPX Index` were backfilled to the early 1990s.)
- **Potential Workarounds for `1995`–`2001`:**
  1. Check whether Bloomberg holds pre-2002 constituent data for the underlying sub-indices (`SPX Index` + `MID Index` + `SML Index`) and combine them.
  2. Use an alternative institutional database such as **Compustat via WRDS** (`idxcst_his`) or **S&P Capital IQ / SPICE** for pre-2002 S&P 1500 constituents.