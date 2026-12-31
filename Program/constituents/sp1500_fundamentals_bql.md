# S&P 1500 Fundamentals — Bloomberg BDH Formula & VBA (Testing)

## Overview
This note contains a standalone Bloomberg BDH test formula and the minimal VBA macro for pulling quarterly fundamentals data. Use it with the missing-fundamental workbooks `sp1500_fundamentals_2015.xlsx` and `sp1500_fundamentals_pre2015.xlsx` (sheet `Dead Stocks`).

- **Testing purpose:** verify which announcement-date field returns valid dates aligned to each fiscal quarter before running a batch pull.
- **Frequency override:** `Per=FQ` requests fiscal-quarter data.
- **Fields under test:** `IS_DILUTED_EPS`, `BS_SH_OUT`, `HISTORICAL_MARKET_CAP`, `ANNOUNCEMENT_DT`, `LATEST_ANNOUNCEMENT_DT`.

---

## Test Formula

Paste this into a single blank cell to verify the fields and choose the date column:

```excel
=BDH("1284849D UN Equity", {"IS_DILUTED_EPS","BS_SH_OUT","HISTORICAL_MARKET_CAP","ANNOUNCEMENT_DT","LATEST_ANNOUNCEMENT_DT"}, "19860101", "20261228", "Per=FQ")
```

Keep whichever date column returns valid dates aligned to each fiscal quarter (currently using `ANNOUNCEMENT_DT`) and drop the other before running your batch macro.

---

## Minimal VBA Code

```vba
Sub PullFundamentalBatches()
    Dim src As Worksheet, dst As Worksheet
    Dim r As Long, n As Long, col As Long, sec As String

    Set src = ThisWorkbook.Worksheets("Dead Stocks")
    Application.ScreenUpdating = False

    For r = 2 To src.Cells(src.Rows.Count, 1).End(xlUp).Row
        sec = Trim(src.Cells(r, 1).Value)
        If sec <> "" Then
            If n Mod 100 = 0 Then
                Set dst = ThisWorkbook.Worksheets.Add(After:=ThisWorkbook.Worksheets(ThisWorkbook.Worksheets.Count))
                dst.Name = "Batch_" & (n \ 100 + 1)
                col = 1
            End If

            dst.Cells(1, col).Value = sec
            dst.Cells(2, col).Resize(1, 5).Value = Array("Date", "EPS", "Shares", "Market Cap", "Announcement Date")
            dst.Cells(3, col).Formula = "=BDH(""" & sec & """, {""IS_DILUTED_EPS"",""BS_SH_OUT"",""HISTORICAL_MARKET_CAP"",""ANNOUNCEMENT_DT""}, ""19860101"", ""20261228"", ""Per=FQ"")"

            col = col + 5
            n = n + 1
        End If
    Next r

    Application.ScreenUpdating = True
End Sub
```

---

## What the Code Does

1. **Reads the security list:** Loops down column A of the source worksheet, starting at row 2.
2. **Creates batch worksheets:** Every 100 securities, adds a new `Batch_1`, `Batch_2`, ... worksheet.
3. **Writes quarter blocks:** Each security occupies 5 columns (`A:E`, `F:J`, `K:O`, ...):
   - **Row 1:** Bloomberg security name.
   - **Row 2:** Column headers — `Date`, `EPS`, `Shares`, `Market Cap`, `Announcement Date`.
   - **Row 3:** Inserts the BDH formula with `Per=FQ`, which spills across the 5 columns.
4. **Optimizes execution:** Temporarily disables `Application.ScreenUpdating` while building the batch sheets.

### Usage Notes
- Both fundamentals workbooks use the `Dead Stocks` sheet, matching the macro's `Worksheets("Dead Stocks")` reference.
- Run in a fresh workbook or delete existing `Batch_*` sheets first; re-running with existing batch names will raise a duplicate sheet name error.
- Test with one security first, confirm both the field values and the announcement-date column, then drop the unused date field from the batch formula.
- Once Bloomberg finishes loading, copy and **Paste Values** to freeze the data and avoid re-querying Bloomberg on reopen.
