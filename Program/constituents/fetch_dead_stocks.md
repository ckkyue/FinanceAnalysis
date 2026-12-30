# Fetch Dead Stock Price Data — Bloomberg BDH VBA

Use this macro with `sp1500_dead_stocks_2015.xlsx` and `sp1500_dead_stocks_pre2015.xlsx`.
Each workbook has a `Dead Stocks` sheet with the Bloomberg security name in column A
(e.g. `1284849D UN Equity`).

## How to use

1. Open the desired workbook (enable macros if prompted).
2. Press `Alt+F11` → `Insert` → `Module`, paste the VBA below.
3. Run `PullDeadStockBatches`.
4. Every `Batch_1`, `Batch_2`, ... sheet holds up to 100 securities, 4 columns each:
   - Row 1: Bloomberg security name
   - Row 2: `Date`, `Close`, `Total Return`, `Volume`
   - Row 3+: `=BDH(...)` formulas pulling from `19860101` to today.
5. Bloomberg must be running and the BDH add-in loaded. Test with one security first.

---

## One-line formula for testing (run this first)

Paste this into a single blank cell to verify that Bloomberg spills 4 columns (`Date`, `Close`, `Total Return`, `Volume`) before running the macro:

```excel
=BDH("1284849D UN Equity", {"PX_LAST","TOT_RETURN_INDEX_GROSS_DVDS","PX_VOLUME"}, "19860101", "20261228", "UseDPDF=N", "CshAdjNormal=N", "CshAdjAbnormal=Y", "CapChg=Y")
```

- **Parameters:** `UseDPDF=N` overrides terminal defaults; `CshAdjNormal=N, CshAdjAbnormal=Y, CapChg=Y` adjusts `Close` for splits/abnormal distributions only, while `TOT_RETURN_INDEX_GROSS_DVDS` captures total return (dividends + splits) for deriving Yahoo-style `Adj Close`.
- **Excel 365 `@` spill check:** If Excel rewrites the formula to `=@BDH(...)` and does not spill, replace `.Formula` with `.Formula2` in the VBA code below.

---

## Minimal VBA code

```vba
Sub PullDeadStockBatches()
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
            dst.Cells(2, col).Resize(1, 4).Value = Array("Date", "Close", "Total Return", "Volume")
            dst.Cells(3, col).Formula = "=BDH(""" & sec & """, {""PX_LAST"",""TOT_RETURN_INDEX_GROSS_DVDS"",""PX_VOLUME""}, ""19860101"", ""20261228"", ""UseDPDF=N"", ""CshAdjNormal=N"", ""CshAdjAbnormal=Y"", ""CapChg=Y"")"

            col = col + 4
            n = n + 1
        End If
    Next r

    Application.ScreenUpdating = True
End Sub
```

---

## Freezing data after loading (prevent re-querying Bloomberg)

1. On the **Bloomberg** tab, uncheck **Real-Time Updates**.
2. Press `Ctrl + F` → **Options >>** → set **Within** to **Workbook** → search for `Requesting` to confirm all pulls have finished.
3. Convert every `Batch_X` tab to static values (one tab at a time — **never** group-select tabs):
   - Select All (`Ctrl + A` twice) → Copy (`Ctrl + C`) → Paste Values (`Ctrl + Shift + V` or `Alt`, `H`, `V`, `V`).
   - *(Tip: If the workbook is heavy in RAM, move each `Batch_X` tab to a new workbook via Right-click tab → **Move or Copy** → **New book**, Paste Values, and save separately.)*
4. Go to **File → Save As** and save as a standard macro-free **Excel Workbook (`.xlsx`)**.

## Quota notes

- **Daily limit (~500,000 hits/day):** `BDH` counts **1 hit per `security × field`**, not per trading day. Pulling 645 stocks × 3 fields = **1,935 hits** (<0.4% of daily limit).
- **Monthly limit (~2,500–5,000 unique securities):** Counts each unique security once per calendar month (resets on the 1st of the month). Run `sp1500_dead_stocks_2015.xlsx` first, and consider running `sp1500_dead_stocks_pre2015.xlsx` after verifying remaining quota or after the monthly reset.