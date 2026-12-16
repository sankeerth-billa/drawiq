# Data Sources

## Maryland Pick 3

DrawIQ initially uses historical Maryland Pick 3 midday and
evening draw results.

### Source

- Provider: LottoStats (third-party archive)
- Source: https://www.3-digit-lottery.com/maryland-pick-3/past-winning-numbers/
- Original format: Excel (.xlsx)
- Local filename: maryland-pick-3-results.xlsx
- Official reference: https://www.mdlottery.com/player-tools/numbers-finder/

## Dataset Summary

| Property | Value |
| --- | --- |
| State | Maryland |
| Game | Pick 3 |
| Start date | 2010-04-14 |
| End date | 2026-12-13 |
| Calendar days | 6,088 |
| Expected draw slots | 12,176 |
| Available records | 12,162 |
| Midday draws | 6,080 |
| Evening draws | 6,082 |
| Potentially missing draw slots | 14 |
| Estimated coverage | 99.8850% |
| Leading-zero records | 1,143 |
| Original columns | 10 |
| Processed columns | 7 |

Expected draw slots are calculated assuming two draws per day
throughout the observed date range. The historical draw schedule
has not been independently verified.

## Processed Data Schema

| Column | Type | Description |
| --- | --- | --- |
| state | String | Two-letter state identifier |
| draw_date | Date | Date of the draw |
| draw_session | String | Midday or evening |
| winning_number | String | Three-digit winning number |
| digit_1 | Integer | First digit |
| digit_2 | Integer | Second digit |
| digit_3 | Integer | Third digit |

The combination of state, draw_date, and draw_session identifies
a unique draw under the current schema.

Winning numbers are stored as strings to preserve leading zeros.

## Data Processing

The processing pipeline:

1. Reads the original Excel workbook.
2. Selects and renames the required columns.
3. Normalizes dates and draw sessions.
4. Preserves three-digit winning numbers.
5. Sorts records chronologically.
6. Validates structural integrity.
7. Exports the standardized dataset as CSV.

## Data Quality

The dataset passed structural validation for:

- Required columns.
- Missing values within available records.
- Winning number format.
- Individual digit types and ranges.
- Consistency between winning numbers and digits.
- Duplicate draw identifiers.

Repeated winning numbers across different draws are allowed.

## Historical Completeness Audit

The following draw slots are absent from the source dataset:

| Date | Missing sessions |
| --- | --- |
| 2011-08-13 | Midday, Evening |
| 2011-08-14 | Midday |
| 2011-08-26 | Midday |
| 2011-10-15 | Midday, Evening |
| 2012-05-12 | Midday, Evening |
| 2012-05-13 | Midday, Evening |
| 2012-06-30 | Evening |
| 2013-10-28 | Midday |
| 2015-05-03 | Midday, Evening |

There are eight absent midday slots and six absent evening slots.

These gaps are provisional until the historical draw schedule
and official results are verified.

Missing winning numbers are not fabricated or interpolated.
Future temporal analyses must account for these gaps.

## Data Storage

Raw and processed datasets are excluded from version control.

The original source workbook is preserved without modification.
Processed files can be regenerated using the DrawIQ pipeline.

## Limitations

Structural validation does not guarantee that every record
matches official lottery results.

Source accuracy and redistribution permissions have not been
independently verified.

Historical lottery outcomes do not guarantee future results.

## Future Expansion

Future work includes extending Maryland historical coverage,
verifying records against official sources, and supporting
additional states and source formats.
