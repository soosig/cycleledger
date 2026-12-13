# Data card: OSBAD anomaly labels for the MATR batch-1 cells

| Field | Value |
| --- | --- |
| Source | [github.com/meichinpang/osbad](https://github.com/meichinpang/osbad), file `database/cycling_outlier_inventory_severson.csv`, pinned at commit `9a302ab` |
| License | Apache-2.0 (OSBAD repository). The file is downloaded, not redistributed. |
| Content | For each of the 46 cells of the 2017-05-12 batch: the list of cycles labelled anomalous, their count, and OSBAD's train/test assignment of the cell |
| Cell names | `<batch date>_<policy>_CH<channel>`, matched here to MATR cells by batch date and tester channel |

## How it is used

`cycleledger qc` scores the cycle flags against these labels (precision, recall and F1 over
the cycles of the original batch-1 records). OSBAD's train cells may be used to tune the
flag threshold; the agreement reported as the result is on OSBAD's test cells. Cycle 0 is
left out of the headline numbers because both sides mark it in every cell.

Two assumptions are checked on the real data rather than taken on trust:

- the `CH` number equals the `channel_id` stored in the MATR file (unmatched cells are listed
  in `qc_report.json`);
- cycle numbers count from 0 (the report scores the labels shifted by -1, 0 and +1).
