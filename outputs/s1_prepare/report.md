# s1 prepare

Features: 51 (raw logs, log10 resistivities, missing count, caliper minus bit size, per-well depth-context features (diff, 9-sample rolling mean and std) for GR, RHOB, NPHI, DTC, PEF, log RDEP, and GROUP / FORMATION as categories with a train-only vocabulary).

| Set | Rows | Wells |
|---|---|---|
| train | 1,170,511 | 98 |
| open_test | 136,786 | 10 |
| hidden_test | 122,397 | 10 |

Rows whose GROUP/FORMATION is unseen in train (set to missing): {'open_test': {'GROUP': 0, 'FORMATION': 0}, 'hidden_test': {'GROUP': 0, 'FORMATION': 46}}

Train missing % per log:

| Log | Missing % |
|---|---|
| GR | 0.0 |
| RDEP | 0.9 |
| RMED | 3.3 |
| DTC | 6.9 |
| CALI | 7.5 |
| RHOB | 13.8 |
| DRHO | 15.6 |
| SP | 26.2 |
| NPHI | 34.6 |
| BS | 41.7 |
| PEF | 42.6 |
| RSHA | 46.1 |
| ROP | 54.3 |
| RXO | 72.0 |
| MUDWEIGHT | 73.0 |
| DCAL | 74.5 |
| ROPA | 83.6 |
| RMIC | 85.0 |
| DTS | 85.1 |
| SGR | 94.1 |

Runtime: 16 s