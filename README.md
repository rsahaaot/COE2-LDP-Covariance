# COE2: Communication-Efficient Covariance Estimation from Quantized LDP Reports

Code, data pointers and results for the paper


COE2 estimates the mean vector and covariance matrix of bounded numerical data under
epsilon-local differential privacy. Each user is assigned a task independently of the data,
computes one scalar (an attribute `z_j` or a polarized combination `(z_j +/- z_k)/2`), perturbs it
with the Piecewise mechanism at the full budget and sends a `b`-bit level with the task index
(12 bits for six attributes and `b = 6`). The server offers two decoders on the same reports:

* **COE2-LIN** – channel-aware linear moment decoder with weighted least squares over tasks
  (risk bound and contamination bound in the paper).
* **COE2-EM** – penalized EM for the marginals and a tomographic EM for every pair whose
  M-step keeps the margins fixed, accelerated by safeguarded SQUAREM.

Both finish with the Euclidean projection onto `{S psd, diag(S) <= 1}` (Dykstra).

## Layout

```
coe2/
  mechanisms.py   Piecewise and binary mechanisms, quantizer, exact quantized channel
  protocol.py     polarized task set and client simulation
  decoders.py     COE2-LIN, COE2-EM, safeguarded SQUAREM, feasibility projection
  baselines.py    direct moments (binary, PM, quantized PM), budget-split pairs
                  (moment and EM decoders), outer-product Laplace
  reportlevel.py  report-level EM (reference implementation, same iterates)
  data.py         dataset loaders and public preprocessing maps
  defenses.py     poisoning defences: EMF filter of DAP, LDPRecover and LDPRecover*
experiments/
  accuracy.py     all methods, four public datasets, five budgets
  channel.py      ranks, conditioning, row-space residuals, decoder bias bounds
  attacks.py      four data-poisoning strategies and the task-count test
  defenses.py     dedicated defences (DAP's EMF, LDPRecover) on the same attacked reports
  defense_tables.py  LaTeX tables of the defence comparison
  queries.py      pairwise joint exceedance queries (matched population)
  ablation.py     component ablation and solver traces
  shift.py        matched vs shifted public reference, original-space error
  dim.py          projected dimension and reconstruction
  bits.py         accuracy against payload bits
  runtime.py      end-to-end time and peak memory in fresh processes
  figures.py      paper figures (PDF)
  tables.py       numbers and LaTeX rows used in the paper
results/          JSON output of every experiment used in the paper
figures/          figures as included in the paper
scripts/          get_data.sh (download + checksum), run_all.sh (full reproduction)
```

## Setup

```bash
python3 -m pip install -r requirements.txt      # Python 3.10 or later
bash scripts/get_data.sh                          # Adult, Power, Covertype, MiniBooNE from UCI; checks SHA-256
```

`data/SHA256SUMS` lists the checksums of the raw files used for the paper. Set `COE2_DATA` to
use another data folder and `COE2_RESULTS` to write results elsewhere.

## Reproduce

```bash
bash scripts/run_all.sh        # about 4.5 hours on 2 vCPUs
```

Single experiments, for example:

```bash
cd experiments
python3 accuracy.py Adult 30 2      # dataset, repetitions, worker processes
python3 attacks.py Power 10
python3 defenses.py Power 10
python3 figures.py ../figures
python3 tables.py
```

BLAS threads should be fixed to one (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) for the timing
experiment; `run_all.sh` does this. Seeds are fixed per configuration inside each script.

## Minimal use

```python
import numpy as np
from coe2.protocol import COE2Client
from coe2.decoders import coe2_em, coe2_lin

Z = np.clip(np.random.default_rng(0).normal(0, 0.3, (200_000, 4)), -1, 1)  # records in [-1,1]^d
client = COE2Client(d=4, eps=2.0, b=6)
task, level = client.privatize(Z, np.random.default_rng(1))   # what the devices send
H = client.histograms(task, level)                              # one pass on the server
mu_lin, S_lin, _ = coe2_lin(H, client)
mu_em, S_em, info = coe2_em(H, client)
```

## Datasets

| Dataset | Source | Users | Public reference |
|---|---|---|---|
| Adult | UCI, doi:10.24432/C5XW20 | `adult.data` (32,561) | `adult.test` (16,281) |
| Power | UCI, doi:10.24432/C58K54 | last 98% of readings in time | first 2% in time |
| Covertype | UCI, doi:10.24432/C50K5N | 98% random | disjoint 2% random |
| MiniBooNE | UCI, doi:10.24432/C5QC87 | 98% random (127,002) | disjoint 2% random |

Power is evaluated with record-level (event-level) privacy: each minute reading is one record.

## License

MIT License. See `LICENSE`.
