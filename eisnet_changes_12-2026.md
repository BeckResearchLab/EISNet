# EISNet — Running on Apple Silicon: Diagnostic Notes and Changes

**Date:** 2026-12-04
**Repository:** `BeckResearchLab/EISNet`
**Baseline commit:** `1011ff3` — "Modified requirements to support UV"
**Machine:** macOS (Apple Silicon), no NVIDIA GPU

---

## 1. Goal

Answer "how do I run the code in this repository" — and make it actually run.

The repo ships a `main.py` entry point that is hardcoded for an NVIDIA CUDA box.
On this machine it fails immediately. Three small changes were needed.

---

## 2. Environment (as found)

A working virtualenv already existed at `.venv/`. Nothing was installed.

| Component | Version |
|---|---|
| Python | 3.14.6 (`.python-version` -> `3.14`) |
| torch | 2.15.0 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| pandas | 3.1.1 |
| impedance | 1.7.1 |
| matplotlib / seaborn / joblib | 3.11.2 / 0.13.2 / 1.6.0 |

Backend availability:

```text
torch.cuda.is_available()          -> False
torch.backends.mps.is_available()  -> True
```

Dependency sources agree: [requirements.txt](./requirements.txt) and
[pyproject.toml](./pyproject.toml) list the same nine packages. The system
`python3` on `PATH` does **not** have torch installed, so the repo venv must be
used explicitly.

---

## 3. Diagnostic process

### Step 1 — Read the documented entry point

[README.md](./README.md) says to run `main.py` and describes the four-method API
(`generate_data`, `preprocess_data`, `Train`, `Predict`). Reading
[main.py](./main.py) confirmed the `__main__` block runs generate -> preprocess ->
**Predict** (with `Train` commented out), and that all knobs live in one
`self.paramters` dict — including `'Device': 'cuda:2'`.

> Note: `main.py` is the *only* file with a `__main__` guard. `Evaluation.py` and
> `Regressor.py` are libraries, not runnable scripts.

### Step 2 — Probe the environment rather than assume it

Checked for a venv, interpreter version, and importability of the dependency set
in one pass. Found `.venv` fully provisioned; the bare `python3` was not. This
avoided a pointless `pip install`.

### Step 3 — Test the device plumbing directly

The declared device was `cuda:2`, but CUDA is unavailable. Rather than guess how
PyTorch would react, I tested it in isolation:

```python
torch.cuda.set_device('cuda:2')
# AttributeError: module 'torch._C' has no attribute '_cuda_setDevice'
```

An `AttributeError` (not the expected `AssertionError`/`RuntimeError`) because
this torch wheel was built without CUDA support at all, so the underlying C
binding doesn't exist.

### Step 4 — Map every device-sensitive code path

Grepped `cuda|set_device|device` across the top-level modules (excluding
`.venv`). Two relevant sites:

- [predict.py](./predict.py) line 27 — `torch.cuda.set_device(device)` called
  **unconditionally** in `Prediction.__init__`. This is the crash.
- [train.py](./train.py) line 64 — `if 'cuda' in self.device:` to pick `pin_memory`.
  A substring test, but a harmless one: `'cuda' in 'mps'` is `False`, so MPS/CPU
  correctly get `use_cuda = False`.

`Data_processing.py` accepts a `device` argument but never uses it for tensor
placement, so it needed no change.

### Step 5 — Isolate the model/data path from the device path

Before touching any code, I ran a smoke test that bypassed `predict.py`
entirely: `generate_data` -> `pre_process` -> load `best-model-parameters_run9.pt`
-> one forward pass, on both `mps` and `cpu`.

```text
device mps | cuda False | mps True
generated [(200,), (200, 200), (200, 200), (200, 200), (200, 200), (200, 3), (200, 6), (200,)]
test_data (20, 1, 4, 200)
forward ok -> [(20, 3), (20,), (20, 6)]
```

This mattered: it proved the network architecture, checkpoint weights, and
preprocessing are all fine, and that **only** the device selection was broken.
Without this, a later failure could have been misattributed to the model.

### Step 6 — Drive the real `main.py` flow with the crash site patched out

To find *all* blockers rather than just the first, I monkeypatched
`torch.cuda.set_device` in a throwaway harness and ran the genuine
`main.generate_data -> preprocess_data -> Predict` chain. That surfaced a second,
unrelated failure:

```text
File "predict.py", line 178, in predict
    y = int(np.where((true_data[i]==circuits_binary).all(axis=1)==True)[0])
TypeError: only 0-dimensional arrays can be converted to Python scalars
```

### Step 7 — Chase the `TypeError` (including one wrong hypothesis)

My first hypothesis was a bug in the circuit lookup table: `circuits_binary` is
built as 3 RC-degrees x 32 binary combinations = 96 rows, and if rows collided,
`np.where(...)` could return several matches — which would explain a
many-element array reaching `int()`.

I tested that hypothesis and it was **wrong**:

```text
unique rows: 96                      # no collisions
counts hist [ 0 30]                  # all 30 samples matched exactly ONE row
```

Re-checked across three independent random seeds — always exactly one match.
So the lookup table is sound and the array was length-1.

That narrowed it to the conversion itself. Confirmed directly:

```python
int(np.where(a == 2.)[0])       # TypeError
int(np.where(a == 2.)[0][0])    # works -> 2
```

**Root cause: numpy 2.x removed the implicit conversion of a 1-element array to
a scalar.** The code was written against numpy 1.x, where `int()` of a
length-1 array silently worked. This is a library-version drift bug, not a logic
bug — which is why it only appears now.

Fix: index the result (`[0][0]`).

### Step 8 — Training smoke test, and an incident

I ran one training epoch to validate the `Train` path before documenting it. It
worked:

```text
Starting training
epoch : 1/1, loss = 1.901793 , val_loss =1.892475
```

But `git status` then showed more modified files than expected — including
`best-model-parameters_run9.pt`, `scaler_real.gz`, `scaler_imag.gz`, and
`Training Loss/losses`. Reading [train.py](./train.py) explains why:

```python
if validation_loss < best_loss:
    torch.save(net.state_dict(), 'best-model-parameters_run9.pt')
```

Training **overwrites the pretrained checkpoint in place**, and with a 1-epoch
run on a 300-sample toy dataset the validation loss beat the pretrained model's
loss — so the shipped paper weights were replaced. `Data_processing.py` does the
same to the scalers whenever `New_Training=True`.

I restored all four tracked files from git (`git checkout -- ...`) and verified
the checkpoint hash and size match the committed blob. **See section 6 — this is
a real hazard for anyone who follows the README.**

### Step 9 — Confirm the failure the user would actually hit

After restoring everything, I ran `main.py` completely unmodified to capture the
verbatim error a fresh user sees, rather than describing it from inference.
It reproduced the `AttributeError` at `predict.py:27`.

### Step 10 — Apply the real edits and verify end to end

Applied the device changes properly (not via monkeypatch) and ran the actual
entry point:

```bash
$ time .venv/bin/python main.py
...
real    0m5.926s
```

12 output files written to `predictions/`, including `ALLCon.png` (confusion
matrices) and `AccuracyVstopK.png` (top-k accuracy).

### Step 11 — Verify the paths I did *not* change still work

- `torch.load(..., map_location='mps')` -> tensors land on `mps:0`. OK
- `train.py`'s `if 'cuda' in self.device:` with `device='mps'` -> `False` ->
  `pin_memory=False`, which is correct. OK

So no edit to `train.py` was required — the substring test happens to be right
for this case.

### Step 12 — Clean up

Removed all scratch harnesses from `/tmp`, `__pycache__`, and (initially) the
`predictions/` output. The final `git status` shows only the two intended source
edits plus the regenerated `predictions/` from the verification run.

---

## 4. Changes made

Three edits across two files. All are portability fixes; none alter model
mathematics or reported metrics.

### 4.1 `main.py` — select an available backend

```diff
             'Scaling Type': ['stand','minmax'],
-            'Device': 'cuda:2',
+            'Device': 'mps',
```

`'cuda:2'` names the third GPU on the original authors' Linux workstation. Use
`'mps'` on Apple Silicon, `'cpu'` anywhere, or keep `'cuda:N'` on an NVIDIA box.

### 4.2 `predict.py` line 27 — don't call CUDA APIs on non-CUDA devices

```diff
                  Neual_Network='net1'):
 
-        torch.cuda.set_device(device)
+        if str(device).startswith('cuda'):
+            torch.cuda.set_device(device)
         if Neual_Network == 'net1':
```

`set_device` is only meaningful for CUDA. On a CUDA-less torch build the call
raises `AttributeError` before any model code runs. The lines below already pass
`device` to `.to(device)`, which handles `mps`/`cpu` correctly.

### 4.3 `predict.py` line 179 — numpy 2.x scalar conversion

```diff
         for i in range(tst_idx):
-            y = int(np.where((true_data[i]==circuits_binary).all(axis=1)==True)[0])
+            y = int(np.where((true_data[i]==circuits_binary).all(axis=1)==True)[0][0])
             y_true.append(y)
```

See section 3, step 7. The extra `[0]` selects the single matching row index.

### 4.4 Files restored (not changed)

Overwritten during validation and reverted with `git checkout --`:

`best-model-parameters_run9.pt`, `scaler_real.gz`, `scaler_imag.gz`,
`Training Loss/losses`, `Training Loss/Loss.pdf`.

---

## 5. How to run

```bash
cd /Users/skye/EISNet
.venv/bin/python main.py
```

Fresh setup on another machine:

```bash
uv sync                                              # uses pyproject.toml + uv.lock
# or
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The workflow is driven by the `paramters` dict in `main.py`:

| Key | Effect |
|---|---|
| `Data Size` | number of synthetic spectra (paper uses ~1e6; `1e3` is a toy) |
| `Frequency_lb` / `_ub` | log10 frequency bounds |
| `Samples` | frequency points per spectrum |
| `Device` | `'cuda:N'`, `'mps'`, or `'cpu'` |
| `model` | `'net1'` or `'net2'` (shipped checkpoint is `net1`) |
| `Start Training` | `True` -> fit and save new scalers |
| `continue_training` | `True` -> warm-start from the checkpoint |
| `batch_size` / `learning_rate` / `epochs` | optimizer settings |

To train, set `'Start Training': True` and uncomment `model.Train(Training_data)`
in the `__main__` block.

Curve-fitting evaluation has no entry point; drive it manually after a predict
run (it reads from `predictions/`):

```python
from Evaluation import Evaluation
ev = Evaluation(freq_lb=-6, freq_ub=8)
ev.final_evaluation(...)        # or ev.runPointsTest(test_set=100, N=300)
```

---

## 6. Warnings

**Training overwrites the pretrained checkpoint in place.**
`train.py` saves to `best-model-parameters_run9.pt` — the same file the repo
ships with the paper's weights. Back up first:

```bash
cp best-model-parameters_run9.pt best-model-parameters_run9.pt.bak
cp scaler_real.gz scaler_real.gz.bak
cp scaler_imag.gz scaler_imag.gz.bak
```

Recover later with:

```bash
git checkout -- best-model-parameters_run9.pt scaler_real.gz scaler_imag.gz
```

**Other hazards noticed but not changed** (out of scope for "make it run"):

- `main.py` uses `self.paramters` throughout (correct spelling is `parameters`)
  — cosmetic, but it is the public knob-dict.
- `Data_processing.py` splits the data twice; the 0.8/0.2 block is dead code
  overwritten by the 0.7/0.2/0.1 block below it. Harmless but confusing.
- `predict.py` computes `tst_idx = min(2000, len(test_data))` and uses it for all
  in-memory metrics, but writes `Test_Z_real`, `Test_Z_imag`, `True_Deg` and
  `True_Binary` to disk **unclipped**. Metrics therefore describe the first 2000
  samples while `Evaluation.py` reads the full-length files, so the two can
  disagree once a test set exceeds 2000 spectra.
- `train.py`'s `if 'cuda' in self.device:` raises `TypeError` if `device` is a
  `torch.device` object rather than a string.
- No `.gitignore`: `predictions/`, `__pycache__/`, and `.venv/` show up as
  untracked noise.

---

## 7. Verification summary

| Check | Result |
|---|---|
| `main.py` unmodified | FAIL — `AttributeError` at `predict.py:27` |
| Data generation + preprocessing on MPS | PASS — shapes as expected |
| Checkpoint load + forward pass (MPS and CPU) | PASS |
| `Prediction.predict()` after numpy fix | PASS — 12 files in `predictions/` |
| One training epoch (CPU) | PASS — loss 1.9018, val 1.8925 |
| **`main.py` end to end after all edits** | **PASS — 5.9 s** |
| `map_location='mps'` | PASS |
| Repo state | only the 2 intended file edits + `predictions/` |
