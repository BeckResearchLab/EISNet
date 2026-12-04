# Machine Learning-Assisted Equivalent Circuit Identification for Dielectric Spectroscopy of Polymers

## About the Paper
This repository is based on our paper titled "Machine Learning-Assisted Equivalent Circuit Identification for Dielectric Spectroscopy of Polymers." The paper discusses a novel convolutional neural network (CNN) model to predict the electrical equivalent circuit (EEC) topology from broadband dielectric spectroscopy data, enhancing the characterization of polymer membranes' and achieving SOTA resutls.

## Installation
To install the required packages, please run the following command:
```bash
pip install -r requirements.txt
```

The project also supports [uv](https://docs.astral.sh/uv/), which resolves the
environment from `pyproject.toml` and `uv.lock`:
```bash
uv sync
.venv/bin/python main.py
```

`pyproject.toml` declares Python 3.14 or newer. The dependency list is the same
for both install methods.

## Selecting a compute device
Set the `Device` entry in the `paramters` dictionary near the top of `main.py`:

| Hardware | Value |
|---|---|
| NVIDIA GPU | `'cuda:0'`, `'cuda:1'`, and so on |
| Apple Silicon (M series) | `'mps'` |
| No supported GPU | `'cpu'` |

The value in `main.py` is currently set to `'mps'` for Apple Silicon. Set it to
`'cuda:N'` on an NVIDIA machine. The original paper default was `'cuda:2'`,
which names the third GPU on the multi-GPU workstation used for the results;
that value fails on any machine with fewer GPUs.

## Usage
You can easliy run the model in ```main.py``` and define global parameters. 
The file contains the modules required for generating the data ```model.generate_data()``` and  pre-processing the data ```model.preprocess_data(data=data)```.\
For training the model, the user can call ```model.Train(Training_data)```, and 
for testing the model you can use ```model.Predict(Test_data)```. 

Addtionally ```model.Predict(Test_data)``` will save the results in the folder "predictions".

### Before training
Training overwrites `best-model-parameters_run9.pt` in place, which is the same
file that holds the pretrained weights shipped with this repository. Back it up
first, along with the fitted scalers that `Data_processing.py` rewrites when
`Start Training` is `True`:
```bash
cp best-model-parameters_run9.pt best-model-parameters_run9.pt.bak
cp scaler_real.gz scaler_real.gz.bak
cp scaler_imag.gz scaler_imag.gz.bak
```
To recover the original files later, use `git checkout --` on them.

## Changelog

### December 2026: portability fixes
Three changes were needed to run the model on Apple Silicon. None affect the
network, the preprocessing, or any reported metric.

1. `main.py`: the hardcoded `Device` value `'cuda:2'` fails on machines without
   a third CUDA GPU. It must now be set to an available backend (`'mps'` or
   `'cpu'` on a Mac). See the device table above.
2. `predict.py`: `torch.cuda.set_device()` was called unconditionally in
   `Prediction.__init__`. On a torch build without CUDA support this raises
   `AttributeError: module 'torch._C' has no attribute '_cuda_setDevice'` before
   any model code runs. The call is now guarded so it only applies to CUDA
   devices.
3. `predict.py`: numpy 2 compatibility. The line
   `int(np.where(condition)[0])` raised
   `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
   numpy 1.x silently allowed converting a one-element array to a scalar; numpy
   2.x removed that. The fix indexes the result, `int(np.where(condition)[0][0])`.
   This is version drift, not a logic error, and only surfaces on numpy 2.

See `eisnet_changes_12-2026.md` for the full diagnostic record.


 