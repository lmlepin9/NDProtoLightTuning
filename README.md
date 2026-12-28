# NDProtoLightTuning

This repository contains scripts and Jupyter notebooks for data/MC comparisons using calibration samples taken with the DUNE 2x2 prototype and the Full Scale Demonstrator (FSD). Rather than a single executable, there are two layers: selection and analysis.

## Sample selection

This stage runs over ndlar-flow files. It assumes that the files contain reconstructed objects such as muon tracks. For now, the only calibration samples available are cosmic rays and rock muons.

### `select_crossing_muons.py`

Selects cosmic ray muons that cross TPCs from anode to cathode. It also requires exactly one light hit in each crossed TPC.

Example:

```bash
# Data
python select_crossing_muons.py -i /path/to/data/*.hdf5 -o data_selection.root

# Simulation
python select_crossing_muons.py -i /path/to/mc/*.hdf5 -o mc_selection.root --mc
```

| Option | Description |
| --- | --- |
| `-i`, `--input` | Input flow (HDF5) files. Required. |
| `-o`, `--output` | Output ROOT file, overwritten if it exists. Required. |
| `--mc` | Input files are simulation: no trigger selection is applied. |
| `--beam-triggers` | Data only: keep beam triggers instead of the default threshold triggers. Cannot be combined with `--mc`. |
| `-b`, `--branches` | Branch groups to store: `muon_track`, `light_hits` (default: both). |
| `-t`, `--test` | Test run: only the first file and up to 100 selected tracks. |

## Analysis

### `analysis/2x2_cosmic-ray_data-MC.ipynb`

Reads the output of the cosmic ray selection stage and plots comparisons of muon features and of the light observed by each group of light traps in each TPC.

## AI usage

Claude was used to generate some of the functions in this repository and to improve this README. Everything has been reviewed by the author.
