# **MINT-21 — Minkowski & Inference Toolkit for 21-cm**

Repository containing the notebooks and utilities used in the PhD research project to generate and analyze 21-cm (HI) maps. The main workflow includes generating lognormal matter fields from a given cosmology, converting them into HI brightness temperature maps, applying foregrounds (e.g., Galactic synchrotron emission), recovering the HI signal via PCA, and comparing Gaussian and non-Gaussian statistics (e.g., Minkowski functionals).

## **Contents**

- **Description**: Notebooks for map generation, foreground application, signal recovery, and statistical analysis.
- **Main Notebooks**:
  - [HI_maps_generation.ipynb](HI_maps_generation.ipynb)
  - [HI_maps_generation_seeds.ipynb](HI_maps_generation_seeds.ipynb)
  - [HI_maps_analysis.ipynb](HI_maps_analysis.ipynb)
  - [HI_maps_analysis_seeds.ipynb](HI_maps_analysis_seeds.ipynb)
  - [HI_maps.ipynb](HI_maps.ipynb)

## **Repository Structure**

- **Notebooks (root directory)**: Notebooks for simulation generation and analysis.
- **data/**: HDF5 files containing the generated map cubes.
  - [data/cube_hi.h5](data/cube_hi.h5)
  - [data/cube_delta.h5](data/cube_delta.h5)
  - [data/cube_delta_hi.h5](data/cube_delta_hi.h5)
  - [data/cube_fg.h5](data/cube_fg.h5)
- **mifeos/**: Auxiliary code and Fortran/Python modules used in the project (local library, examples, and utilities).

## **Project Objectives**

- Generate matter maps (shells/layers) from a prescribed cosmology.
- Convert matter fluctuations into HI brightness temperature (\(T_b\)) with redshift evolution.
- Apply foreground models (e.g., Galactic synchrotron emission) and instrumental noise.
- Recover the HI signal using component separation techniques (PCA, ICA, etc.).
- Compare Gaussian statistics (angular power spectrum, \(C_\ell\)) with non-Gaussian statistics (Minkowski functionals and others) to assess the information loss caused by Gaussian compression.
- Expand the analysis with new tests and metrics as the project evolves.

## **Quick Start**

1. Create a virtual environment and install the minimum required dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install glass healpy camb psutil h5py numpy scipy matplotlib jupyterlab
```

2. Launch Jupyter Lab/Notebook and run the notebooks in the desired order:

```bash
jupyter lab
```

**Note:** The files in `data/` are quite large and may not be included in this repository. If they are unavailable, simply run [HI_maps_generation.ipynb](HI_maps_generation.ipynb) from beginning to end. It generates the required HDF5 files (saved in `data/`). Before running it, adjust the paths and variables at the beginning of the notebook to point to the `data/` directory on your system. The notebook may require significant execution time and memory resources.

3. Suggested notebooks:

- **Map generation:** [HI_maps_generation.ipynb](HI_maps_generation.ipynb) and [HI_maps_generation_seeds.ipynb](HI_maps_generation_seeds.ipynb)
- **Analysis:** [HI_maps_analysis.ipynb](HI_maps_analysis.ipynb) and [HI_maps_analysis_seeds.ipynb](HI_maps_analysis_seeds.ipynb)

## **Data Format**

- Maps are stored in HDF5 format (expected shape: channels × pixels) for easy access using `h5py`.
- Example functions for saving, loading, and exporting data to FITS are available in the notebooks (see `save_healpix_hdf5` and `save_healpix_fits`).

## **Main Dependencies**

- `glass` (main project library)
- `healpy` (HEALPix map manipulation)
- `camb` (cosmological calculations)
- `numpy`, `scipy`, `matplotlib`
- `h5py`, `psutil` (memory monitoring)

## **Contributing**

- This repository serves as a research development workspace. Feel free to open an issue or submit a patch to suggest improvements, additional notebooks, or automated scripts.

## **License and Credits**

- See the license in [mifeos/LICENSE](mifeos/LICENSE). Some components include Fortran/Python code distributed under their own licenses.

## **Contact**

- **Author:** Gabriel Silva Costa — gabriel.scosta@inpe.br

---

**Note:** This README will be expanded as the project progresses.
