# Stress Drop Estimation Using Phase Coherence Analysis

This repository contains a Python- and Jupyter Notebook-based data processing pipeline to estimate earthquake stress drop using the **inter-station phase coherence method**, based on the methodology outlined by **Hawthorne (2019)** [(**GJI**)](https://doi.org/10.1093/gji/ggy429).

Stress drop represents the change in average shear stress on a fault plane during an earthquake rupture. This workflow isolates earthquake source properties from path effects by implementing an Empirical Green's Function (EGF) approach using a collocated target and reference earthquake pair. 

## Repository Structure

This repository contains five main helper modules alongside the primary Jupyter Notebook:
1. `signal_preprocessing.py` — Detrends, tapers, bandpass-filters, and removes instrument response from raw seismic waveforms.
2. `taup_predicted_arivals1.py` — Computes theoretical P-wave arrival times using the `ak135` 1D velocity model.
3. `cross_correlation_function_w_filter.py` — Calculates normalized cross-correlation and sub-sample time shifts between waveform pairs.
4. `phscoh.py` — Computes inter-station phase coherence across the seismic network.
5. `phase_coherence_bootstrap.py` — Estimates phase coherence uncertainties via bootstrapping.

## Pipeline Workflow

The core analysis is driven sequentially inside the main Jupyter Notebook across three primary sections:

# Section 1: Signal Processing

#### 0. Import Libraries
This notebook requires the following core Python libraries:
* `obspy`
* `numpy`
* `matplotlib`
* `pygmt`
* `pandas`

#### 1. Data Preparation and Pre-processing: Target Earthquake
Processes the target earthquake (the larger event for which the rupture diameter and stress drop are estimated).

#### 2. Data Preparation and Pre-processing: Reference Earthquake
Processes the reference earthquake (the smaller, collocated event used as an Empirical Green's Function to remove path and site effects).

#### 3. Onset Pick-Time Correction
Refines the arrival-time picks between the target and reference seismograms using a waveform cross-correlation pick-correction technique.

#### 4. Final Signal Selection
Filters and selects the final high-quality seismograms for phase-coherence analysis by imposing Signal-to-Noise Ratio (SNR) and cross-correlation threshold criteria.


# Section 2: Phase Coherence and Bootstrapping

#### 6. Phase Coherence
Calculates inter-station phase coherence across the selected station pairs, using bootstrapping to quantify measurement uncertainty.


# Section 3: Stress Drop Estimation

#### 7. Rupture Diameter and Stress Drop Calculation
