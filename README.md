# Stress Drop Estimation Using Inter-Station Phase Coherence

This repository contains a Python- and Jupyter Notebook-based data processing pipeline to estimate earthquake stress drop using the **inter-station phase coherence method**, following the methodology of [Hawthorne and Ampuero (2017)](https://doi.org/10.1093/gji/ggx012) and [Hawthorne et al. (2019)](https://doi.org/10.1093/gji/ggy429).

Static stress drop ($\Delta \sigma$) represents the change in average shear stress on a fault plane during an earthquake rupture. This workflow isolates the target earthquake's Apparent Source Time Function (ASTF) from path effects by implementing an Empirical Green's Function (EGF) approach using a co-located target and reference earthquake pair.

## Repository Structure

The workflow is orchestrated through the main Jupyter Notebook and relies on six Python modules:

* **Primary Driver Modules:**
  1. `data_processing.py` — Executes the full waveform preprocessing, onset picking, cross-correlation alignment, quality selection, and MSEED export pipeline.
  2. `phase_coherence_bootstrap.py` — Computes inter-station phase coherence, determines the fall-off frequency ($f_f$), performs 1,000-iteration bootstrap uncertainty analysis, and generates diagnostic plots.

* **Core Helper Modules:**
  3. `signal_preprocessing.py` — Detrends, tapers, bandpass-filters, merges, and removes instrument response from raw seismic streams.
  4. `taup_predicted_arrivals1.py` — Computes theoretical P-wave arrival times using the `ak135` 1D velocity model.
  5. `cross_correlation_function_w_filter.py` — Calculates normalized cross-correlation coefficients and sub-sample time shifts between waveform pairs.
  6. `phscoh.py` — Core routines (`calcxc`, `calcmvout`, `cpfromr`, `pickffreq`) for computing inter-station phase coherence and fall-off frequency.

## Pipeline Workflow

The analysis is structured sequentially across **three code cells (sections)** inside the main Jupyter Notebook:

# Section 1: Signal Processing 
Prepares the **target earthquake** (larger main event) and **reference earthquake** (smaller collocated EGF event) seismograms:
1. **Pre-processing & Onset Detection:** Detrends, tapers, bandpass-filters, removes instrument response, merges traces, detects initial arrivals via TauP ray tracing and STA/LTA, and computes Signal-to-Noise Ratios (SNR).
2. **Pick-Time Correction:** Refines arrival picks between target and reference waveforms using normalized cross-correlation.
3. **Quality Control & Visualization:** Selects station recordings meeting SNR and cross-correlation thresholds and plots target vs. reference waveform comparisons.
4. **Export:** Saves processed waveforms (`target_final.mseed` and `reference_final.mseed`) and pick/SNR tables (`_picks.csv`) into the output directory (`EXAMPLE_SEISMOGRAMS/`).


# Section 2: Phase Coherence and Bootstrapping 
Reads the processed `.mseed` files from Section 1 over a specified time window (`trange`):
1. **Inter-Station Phase Coherence:** Computes network-wide phase coherence and identifies the best fall-off frequency ($f_f$).
2. **Bootstrap uncertainty analysis:** We estimate the uncertainty in the coherence profiles via bootstrap resampling of the stations. In each of 1,000 iterations, we randomly draw 80% of the stations without replacement, an $m$ -out-of- $n$ bootstrap (**Bickel et al., 1997; Politis & Romano, 1994**).
3. **Diagnostic Visualization:** Produces a four-panel figure displaying target displacement spectra (signal vs. noise), reference displacement spectra (signal vs. noise), phase coherence with bootstrap confidence intervals and $f_f$, and the bootstrap $f_f$ distribution histogram.


# Section 3: Rupture Diameter and Stress Drop Estimation
Calculates the circular rupture dimension and static stress drop from the best fall-off frequency ($f_f$):
1. **Rupture Diameter ($D$) & Radius ($r$):** Scales the fall-off frequency using the P-wave velocity ($V_p$) and proportionality factor ($pf$):
   $$D = \frac{pf \cdot V_p}{f_f}, \quad r = \frac{D}{2}$$
2. **Static Stress Drop ($\Delta \sigma$):** Estimates stress drop in $\text{MPa}$ using the circular crack model (**Eshelby, 1957; Brune, 1970**) and seismic moment ($M_0$):
   $$\Delta \sigma = \frac{7}{16} \frac{M_0}{r^3}$$


## Requirements

We recommend using a conda virtual environment to prevent dependency conflicts. Install the dependencies with:

```
pip install -r requirements.txt
```



## Acknowledgments

* `phscoh.py` and `general.py` were written by Jessica Hawthorne.
* `signal_preprocessing.py`, `taup_predicted_arrivals1.py` and `cross_correlation_function_w_filter.py` were written by Kris Adi Astra.
* The processing steps in `data_processing.py` were written by Kris Adi Astra in his earlier Jupyter notebook. Claude Sonnet 5.5 (Anthropic, 2026) assisted in packaging them into one function.
* `phase_coherence_bootstrap.py` was conceptualized by Kris Adi Astra, Jessica Hawthorne, and Paula Koelemeijer, incorporating the core functions from `phscoh.py`. The bootstrap and figure code come from Kris Adi Astra's earlier notebook. Claude Sonnet 5.5 (Anthropic, 2026) assisted in packaging it as a function.
* `Stress_drop_estimation_using_phase_coherence_simp.ipynb` is based on Kris Adi Astra's earlier Jupyter notebooks. Claude Sonnet 5.5 (Anthropic, 2026) assisted in simplifying the structure of Sections 1 (signal processing) and 2 (phase coherence and bootstrap). Section 3 (stress drop estimation) was written by Kris Adi Astra.
* Waveform handling, filtering, MSEED input/output, STA/LTA triggering and TauP travel-time calculations use [ObsPy](https://docs.obspy.org) (Beyreuther et al., 2010; Krischer et al., 2015).
* The authors reviewed and tested the code.

## References

* Beyreuther, M., Barsch, R., Krischer, L., Megies, T., Behr, Y., & Wassermann, J. (2010). ObsPy: A Python toolbox for seismology. *Seismological Research Letters*, 81(3), 530–533. https://doi.org/10.1785/gssrl.81.3.530
* Bickel, P. J., Götze, F., & van Zwet, W. R. (1997). Resampling fewer than $n$ observations: gains, losses, and remedies for losses. *Statistica Sinica*, 7(1), 1–31.
* Brune, J. N. (1970). Tectonic stress and the spectra of seismic shear waves from earthquakes. *Journal of Geophysical Research*, 75(26), 4997–5009. https://doi.org/10.1029/JB075i026p04997
* Eshelby, J. D. (1957). The determination of the elastic field of an ellipsoidal inclusion, and related problems. *Proceedings of the Royal Society of London. Series A*, 241(1226), 376–396. https://doi.org/10.1098/rspa.1957.0133
* Hawthorne, J. C., & Ampuero, J.-P. (2017). A phase coherence approach to identifying co-located earthquakes and tremor. *Geophysical Journal International*, 209(2), 623–642. https://doi.org/10.1093/gji/ggx012
* Hawthorne, J. C., Thomas, A. M., & Ampuero, J.-P. (2019). The rupture extent of low frequency earthquakes near Parkfield, CA. *Geophysical Journal International*, 216(1), 621–639. https://doi.org/10.1093/gji/ggy429
* Krischer, L., Megies, T., Barsch, R., Beyreuther, M., Lecocq, T., Caudron, C., & Wassermann, J. (2015). ObsPy: A bridge for seismology into the scientific Python ecosystem. *Computational Science & Discovery*, 8(1), 014003. https://doi.org/10.1088/1749-4699/8/1/014003
* Politis, D. N., & Romano, J. P. (1994). Large sample confidence regions based on subsamples under minimal assumptions. *The Annals of Statistics*, 22(4), 2031–2050. https://doi.org/10.1214/aos/1176325770





*****************************************************************************


