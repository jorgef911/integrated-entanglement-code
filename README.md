# Integrated entanglement and holographic entropy inequalities: code

Numerical code accompanying the preprint

J. F. Fraga, "Integrated entanglement and holographic entropy inequalities in multiqubit states", Preprints.org (2026). DOI: [article DOI].

## Purpose

The notebooks compute von Neumann entropies of pure multiqubit states and test them against holographic entropy inequalities. They implement the normalized integration measure

    Phi_norm = min over bipartitions X|X^c of S(X) / min(|X|, n - |X|)

and evaluate monogamy of mutual information (MMI) and the five-party cyclic inequality on state families (GHZ, W, graph, Haar, AME(6,2)), the census of all 32768 six-qubit graph states, an adversarial search at fixed Phi_norm >= t, and a perfect-tensor network on the {5,4} tiling. In the code, Phi_norm appears as E_norm and the literal measure min_X S(X) as E_min.

## Requirements

Python 3.9 or later with numpy, scipy, pandas and matplotlib (all preinstalled in Google Colab).

    pip install -r requirements.txt

## How to run

Each notebook is self-contained. Open it in Jupyter or Google Colab and run all cells in order. All random generators use the fixed seed 2026, so results are reproducible. Each notebook writes its CSV tables and figures to its own results folder in the working directory.

    jupyter nbconvert --to notebook --execute p35_mmi.ipynb
    python p35_bt.py
    python p35_summary_figure.py

The two revision notebooks need internet access: they download p35_threshold.py, p35_mmi.py and p35_network.ipynb from this repository, and the five-party facets from github.com/SergioHC95/Holographic-Entropy-Cone (Hernandez-Cuenca, Phys. Rev. D 100, 026004 (2019)).

Keep all files in the same folder: p35_bt.py and p35_summary_figure.py read p35_mmi.py and p35_threshold.py. In p35_network.ipynb, Cells 6 and 7 read the CSV file written by Cell 4.

## File-to-article map

| File | Content | Article section / table | Output folder |
|---|---|---|---|
| p35_mmi.ipynb | State families, MMI, SA/SSA checks, AME(6,2), optimization of E_min and E_norm | Sec. IV A, IV B; Table I | results_p35/ |
| p35_cyclic.ipynb | Five-party cyclic inequality, graph-model validation, MMI versus cyclic | Sec. IV C | results_p35_cyclic/ |
| p35_threshold.ipynb | Six-qubit population, 32768 graph-state census, adversarial search, violation frontier versus Phi_norm | Sec. IV D; Table II; Fig. 1 | results_p35_threshold/ |
| p35_network.ipynb | Perfect-tensor network on the {5,4} tiling: S(A) versus minimal cut, greedy wedges, Delta_t | Sec. V; Tables V and VI | results_p35_network/ |
| p35_bt.py | Recipe of Balduzzi and Tononi, Phi_BT with tie-breaking rules (a) and (b) | Sec. IV E; Tables III and IV | printed output |
| p35_summary_figure.py | Maximal violation versus relative integration, Phi_norm and Phi_BT/3 (33843 states) | Fig. 1 | summary_figure.pdf, common_population.csv |
| p35_revision_steps1to3.ipynb | Revision: recount of Phi_norm = 1 states; adversarial search (MMI, cyclic; 50 restarts per t); complete five-party holographic entropy cone (8 facet orbits) with adversarial search against two facets | Sec. IV C, IV D; Tables II, IV; Fig. 1 | results/ |
| p35_revision_step4.ipynb | Revision: distance to the minimal cut in the existing networks and in the 11-node network with loops (25 boundary qubits) | Sec. V; Table VI | results/ |
| p35_mmi.py, p35_threshold.py | Script versions of p35_mmi.ipynb and p35_threshold.ipynb, imported by the two scripts above | - | - |

## Citation

If you use this code, please cite the article and the software:

    Fraga, J. F. (2026). Code for "Integrated entanglement and holographic entropy
    inequalities in multiqubit states" (Version 1.1) [Software]. Zenodo.
    https://doi.org/10.5281/zenodo.25421541

Author: Jorge F. Fraga, Independent Researcher, San Gabriel, Ecuador. ORCID 0000-0002-5137-8543.

## License

MIT
