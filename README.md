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

## Second review round (revision2/, version 1.2)

Notebook: revision2/p35_revision2.ipynb. Run all cells in one Kaggle session (CPU, internet on); the stored adversarial states and CSV files are read from revision2/results/.

| Result | Section / table | Cell | Runtime (Kaggle CPU) |
|---|---|---|---|
| Setup: Step 1 and Step 4 | - | Cell 0 | 20 min |
| Graph-state classes and vectors failing MMI, n = 4, 5, 6 | Sec. IV D (Fuentes et al.) | Task B | 1 min |
| Violation distributions, n = 6 population | Sec. IV D | Task C | < 1 min |
| MMI by n for GHZ, W, star, complete | Table I | Task D | < 1 min |
| Phi_norm optimization, n = 7, 8 | Sec. IV B | Task E1 | 50 min (over 10 min: run on Kaggle) |
| Haar Phi_norm statistics, n = 4 to 8 | Sec. II D, VI B | Task E2 | 3 min |
| Projected five-leg node Phi_norm | Sec. V (Partially integrated nodes) | Round 2 (R1) | < 1 min |
| Tree-network distances: GHZ, W, Haar nodes; pure vs noisy | Sec. V, Table VI | Round 2 (R3, R4) | 3 min |
| 1000-state Haar ensemble | Sec. IV D | Round 2 (R5) | < 1 min |
| 2000 random perturbations near AME(6,2) | Sec. IV D | Round 2 (O2) | < 1 min |
| Corrected Table II maxima, split by inequality, region sizes, K | Table II, Fig. 1, Theorem 1 discussion | Stored states cell | 3 min |
| Five-party facet maxima, Phi_norm >= 0.9 | Sec. IV C | Stored states cell | < 1 min |
| Convergence flags of the 1800 adversarial runs | Sec. IV D, Appendix | Convergence cell | < 1 min |
| Decay along paths from AME(6,2), exponent 1.47 to 1.51 | Sec. IV D | Convergence cell | < 1 min |
| t = 0.55 maximizer; 29 cyclic violators | Table II, Sec. IV C | Last cell | < 1 min |

Seeds: population 2026; Haar n = 4..8: 2026 + 10000 + n; n = 7, 8 optimization: 2026 + 3000 n + start; Haar ensemble: 2046; perturbations: 2026 + 30000; network nodes 2026 to 2028; random regions 2526. The adversarial states of Steps 2 and 3c (about 10 h on Kaggle) are stored in revision2/results/ and are not recomputed by this notebook.

## Citation

If you use this code, please cite the article and the software:

    Fraga, J. F. (2026). Code for "Integrated entanglement and holographic entropy
    inequalities in multiqubit states" (Version 1.1) [Software]. Zenodo.
    https://doi.org/10.5281/zenodo.25421541

Author: Jorge F. Fraga, Independent Researcher, San Gabriel, Ecuador. ORCID 0000-0002-5137-8543.

## License

MIT
