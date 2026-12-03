# Moiré graphene physics study (QAQM background)

Small, self-contained calculations for learning the physics behind the QAQM project:
twisted bilayer (TBG) and mirror-symmetric twisted trilayer graphene (TTG), continuum and
atomistic tight-binding.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The continuum scripts need only numpy, scipy and matplotlib. The atomistic scripts need pyqula.

## Scripts

| Script | What it computes | Runtime |
|---|---|---|
| `tbg_arpes.py` | TBG Bistritzer–MacDonald continuum model; unfolded ARPES A(k, ω) along K₁–K₂ for several twist angles; EDC vs angle | ~6 s |
| `tbg_flatband_density.py` | Real-space density of the two flat bands (AA localization) vs angle | ~3 s |
| `tbg_ipr.py` | Inverse participation ratio of flat and remote bands, and flat-band width, vs angle | ~20 s |
| `ttg.py` | TTG continuum model (top/bottom aligned, middle twisted, interlayer bias) | library |
| `ttg_heavy_fermion.py` | Continuum reproduction of Ramires & Lado Figs. 1(c–e) and 2 | ~20 s |
| `ttg_atomistic.py` | Atomistic (pyqula) reproduction of Figs. 1(c–e) and 2 at the best-fit parameters | ~25 min (`compute`) + ~5 min (`wgamma`), then `plot`, `plot_wgamma` |
| `scratch/pq_*.py` | Atomistic scans: Γ levels vs bias, valley labelling, (t⊥, β) parameter scans | 5–20 min each |

A LaTeX write-up of the physics motivation and all results is in [`docs/moire_study.pdf`](docs/moire_study.pdf) (source `docs/moire_study.tex`; build with `latexmk -pdf` in `docs/`).

## Key findings so far

- **TBG magic angle.** With ħv_F = 5.944 eV·Å and w₁ = 110 meV, the magic condition α ≈ 0.586 falls at θ ≈ 1.06°. On the 0.05° grid of `tbg_ipr.py`, the smallest central-band width is 2.2 meV at 1.10° (rigid, w₀ = w₁). The Dirac velocity follows the Bistritzer–MacDonald trend v*/v = (1 − 3α²)/(1 + 6α²).
- **Concentration on AA sites.** Flat-band states concentrate on AA sites (IPR at 1°: 2.8 rigid, 2.4 for w₀ = 0.8w₁, 1.5 chiral), but they stay extended Bloch states. The concentration keeps growing below the magic angle, while flatness peaks at it.
- **TTG continuum vs. Ramires & Lado, PRL 127, 026401.** The continuum model reproduces the bias-tuned flattening and the coexistence of localized and dispersive modes. It gives a single dip in W_Γ(V) instead of the paper's double dip.
- **Atomistic: the W_Γ double dip.** It is reproduced with t⊥ = 0.13t and β = 6 (θ = 1.61°, m₀ = 20), *if* W_Γ is defined as the gap in the middle of the 12-state flat-band manifold at Γ. The two dips are successive anticrossings: first of the two singlets, then of the two doublets. This definition is inferred; the paper defines W_Γ only via an inset. On a 0.01 bias grid (`ttg_atomistic.py wgamma`, `ttg_atomistic_fig1e.png`), the dips are at V = 0.66 and 0.76 (W/W₀ ≈ 0.05), the bump is at 0.72 (0.15), and W(1)/W₀ = 0.99. The paper's values, read by eye, are about 0.62/0.77 (0.12), 0.70 (0.25) and 1.15.
- **Atomistic Figs. 1(c,d) and 2 (`ttg_atomistic_fig1.png`, `ttg_atomistic_fig2.png`).**
  - Fig. 1(c,d) is reproduced qualitatively. At V = 0, flat bands sit at E ≈ 0 with a Dirac cone through them, and remote bands are at ±0.4 t⊥. At V = 0.6 t⊥, the bias mixes the cone into the flat manifold, and each band carries a definite valley.
  - In Fig. 2, the flat states are strongly concentrated on AA (LDOS(AA)/LDOS(AB) ≈ 22). The dispersive states at 0.015–0.06 t⊥ above the flat band are less concentrated (≈ 14; IPR ≈ 2.5 against ≈ 3.2) but still AA-peaked at this bias. So the contrast between localized and dispersive modes is weaker than in the paper's Fig. 2(c,d).
  - The LDOS maps use a 6×6 k-grid and are coarse.
- **Twist centre in pyqula.** pyqula twists about a C–C bond centre, which breaks exact C₃ symmetry. The resulting splittings are only about 10⁻⁶ t⊥ and are irrelevant here.

## References

- R. Bistritzer, A. H. MacDonald, PNAS 108, 12233 (2011).
- G. Tarnopolsky, A. J. Kruchkov, A. Vishwanath, PRL 122, 106405 (2019).
- A. Ramires, J. L. Lado, PRL 127, 026401 (2021), [arXiv:2102.03312](https://arxiv.org/abs/2102.03312).
- pyqula: https://github.com/joselado/pyqula
