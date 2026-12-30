# Computer simulations in statistical mechanics

Solutions to the 13 problems of Chapter 16 of R. K. Pathria and P. D. Beale, *Statistical Mechanics* (3rd ed., Academic Press, 2011), by **Maria Candelaria San Martin** and **Thiago Corte**.

The chapter is about Monte Carlo and molecular dynamics. Each problem asks for a simulation and a comparison with a result that can be derived on paper. We wrote one notebook per problem, with the theory we needed, the simulation code, the comparison with an exact or published result, and a discussion of what we got. The notebooks are stored with their outputs, so they can be read here on GitHub without running anything.

<p align="center">
  <img src="figures/16_05_equation_of_state.png" width="46%" alt="Equation of state of hard disks: simulation, theory and reference data">
  <img src="figures/16_10_thermodynamics.png" width="50%" alt="Energy and specific heat of the two-dimensional Ising model">
</p>

## Problems

| | Problem | Method | Compared with |
|---|---|---|---|
| [16.1](notebooks/16_01_uniform_rng.ipynb) | Uniform random numbers | L'Ecuyer's combined generator, PCG64, two bad generators | Exact moments, pair and triplet histograms |
| [16.2](notebooks/16_02_gaussian_rng.ipynb) | Gaussian random numbers | Polar Box-Muller | Exact moments, one- and two-dimensional histograms |
| [16.3](notebooks/16_03_correlated_sequence.ipynb) | Correlated Gaussian sequence | Recursion with memory $\alpha$ | Exact variance, $\alpha^t$ decay, error of the mean |
| [16.4](notebooks/16_04_hard_rods_ring.ipynb) | Hard rods on a ring | Metropolis | Exact $g(x)$ and pressure for finite $N$ |
| [16.5](notebooks/16_05_hard_disks_2d.ipynb) | Hard disks | Metropolis | Henderson's equation, virial series, Kolafa and Rottner's data |
| [16.6](notebooks/16_06_hard_disks_gravity.ipynb) | Hard disks under gravity | Metropolis | Barometric law, hydrostatics, force balance at the walls |
| [16.7](notebooks/16_07_lennard_jones_md.ipynb) | Lennard-Jones fluid | Molecular dynamics (NVE) | Virial expansion, independent canonical Monte Carlo |
| [16.8](notebooks/16_08_lennard_jones_gravity.ipynb) | Lennard-Jones fluid under gravity | Molecular dynamics (NVE) | Equipartition at every height, force balance |
| [16.9](notebooks/16_09_ising_1d.ipynb) | Ising chain | Metropolis | Exact ring and infinite chain |
| [16.10](notebooks/16_10_ising_2d_metropolis.ipynb) | Two-dimensional Ising model | Metropolis | Kaufman's exact finite-lattice solution, Onsager |
| [16.11](notebooks/16_11_ising_2d_energy_distribution.ipynb) | Energy distribution of the Ising model | Wolff clusters, histogram reweighting | Beale's exact density of states |
| [16.12](notebooks/16_12_xy_1d.ipynb) | XY chain | Metropolis and Wolff clusters | Exact ring and infinite chain |
| [16.13](notebooks/16_13_xy_2d.ipynb) | Two-dimensional XY model | Metropolis, over-relaxation and Wolff clusters | Kosterlitz-Thouless theory, published high-precision values |

## Some results

Numbers in parentheses are the errors of the last digits.

| Quantity | Simulation | Reference |
|---|---|---|
| Hard rods, $N=12$, $nD=0.75$: $P/nkT$ | 3.7502(19) | 3.75, exact for this $N$ |
| Hard disks, $nD^2=0.6$ and 0.8: $P/nkT$ | 3.6635(27), 7.4758(62) | 3.6637, 7.4765 (Kolafa and Rottner) |
| Ising chain, $L=128$, $kT/J=0.5$: $C/Nk$ | 0.309(7) | 0.302, exact ring |
| Ising model, $32\times32$ at $T_c$: $C/Nk$, Wolff | 1.8417(46) | 1.8468, exact |
| XY chain, $N=128$, $kT/J=0.1$: $C/Nk$ | 0.530(2) | 0.5305, exact ring |
| XY model, Kosterlitz-Thouless temperature $kT_c/J$ from $L\ge32$ | 0.892(1) | 0.89294(8) (Hasenbusch) |

Some points that the notebooks discuss in detail: a generator can pass every test proposed in Problem 16.1 and still fail in triplets; the exact comparison for a simulation is the finite system, not the textbook limit; Metropolis alone gets trapped in one winding number in the XY chain and gives a wrong energy with reasonable-looking error bars; and the layers that hard disks form on the floor of a box under gravity shift the density profile far above them.

## Notes on the textbook

- Problem 16.5 gives $P/nkT=(1+\eta/8)/(1-\eta)^2$ as an approximate equation of state for hard disks. Henderson's equation has $\eta^2/8$. The printed form has the wrong second virial coefficient, and our simulation excludes it at every density.
- Problem 16.12 refers to Section 13.2, but the $n=2$ chain is solved in Section 13.3.

## Repository

```
notebooks/      one notebook per problem, with outputs
src/pathria16/  shared code
    stats.py      autocorrelation, correlation time, error bars, jackknife
    exact.py      exact and reference results
    plotting.py   figure style
tests/          checks of the shared code against enumeration, quadrature and the book
figures/        figures written by the notebooks
```

The simulation of each problem is written in its own notebook. Only the error analysis, the exact solutions and the plotting style are shared.

## Running it

Python 3.12 or later. From the root of the repository:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
pytest
jupyter lab notebooks
```

Each notebook takes between 20 seconds and about five minutes on one core, and all of them take about 25 minutes.

## Conventions

Reduced units are used everywhere: $k=1$, $J=1$ for the lattice models, $D$ and $\varepsilon$ as units of length and energy for the fluids. Error bars are one standard deviation. They include the correlation time as in eq. (16.1.2) of the book, or come from a block jackknife or from independent runs, and each notebook says which. The $\chi^2$ per point is the mean squared deviation in units of the error with no fitted parameters, so a correct simulation should give values around 1.

Every notebook uses fixed random seeds, and running it again with the versions of `requirements.txt` on the same kind of machine gives the same numbers. With other versions or processors the last digits of the floating point operations can change. Trajectories then diverge, and the averages agree only within the error bars.

## License and citation

The code is released under the [MIT License](LICENSE). To cite it, see [CITATION.cff](CITATION.cff). The book is not included here and the problems are described in our own words.
