# Physics

## The one idea that shapes everything

**This is not a ray tracer.** There are no secondary rays, no reflection, no refraction,
no recursion, no path tracing and no Monte Carlo integration in the core renderer.

At diagnostic X-ray energies (20–150 keV) the complex refractive index is
`n = 1 − δ + iβ` with `δ ~ 1e-6`. Refraction and specular reflection are physically
negligible at any geometry a clinical system can produce. Image formation is a **line
integral of attenuation** along straight rays from a source point to detector pixels.

Anyone who implements this with a recursive `trace(ray, depth)` function has misunderstood
the problem.

## Units

Enforced globally, without exception.

| Quantity | Unit |
|---|---|
| Length (scene, geometry) | mm |
| Energy | keV, 1 keV bins |
| Density ρ | g/cm³ |
| Mass attenuation μ/ρ | cm²/g (NIST convention) |
| Mass thickness Λ | g/cm² |
| Angle | **radians** internally, degrees in UI and JSON |
| Fluence Φ | photons/mm² |
| Air kerma | µGy |
| Tube current–time | mAs |

The conversion `Λ = ρ[g/cm³] · L[mm] / 10` lives in exactly one function,
`core.units.mass_thickness`, and is unit-tested. A stray factor of ten here is invisible
in a rendered image — it merely looks like a different exposure — while being
catastrophically wrong quantitatively.

## Image formation

For a source at **s** and detector pixel centre **d**(u,v), along ray L:

```
Signal(u,v) = Σ_E  Φ₀(E, θ) · (r₀/r)² · cos³γ · A_pix · η_abs(E) · E
                   · exp( − Σ_m (μ/ρ)_m(E) · Λ_m(u,v) )
```

### The three cosines

`cos³γ` is not one effect. It is three, and the code applies each at its physical origin
rather than as a single power, because writing `cos**3` hides which factor is which and
makes the classic cos²-vs-cos³ error invisible:

1. **cos γ** — the inverse-square law along the *oblique* ray rather than the axial one.
2. **cos γ** — the pixel's projected area as seen by the beam.
3. **1/cos γ** — the *longer* path through the detector's active layer, which raises
   absorption efficiency and partly cancels the other two. This one lives inside
   `η_abs`, not in the geometric prefactor.

Getting this wrong produces a subtle, plausible-looking radial error that no visual
inspection will catch. Validation test V8 checks the whole assembly against the closed
form.

### Detector absorption

```
η_abs(E) = 1 − exp( −μ_det(E) · t_det / cos γ )
```

Multiplication by `E` makes the detector **energy-integrating**, which is the default. A
photon-counting detector weights every absorbed photon equally; set
`photon_counting=True` (and note that this changes the noise as well as the signal — see
Swank below).

## Attenuation data

All `μ/ρ` values come from the shipped NIST-derived tables. **No coefficient in this
project is invented or recalled from memory.**

For a compound of mass fractions `w_i`, the mixture rule is exact for photon
cross-sections:

```
(μ/ρ)_compound(E) = Σ_i w_i · (μ/ρ)_i(E)
```

Interpolation is linear in `log E` vs `log(μ/ρ)`, because attenuation is close to a power
law between absorption edges. **Interpolation across an absorption edge is forbidden.**
The iodine K edge at 33.17 keV is a factor-5.5 discontinuity; smoothing through it
destroys exactly the contrast mechanism that makes iodine a contrast agent. The shipped
tables therefore keep the raw NIST nodes with an explicit per-node segment index, and
every interpolation happens within a single segment.

## Beam hardening

**Not implemented as an effect.** It emerges from the polychromatic sum: low-energy
photons are preferentially removed, so the transmitted mean energy rises with mass
thickness. `SpectralResult.mean_transmitted_energy_kev` exists solely so validation test
V7 can confirm that it does, and to expose it as an optional AOV.

If beam hardening ever appears as a tunable "effect" parameter, something has gone wrong.

## Overlap resolution

Along a ray, at any point in space the effective material is that of the
**highest-priority object containing that point**. Not the sum of the objects, not the
nearest surface — the highest priority.

This makes nested anatomy trivial: `body(0) ⊃ lung(10) ⊃ nodule(20)` needs no boolean
geometry and no watertight nesting hierarchy. It is also the standard approach in Monte
Carlo transport codes, so it will be familiar to reviewers.

Mesh intervals come from an all-hits BVH traversal followed by a sorted interval sweep;
volumes participate with their own priority (below meshes by default, so an implant mesh
correctly overrides CT voxels). Validation tests V10 and V11 verify that neither
mechanism double-counts.

## Source non-idealities

### Heel effect

X-rays are produced at depth inside the anode and must escape through it, so the escape
path — and therefore the attenuation — depends on emission angle:

```
d(θ) = t_f / sin(α − θ)
T_heel(E, θ) = exp( − (μ/ρ)_W(E) · ρ_W · [ d(θ) − d(0) ] )
```

**The heel effect hardens the beam.** `T_heel` is energy-dependent, so the anode side of
the field is not merely dimmer, it is also more penetrating. A multiplicative intensity
ramp applied to the final image misses this entirely, which is why the model belongs in
the spectral pass, evaluated per energy bin.

The user-facing parameter is "anode-side intensity at field edge (%)", default 75%;
`t_f` is solved from it numerically at configuration time.

### Focal spot

Real focal spots are not uniform squares. Electron optics concentrate current toward the
edges of the spot along the cathode–anode axis, giving a **bimodal (double-Gaussian)**
distribution along that axis and roughly a single Gaussian across it.

Two blur modes:

* **fast** — convolve the Pass-B *intensity* with the spot distribution scaled by one
  effective magnification. Approximate: the blur is genuinely depth-dependent and this
  collapses the object to a single plane.
* **accurate** — supersample the spot with N stratified source positions and average.
  Costs N × Pass A, and is exact up to the sampling.

Both act on **intensity**, never on Λ (see below).

### Off-focus radiation

Electrons backscattering off the anode land elsewhere on the target and produce a broad,
low-amplitude halo:

```
I_total = I_primary + k_off · (I_primary ⊛ G_wide)
```

with `k_off ≈ 0.03–0.10` and σ ≈ 10–30 mm at the detector. This is **phenomenological**.
It correctly reduces edge contrast and puts signal outside the collimated field, both of
which are real features of clinical radiographs — which is why collimation must be
modelled for it to be visible at all.

## Detector

The chain order in `detector/response.py` **is** the physics and must not be rearranged.
Two orderings in particular are deliberate:

* **MTF is applied after quantum noise.** Scintillator light spread blurs the noise as
  well as the signal, which is why real radiographs have *correlated* noise. Blurring
  first and adding white noise afterwards is the common shortcut and produces a visibly
  wrong — too grainy, too white — texture.
* **Electronic noise is applied after the MTF**, for the opposite reason: readout noise is
  generated per pixel and is genuinely uncorrelated.

### Swank-limited noise

For a polychromatic *energy-integrating* detector the variance is not simply Poisson on
the photon count: each photon contributes a different amount of signal, so the variance is
inflated by the spread of the energy-deposition distribution. The effective quanta are

```
N_eff = ( Σ_E n(E) E )² / ( Σ_E n(E) E² )
```

and the relative variance of the signal is `1/N_eff`. An additional Swank factor
`A_S ∈ (0,1]` (default 0.85 for CsI) accounts for conversion-gain fluctuation.

A photon-counting detector has no such penalty — `N_eff` reduces to the photon count —
which is why switching that flag must change the noise model and not only the signal.

Above `N_eff = 50` the Gaussian approximation is used; below it, an actual Poisson variate
is sampled. The threshold matters: a Gaussian in the very-low-count regime produces
negative pixel values, which then survive the log transform as NaNs.

## The two rules that are easy to violate

Both follow from `exp` not commuting with convolution.

1. **Never blur Λ.** Focal-spot blur, detector MTF and off-focus radiation are linear in
   *intensity*, not in mass thickness. Blurring Λ and then exponentiating gives a
   different — and wrong — answer than exponentiating and then blurring. All blurring
   happens downstream of the spectral pass.

2. **Never store a per-pixel attenuation coefficient.** Store Λ and evaluate the spectrum.
   A single "effective μ" per pixel cannot reproduce beam hardening, cannot respond to a
   filtration change, and quietly discards the entire reason for the two-pass design.

Averaging Λ across *sub-samples of the same pixel* or across *supersampled source
positions* is a different operation and is legitimate: those are genuinely different rays,
not a spatial filter applied to one ray set.

## References

* J. H. Hubbell and S. M. Seltzer, *Tables of X-Ray Mass Attenuation Coefficients*,
  NIST SRD 126 (1995, updated 2004).
* ICRU Report 44, *Tissue Substitutes in Radiation Dosimetry and Measurement* (1989).
* G. Poludniowski, A. Omar, R. Bujila, P. Andreo, "SpekPy v2.0 — a software toolkit for
  modeling x-ray tube spectra", *Med Phys* 48(7):3630–3637 (2021).
* R. Bujila, A. Omar, G. Poludniowski, "A validation of SpekPy", *Phys Med* 75:44–54 (2020).
* R. L. Siddon, "Fast calculation of the exact radiological path for a three-dimensional
  CT array", *Med Phys* 12(2):252–255 (1985).
* R. K. Swank, "Absorption and noise in x-ray phosphors", *J Appl Phys* 44:4199 (1973).
* W. Schneider, T. Bortfeld, W. Schlegel, "Correlation between CT numbers and tissue
  parameters needed for Monte Carlo simulations of clinical dose distributions",
  *Phys Med Biol* 45:459 (2000).
