# Model catalogue

This file records, for each model, the equations as implemented, the provenance of every constant, and what remains unverified. Sources marked P were read in the primary publication or the authors' code. Sources marked S are restatements in later publications. Entries marked R were recalled and not found in an accessible source.

Symbols: `a` inertial acceleration, `g` gravity pointing up, `f = g + a` specific force, `omega` angular velocity, `s` the Laplace variable, hats for internal-model quantities.

## 1. Dose models

### ISO 2631-1:1997 motion sickness dose value

`W_f(s) = H_h(s) H_l(s) H_t(s) H_s(s)` with

- `H_h = s^2 / (s^2 + sqrt(2) w1 s + w1^2)`, `f1 = 0.08 Hz`
- `H_l = w2^2 / (s^2 + sqrt(2) w2 s + w2^2)`, `f2 = 0.63 Hz`
- `H_t = w4^2 / (s^2 + (w4 / Q4) s + w4^2)`, `f4 = 0.25 Hz`, `Q4 = 0.86` (`f3` infinite)
- `H_s = (s^2 + (w5 / Q5) s + w5^2) / (s^2 + (w6 / Q6) s + w6^2)`, `f5 = 0.0625 Hz`, `Q5 = 0.80`, `f6 = 0.1 Hz`, `Q6 = 0.80`

`MSDV_z = sqrt(integral a_w^2 dt)` in m/s^1.5 and the percentage who may vomit is `K_m MSDV_z` with `K_m = 1/3`. The standard states validity for vertical motion from 0.1 to 0.5 Hz, exposures of 20 min to 6 h, and incidences up to 70 %.

Verification: `tests/test_iso2631.py` compares the magnitude response at the nominal band centres with the 24 tabulated one-third-octave factors. The largest deviation is 0.9 % and the median deviation 0.05 %, which is the rounding of the table. The table was transcribed without access to the standard document. It agrees with a table computed independently from the constants in Rimell and Mansfield (2007). A check of the 24 numbers against ISO 2631-1, Table 3 is open. The upward-step stage carries no extra gain factor (S: Rimell and Mansfield 2007 with errata), which is the form that reproduces the table.

Open: BS 6841:1987 is treated as identical. A gain constant of 1.024 mentioned for BS 6841 in one secondary source is not applied.

### Illness rating

`IR = MSDV_z / 50` on a scale from 0 (felt all right) to 3 (felt absolutely dreadful). S: restated in a KTH report on tilting trains, attributed to Lawther and Griffin (1987) and Griffin (1990).

### Horizontal weighting after Donohew and Griffin (2004)

The abstract of the paper describes an acceleration weighting for lateral oscillation that is flat from 0.0315 to 0.25 Hz and falls at 12 dB per octave from 0.25 to 0.8 Hz. `Wlat` realises this with two-pole Butterworth sections at 0.02 Hz (high-pass) and 0.25 Hz (low-pass). The closed form in the original thesis was not read. The preset applies the weighting to both horizontal axes and borrows `K_m` from the vertical standard.

### Net dose (Kufver and Förstberg 1999; Förstberg 2000)

`dN/dt = C_A A(t) - C_L N`, leakage time constant 12 min (S). The motion descriptor `A(t)` and `C_A` vary with the application. The preset uses the `W_f`-weighted acceleration magnitude and unit gain. One secondary source prints a discrete update whose leakage factor contradicts the continuous definition. The continuous definition is implemented.

### McCauley et al. (1976) incidence surface

`MSI = 100 Phi(z_a) Phi(z_t)`, `z_a = 2.128 log10 a - 9.277 log10 f - 5.809 (log10 f)^2 - 1.851`, `z_t = 1.134 z_a + 1.989 log10 t - 2.904`, with `a` the r.m.s. acceleration in g, `f` in Hz and `t` in minutes (R). The report (DTIC AD-A024709) could not be retrieved. The surface peaks at 0.16 Hz and agrees with the ISO 2631-1 prediction within 7 percentage points at 0.167 and 0.2 Hz for 0.5 to 2 m/s^2 r.m.s. and 2 h, which is the expected relation between two descriptions of the same experiments.

## 2. Subjective vertical conflict family

Common core (P: Liu et al. 2023; Wada and Bos 2025; reference code):

- Otolith: `f_s = f`. Canal: `omega_s = tau_a tau_d s^2 / ((tau_a s + 1)(tau_d s + 1)) omega`, or `tau_d s / (tau_d s + 1) omega` without adaptation.
- Sensed vertical: `dv_s/dt = (f_s - v_s) / tau - omega_s x v_s`, sensed acceleration `a_s = f_s - v_s`.
- Internal model with the same structure driven by `f_hat` and `omega_hat`, internal canal first order.
- Conflicts `Delta a = a_s - a_hat_s`, `Delta omega = omega_s - omega_hat_s`, `Delta v = v_s - v_hat_s`.
- Drive: `||Delta v||`.

Feedback variants (flags of `svc.SVC6DoF`):

| variant | `f_hat` | `omega_hat` |
|---|---|---|
| Bos and Bles 1998 | `K_vc integral Delta v` | none (translation only) |
| In3, Kamiji et al. 2007 | `K_a a + K_ac integral Delta a + K_vc integral Delta v` | `K_w omega + K_wc integral Delta omega` |
| IN1, Inoue et al. 2023 | `K_a a + K_ac Delta a + K_vc integral Delta v` | `K_w omega + K_wc Delta omega` |

For single-axis translation the conflict responds to specific force as

- Bos and Bles: `s / (tau s^2 + s + K_vc)`
- In3: `s / (tau s^2 + (1 + K_ac tau) s + K_vc)`
- IN1: `s / ((1 + K_ac) tau s^2 + s + K_vc)`

`tests/test_models.py` checks the simulated amplitudes against these expressions. The In3 denominator equals the linearised form printed by Irmak et al. (2023) for their subjective vertical model, which supports the assembled structure.

Parameters:

| preset | K_a | K_w | K_wc | K_ac | K_vc | tau | tau_d | tau_a | b | source |
|---|---|---|---|---|---|---|---|---|---|---|
| `svc_bos1998_msi` | 0 | 0 | n/a | 0 | 5 | 5 | n/a | n/a | 0.7 (R) | S: Wada 2021; Irmak et al. 2023 |
| `svc6dof_in3_msi` | 0.1 | 0.8 | 10 | 1.0 | 5 | 5 | 7 | none | 0.5 | S: Liu et al. 2022, Table I |
| `svc6dof_in1_msi` | 0.1 | 0.1 | 10 | 0.5 | 5 | 2 | 7 | 190 | 0.5 | P: `setSVCIN1Param.m` |
| `svc6dof_in1_omanhill_misc` | 0.1 | 0.1 | 10 | 0.5 | 5 | 2 | 7 | none | 1.9 | P: `setSVCIN1OmanHILLParam.m` |
| `svc_kotian2025_am0_misc` | 0 | 0 | 10 | 1 | 5 | 5 | 7 | none | n/a | P: Kotian et al. 2025, Table 2 |

Accumulation for the incidence presets: `MSI = P h / (tau_I s + 1)^2`, `h = (d/b)^2 / (1 + (d/b)^2)`, `P = 85 %`, `tau_I = 720 s`.

Open:

- The Hill constant of Bos and Bles (1998) is recalled as 0.7 m/s^2. The 6DoF successors use 0.5.
- The Bos and Bles response is lightly damped (damping ratio 0.1) with the listed constants. Whether the 1998 paper contains a further damping term is not verified.
- The In3 feedback equations are given as images in Wada and Bos (2025) and were assembled from text.
- One preprint prints the Hill function with exponent 1. Every other source and the reference code use 2.

### Integration scheme

The reference code advances the state with forward Euler at the sampling interval. For the IN1 constants the vertical loop has a natural frequency of 0.205 Hz and a damping ratio of 0.13. Forward Euler reduces the effective damping ratio by about `omega_n dt / 2`, which is 0.0065 at 100 Hz. At the resonance this raises the conflict amplitude by 5.0 % (`tests/test_svc_wada.py`). The library integrates with Runge-Kutta by default. The internal step is at most `max_step` (50 ms) and at most 2 divided by the fastest rate of the feedback loops, so that large gains within the fitting bounds do not make Runge-Kutta diverge. Forward Euler uses the same step, and the vertical loop also limits it to `1 / kvc`. Above `kvc` = 20 the Euler mode therefore needs a `max_step` below `1 / kvc`.

## 3. Oman-type accumulation

Structure (P: Irmak et al. 2022, Fig. 2 and Eq. 1; Inoue et al. 2024, Eq. 4): a slow path `u_s = K2 d / (tau2 s + 1)^2` and a fast path whose input is the product of drive and slow state, `u_f = K1 u_s d / (tau1 s + 1)^2`. Output `(u_s + u_f)^p` (`OmanPower`) or `u_s + u_f` after Hill saturation of the drive (`OmanHill`). For a constant drive `A` the `OmanPower` output settles at `(K2 A + K1 K2 A^2)^p`.

| preset | drive | K1 | K2 | tau1 | tau2 | p | source |
|---|---|---|---|---|---|---|---|
| `oman_irmak2022_misc` | acceleration amplitude, m/s^2 | 70.8 | 1 | 66.2 s | 502.4 s | 0.4 | P: group medians, Irmak et al. 2022 |
| `svc_kotian2025_am0_misc` | `||Delta v||` | 18 | 90 | 60 s | 420 s | 0.4 | P: AM0, Kotian et al. 2025 (K1 of the Car and Simulator dataset) |
| `svc6dof_in1_omanhill_misc` | Hill of `||Delta v||`, b = 1.9 | 5.97 | n/a | 23.9 s | 277 s | n/a | P: reference code, Inoue et al. 2025 |

Oman (1990) proposed time constants of about 1 and 10 min and an output exponent of 2 (S). His threshold term and gains are not given in accessible sources, so there is no `oman1990` preset.

`OmanHill` declares the search ranges of Inoue et al. (2025, Table 2) as fitting bounds (P): b 0 to 50 m/s^2, beta1 0 to 1000 s, beta2 0 to 7200 s and K 0 to 10, with beta1 < beta2. For fitting on a log scale the zero lower bounds become 1e-3 m/s^2, 1 s and 0.1. `beta1` declares `below="beta2"`, and fitting code has to impose that order. Leave-one-participant-out group fits without the order (`motion-sickness-benchmark`, four open datasets) end with beta1 > beta2 on three of the four datasets. The path driven by the conflict alone then becomes the faster one.

`OmanPower` declares the search ranges of Inoue et al. (2025, Table 2) for OmanAP as fitting bounds of `k1`, `tau1`, `tau2` and `p` (P). OmanAP is this structure with K2 = 1 and the exponent after the two paths. Its ranges are K 0 to 200, beta1 0 to 1000 s, beta2 0 to 7200 s and output exponent 0.1 to 5, with beta1 < beta2. For fitting on a log scale the zero lower bounds become 1e-2 and 1 s. `tau1` declares `below="tau2"`. Irmak et al. (2021, 2022) and Kotian et al. (2025) state no bounds in the main text. Every source gives the fast path the shorter time constant. Irmak et al. (2021) and Kotian et al. (2025) tie the slow time constant to 7 times the fast one. The group medians of Irmak et al. (2022) are 66.2 s and 502.4 s. No source gives a range for K2, and its bounds (1e-3 to 1e3) are unchanged. The OmanAP group fit of Inoue et al. ends at beta1 = 20.2 s and beta2 = 21.0 s (Table 4), next to the order constraint.

The previous bounds (K1 1e-2 to 1e4, tau1 2 to 1200 s, tau2 30 to 7200 s, p 0.1 to 3) had no source. Leave-one-participant-out group fits under them (`motion-sickness-benchmark`, K1, tau1, tau2 and p fitted with K2 = 1 and an output gain, four open datasets) end with tau1 > tau2 in 69 of 71 folds of three entrants. With the published ranges and the order, the training sum of squared errors of a fold rises by at most 0.75 %, and the mean held-out RMSE of every entrant changes by -0.009 to +0.003 rating units. The published ranges without the order let tau2 fall to 1 s on one dataset and raise its held-out RMSE by up to 0.013.

Open: the paper writes the slow path of OmanHILL as a first-order lag `u_s = u_i / (beta2 s + 1)` (Eq. 2). The reference code, and this library, integrate a second-order lag. Which of the two forms produced the group-averaged parameters of the paper (Table 4) is not verified.

Kotian et al. (2025) give one median K1 per dataset: 18 for Car and Simulator, 9 for NDRT Drive and 2 for Slalom Drive. `svc_kotian2025_am0_misc` uses 18.

Open: Kotian et al. tie the slow gain to the fast gain as `K2 = 5 K1`. Where the slow gain enters could not be read from their block diagram, and the Irmak placement is used.

## 4. Catalogued, not implemented

| model | reason |
|---|---|
| UniPG and UNIPG_SeMo (Braccesi and Cianetti 2011) | Equations not available in accessible sources. |
| Subjective vertical-horizontal conflict (Khalid, Turan and Bos 2011) | Equations not available in accessible sources. |
| Visual-vestibular SVC (Bos, Bles and Groen 2008) | Equations not available in accessible sources. |
| 6DoF-SVC with visual vertical (Liu, Inoue and Wada 2022, 2023) | Specified. Needs the frame of the visual vertical input clarified. |
| 3DoF-SVC with motion learning (Wada 2021) | Specified. Needs an autoregressive predictor of the specific force. |
| Multi-sensory observer model with sickness output (Irmak et al. 2023; Kotian et al. 2024) | Only linearised special cases could be read. |
| Observer-based symptom dynamics (Allred and Clark 2023, 2024) | Public code has no licence. Equations not read. |
| Road-vehicle regressions (Turner and Griffin 1999 and others) | Not accessed. |
| Aerospace variant of the Kamiji model (Petit 2024) | Parameter sets are in an earlier reference that was not accessed. |

A pull request that adds one of these with a test against a published value is welcome.
