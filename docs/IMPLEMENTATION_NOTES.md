# Implementation notes

These notes state what a reader needs in order to reproduce the numbers of the paper from the scripts and that the paper does not state, or states in one clause. Script lines are given as `Script:line` for the files of `matlab/` in this repository (`Quadrotor` = `iSCD_MHE_Ex3_Quadrotor_v13.m`, `Sweep` = `iSCD_MHE_Ex3_Sweep_v04.m`, `VanDerPol` = `iSCD_MHE_Ex4_VanDerPol_v14.m`, `Reactor` = `iSCD_MHE_Ex5_Reactor_v10.m`). Log lines refer to the files of `logs/`.

## 1. Numbering

| Paper | Name in the scripts and logs | Prefix of the KEY lines |
|---|---|---|
| Example 1, sweep (Table 1) | "Example 3 sweep", `Ex3_Sweep` | `SWEEP.` |
| Example 1, Monte Carlo study (Table 2, Fig. 4) | "Example 3", `Ex3` | `EX3.` |
| Example 2 | "Example 4", `Ex4`, Part 3 | `EX4.` |
| Example 3 (Table 3, Fig. 5) | "Example 5", `Ex5` | `EX5.` |

The symbols of the scripts: `ell` is the horizon length, `rho_max` the iteration limit, `eps_tol` the termination tolerance, `P_reg` the inflation q_a of the arrival-cost recursion, `H_reg` the multiple of the identity that is added to the Hessian of the full QP, and `phi` the relaxation.

## 1a. The algorithm in the code

The table maps the steps of iSCD-MHE in Section 2 of the paper to lines of `matlab/iSCD_MHE_Ex5_Reactor_v10.m` (function `run_iscdmhe`). The other scripts have the same structure.

| Step | Paper | Lines of the reactor script |
|---|---|---|
| SCDC matrices A(x) and C of the reactor | (9), (10) | `Reactor:420` (`scdc_A`); C = [1 1] |
| Prior for x_1 from the initial estimate, and initial trajectory of window 1 | Sections 2.4 and 4 | `Reactor:531`, `Reactor:534` |
| Window length min{k, ell} and predicted estimate of x_k | Section 2.1, (24) | `Reactor:539`, `Reactor:540` |
| Matrices frozen along the linearization trajectory; H and g of the QP | (11), (14) to (17) | `Reactor:547`; function `reduced_qp` at `Reactor:755` |
| QP solution: `quadprog` with the box, or the linear system of Proposition 1 | (18) | `Reactor:549`, `Reactor:553` |
| Displacement, relaxation, and termination | (19), (20), (21) | `Reactor:556`, `Reactor:557`, `Reactor:567` |
| Estimate: last block of the final QP solution | (22) | `Reactor:574` |
| Arrival cost of the next window: vector, and matrix recursion with inflation | (26), (27), (28) | `Reactor:580`, `Reactor:579`; function `riccati_update` at `Reactor:793` |
| Initial trajectory of the next window: shift and projected prediction | (23), (24) | `Reactor:585`, `Reactor:586` |

## 2. Run of the paper

MATLAB R2023a Update 5 (9.14.0.2337262) on Windows, on a 3.40 GHz Intel Core i7-13700K processor, on 2026-12-12. Each Monte Carlo script calls `rng(42)` once at its start and, in each trial, draws the process disturbances by `chol(Q,'lower')*randn(n,K)` and then the measurement noise by `sqrt(R)*randn(1,K)`. All estimators of a trial use these draws. Solver options that the scripts do not set are the defaults of the release.

The reported execution time of an estimator is the mean, over the trials and over the time steps k >= ell, of the wall-clock time of one time step. One time step includes the assembly of the matrices, the calls of the solver, the update of the arrival cost, and, except at the last time step, the prediction of the initial trajectory of the next window.

## 3. Numerical details

| Item | What the code does | In the run of the paper |
|---|---|---|
| Factor c(z) of the SCDC matrices of Example 1 | For abs(z) < 1e-8, the script sets the factor to 1, its limit at z = 0 (`Quadrotor:489`, `Sweep:166`). For these z, the exact value of the factor differs from 1 by less than 4e-20, which is below the rounding unit of double precision. | not recorded |
| EKF covariance update | Standard form P = (I - K H) P^- (`Quadrotor:557`), not the Joseph form. | always |
| UKF | The scaled covariance is symmetrized before its Cholesky factor (`Quadrotor:578`), and the covariance is symmetrized after the measurement update (`Quadrotor:610`). If the Cholesky factorization fails, 1e-6 I is added (`Quadrotor:580`). If the innovation variance is below 1e-12, the gain is zero (`Quadrotor:608`). | symmetrization: always; the two branches: not recorded |
| Hessians of the QPs | The matrix H of the linear system of Proposition 1, which is half the Hessian of the reduced QP, is symmetrized as (H + H')/2 (`Quadrotor:779`, `Reactor:775`, `VanDerPol:611`). The Hessian of the full QP of the `quadprog` implementation of Example 1 is symmetrized, and 1e-8 I is added (`Quadrotor:734`). The paper states the addition. | always |
| Arrival-cost matrix | The updated matrix is symmetrized, and the inflation q_a I is added (`Quadrotor:788`, `Reactor:798`, `VanDerPol:446` and `VanDerPol:447`). In the scripts of Examples 1 and 3, the inflation is the variable `P_reg` (1e-5 and 0); in the script of Example 2, it is `pl`. | always |
| N-MHE of Example 1 | `fmincon` options: `Quadrotor:805` and the six lines after it. The Hessian of the cost is symmetrized, and 1e-8 I is added (`Quadrotor:842`); the paper states the addition. The constraint Jacobian is assembled as a sparse matrix (`Quadrotor:896`). For a growing window, the disturbance estimates start from zero (`Quadrotor:833`). | always |
| Failure of a solver | If `quadprog` returns a nonpositive exit flag or an empty solution, the window iteration stops and keeps the previous iterate (`Quadrotor:678`, `Reactor:550`). If `fmincon` returns a nonpositive exit flag, the N-MHE keeps its initial trajectory as the estimate (`Quadrotor:861`). | never taken: the logs report zero failures (`KEY EX3.nmhe.nfail`, `KEY EX3.mhe.nfail_qp`, `KEY EX5.*.nfail`) |
| `quadprog` in Example 1 | The script sets the algorithm `interior-point-convex` and no tolerance (`Quadrotor:633` and the line after it). The tolerances are the defaults of the release. Each call has an empty starting point. | always |
| Constrained QP of Example 3 | `quadprog` options: `Reactor:519` and the three lines after it. Each call has an empty starting point. The solution is projected onto the box (`Reactor:551`) before the displacement is computed. The paper states the options and the projection. | always |
| Line search of GN-MHE (sweep) | If the directional derivative is nonnegative, the step is zero (`Sweep:413`). | not recorded |
| Observability constant of Example 2 | If the bound of Proposition 4 is not positive, the script sets the constant to zero (`VanDerPol:399`). | not taken: the log reports a positive constant |

None of these details concerns a hypothesis of a result of the paper.

## 4. Where each number of the paper is in the logs

| Paper | Log | Lines |
|---|---|---|
| Table 1 (recovery times) | `iSCD_MHE_Ex3_sweep_output_matlab.txt` | the two tables at the top (sensor `tanh`, sensor `clip`) and the `KEY SWEEP.` lines. The GN-MHE columns of the paper are `gnj` (full steps) and `lsj` (line search) |
| Example 1, range of the true altitude; change of two recovery times for the iteration limit 1 (`mhe1`); `gn` and `ls` at 150 m | `iSCD_MHE_Ex3_sweep_output_matlab.txt` | heading lines of the two tables; `KEY SWEEP.*.mhe1.*`; rows of 150 m |
| Table 2 | `iSCD_MHE_Ex3_output_matlab.txt` | the `KEY EX3.` lines `rmse_z`, `rmse_zdot`, `rmsep_z`, `rmsep_zdot`, and `time_ms` for `ekf`, `ukf`, `nmhe`, `mhe` (`quadprog`), and `red` (linear solve). The block with the heading "Table 2" and a draft label prints the same values with four decimals |
| Example 1, first trial (times from which the altitude error stays within 2 m), exit flags | `iSCD_MHE_Ex3_output_matlab.txt` | `KEY EX3.trial1.*.t_stays_within_2m`, `KEY EX3.nmhe.nfail`, `KEY EX3.mhe.nfail_qp` |
| Example 1, iteration counts of the `quadprog` implementation | `iSCD_MHE_Ex3_output_matlab.txt` | growing windows: `KEY EX3.mhe.istar_growing_mean` and `KEY EX3.mhe.windows_all_istar_eq_rho`. Windows k >= ell: the line "all windows k >= ell" of the block "Iteration statistics of iSCD-MHE (quadprog)"; no KEY line holds this mean, which equals (`istar_first_mean` + 108 `istar_later_mean`)/109 |
| Example 2, floating-point values (error maxima, range of the bound, ratio, values for the inflations 1e4 and 0) | `iSCD_MHE_Ex4_output_matlab.txt` | block "Part 3" and the `KEY EX4.` lines, among them `EX4.floor0.*` and `EX4.floor1e4.*` |
| Example 2, bounds stated as verified | `checks/logs/example2_interval_check.log` | one line for each bound |
| Table 3 | `iSCD_MHE_Ex5_output_matlab.txt` | the `KEY EX5.` lines `rmse_pA`, `rmse_pB`, `rmsep_pA`, `rmsep_pB`, `min_pA`, `istar_all_mean`, `istar_all_max`, `misses_all`, and `time_ms` for `ekf`, `unc`, `uncr`, `con`, and `conr` (`r`: relaxation 2/3). The iteration columns count all 6,000 windows |
| Example 3, counts over the trials, displacement of the windows that reach the iteration limit, first trial | `iSCD_MHE_Ex5_output_matlab.txt` | `KEY EX5.conr.misses_growing`, `KEY EX5.conr.max_delta_of_misses_all`, `KEY EX5.*.trials_negative_pA`, `KEY EX5.*.trials_rmse_pA_gt_1`, the per-trial lines at the end, and the block "Trial 1" |
| Example 3, estimators with the matrices exchanged in the arrival-cost recursion | `iSCD_MHE_Ex5_output_matlab.txt` | `KEY EX5.gnc.*` (GN-MHE, constrained), `KEY EX5.conrj.*` (iSCD-MHE with the Jacobian in the recursion), `KEY EX5.gncs.*` (GN-MHE with the SCDC matrices in the recursion) |

The paper rounds lower bounds down and upper bounds up. Table entries are rounded to the nearest digit. Round from the KEY lines: the tables that the logs print are rounded once already, and a second rounding of 2.9350, 0.0905, or 0.0595 can differ in the last digit from the rounding of the KEY value.

## 4a. Known differences between the logs and the scripts

1. **Legacy labels.** The logs and the print statements of the scripts keep labels of earlier drafts: the example numbers 3, 4, and 5; the file name of a draft in line 4 of each log; the labels "(v13)" and similar in the first and last lines and in two headings; the table numbers in headings (the reactor log has a block "Table 2" and a block "Table 3", which together hold Table 3 of the paper); "(22)" for the arrival-cost recursion, which is (27) in the paper; and names in place of numbers in the Van der Pol log: "Theorem (coupled_iss)" is Theorem 2, "(xk_iss)" is (52), "(LO)" is (53), and "(gains)" is (45). The print statements are unchanged, such that a new run reproduces the logs.
2. **Reactor log, lines 74 to 78.** These lines of the archived log print active-bound counts "of 5100". The script counts over all 6,000 windows and prints "of 6000"; the run of 2026-12-22 (item 7) printed the same five counts (574, 574, 481, 574, 481) "of 6000". The denominator of the archived log is thus the number of windows k >= ell and not the number of windows that the counts cover. The paper does not report these counts.
3. **Sweep log, `mhe1`.** The 18 KEY lines `SWEEP.*.mhe1.windows_istar_eq_rho` are zero, because the script counts the windows with i* = 15 for all estimators, and the iteration limit of `mhe1` is 1. Each of the 109 windows k >= ell of `mhe1` ends at its limit. The recovery times are not affected.
4. **Quadrotor log, two lines with "all windows".** The lines "iSCD-MHE (reduced), all windows" and "Gauss-Newton MHE (reduced), all windows" are over the windows k >= ell.
5. **Figures.** The run of the paper placed the panels with the File Exchange function `tight_subplot`. The scripts in this repository place the panels at the same positions with `subplot('Position', ...)`.
6. **Times.** The execution times of a new run differ from the logs. In the run of 2026-12-22 on the machine of the paper, the mean execution times were 2.5 to 3.2 times those of the quadrotor log and 1.2 to 1.4 times those of the reactor log. The mean execution time of the N-MHE exceeded the sampling period of 50 ms in both runs.
7. **Run of 2026-12-22.** The four scripts of this repository were run with the MATLAB release and on the machine of the paper; comments were edited after this run. Each line of the four new logs equals the line of the archived log, except the run date, the lines that hold execution times or their ratios, and lines 74 to 78 of the reactor log (item 2). The two EPS files of this run equal the files of `figures/` except for the creation date.

## 5. Check scripts and MATLAB scripts

The scripts of `checks/` are independent replays. They differ from the MATLAB scripts in these points:

1. The interval check and the replay propagate the true trajectory of Example 2 through time step K + 1. The MATLAB script stops at K.
2. The interval check and the replay compute the observability constant of Example 2 from the rounded value 8.00079e-4 that the paper states. The MATLAB script uses the smallest eigenvalue in floating point.
3. The replay evaluates the factor c(z) at z = 0 exactly. The MATLAB scripts use the limit for abs(z) < 1e-8.
4. `compare_figures.py` compares the altitude and velocity curves of iSCD-MHE and N-MHE of Fig. 4 (not the third panel) and the curves of the constrained and unconstrained iSCD-MHE of Fig. 5, at k >= 1, with the two CSV files of `checks/data/`. The CSV files hold the estimates of a replay of these estimators in Python on the measurements of the first trials. The measurements were recovered from the figures of the paper: for Fig. 4 from the plotted measurements, and for Fig. 5 from the plotted EKF estimates. The script that wrote the CSV files is not in the repository. The script reads the curves at the coordinates of the two EPS files of `figures/` and does not apply to a figure with another layout.
5. The replay solves the box-constrained QPs of Example 3 by a projected Newton method and draws its random numbers with NumPy. The MATLAB script uses `quadprog` and `rng(42)`.
6. The replay of Example 1 has no `quadprog` implementation, no UKF, and no N-MHE, and it does not symmetrize the matrices.
