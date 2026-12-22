% =========================================================================
% iSCD_MHE_Ex5_Reactor_v10.m
%
% Example 3 of the paper (gas-phase batch reactor 2A -> B of Section 6 of
% the technical report 2002-03 of Haseltine and Rawlings, 2003; the
% constrained estimators restrict both pressures to [0, 10] atm):
%   M. Kamaldar, "Jacobian-Free Moving-Horizon Estimation via Iterated
%   State- and Control-Dependent Quadratic Programs."
% Generates Table 3, Fig. 5 (reactor_constrained.eps), and the numbers of
% the text of Example 3.
%
% The file name, the log, and the KEY names keep the example number of an
% earlier draft ("Ex5", "Example 5"). README.md has the map to the paper.
%
% Requires : MATLAB with the Optimization Toolbox (quadprog, constrained
%            estimators only). The results of the paper are from MATLAB
%            R2023a Update 5.
% Produces : reactor_constrained.eps
%            iSCD_MHE_Ex5_output_matlab.txt, the log of the results, with
%            machine-readable KEY lines.
%
% Part 1: Monte Carlo study (100 trials) for the relaxation phi = 1 and
% phi = 2/3, unconstrained and constrained, and Gauss-Newton variants.
% Part 2: noise-free first full window (fixed points of the unconstrained
% iteration). The paper does not report Part 2.
%
% The labels "Jacobian in (22)" and "SCDC in (22)" of the log refer to the
% arrival-cost recursion, which is (27) in the paper.
%
% Index convention (same as the paper):
%   x_{k+1} = f(x_k) + w_k,   y_k = h(x_k) + v_k,   x = [p_A; p_B],
%   X(:,k+1) = x_k for k = 0,...,K,    Y(k) = y_k for k = 1,...,K.
% =========================================================================
clear; clc; close all;
rng(42);

%% ---- User settings -----------------------------------------------------
nMC      = 100;
save_fig = true;
fig_name = 'reactor_constrained';
log_name = 'iSCD_MHE_Ex5_output_matlab.txt';

%% ---- Figure style (edit here) -------------------------------------------
fs       = 10;                 % font size (pt)
fs_leg   = 8;                  % legend font size (pt)
fig_size = [3.5 3.0];          % figure width and height (in)
sty.true = {'-',  'Color',[0.00 0.00 0.00], 'LineWidth',1.2};
sty.con  = {'-',  'Color',[0.47 0.67 0.19], 'LineWidth',1.4};
sty.ekf  = {'--', 'Color',[0.85 0.33 0.10], 'LineWidth',1.2};
sty.unc  = {'-.', 'Color',[0.49 0.18 0.56], 'LineWidth',1.2};

%% ---- Model ------------------------------------------------------------------
par.Ts = 0.1;                  % sampling period (min)
par.kr = 0.16;                 % reaction-rate constant (1/(min atm))
par.predict_prior = true;      % true (paper): prior for x_0 predicted to x_1; false: xbar_1 = xhat_0, P_1 = P_0
n = 2;  K = 60;                % 60 steps (6 min)

Q = 1e-4 * eye(2);
R = 1e-2;

ell     = 10;
rho_max = 15;
eps_tol = 1e-6;
P_reg   = 0;                   % added to the arrival-cost covariance
phi_r   = 2/3;                 % relaxation parameter of the relaxed runs (phi = 1: no relaxation)
lb = [0; 0];  ub = [10; 10];   % constraint polytope P = [0,10] x [0,10]

x0_true = [3; 1];
x0_hat  = [0.1; 4.5];
P0      = 36 * eye(2);

%% ---- Monte Carlo --------------------------------------------------------------
% unc, con : phi = 1 (no relaxation);  uncr, conr : phi = phi_r (relaxed iteration)
names  = {'ekf','unc','con','uncr','conr','gnu','gnc','conrj','gncs'};
labels = {'EKF','Unconstrained, phi = 1','Constrained, phi = 1', ...
          sprintf('Unconstrained, phi = %.4f', phi_r), sprintf('Constrained, phi = %.4f', phi_r), ...
          'GN-MHE, unconstrained', 'GN-MHE, constrained', ...
          'Constrained, phi = 2/3, Jacobian in (22)', 'GN-MHE, constrained, SCDC in (22)'};
mhe    = {'unc','con','uncr','conr','gnu','gnc','conrj','gncs'};
idx = ell:K;
for q = 1:numel(names)
    RMSE.(names{q})  = nan(nMC, n);  RMSEP.(names{q}) = nan(nMC, n);
    MINPA.(names{q}) = nan(nMC, 1);
    TIME.(names{q})  = nan(nMC, 1);
end
for q = 1:numel(mhe)
    ITER.(mhe{q}) = nan(nMC, K);  DFIN.(mhe{q}) = nan(nMC, K);
    CNT.(mhe{q})  = struct('nfail',0, 'nact',0, 'nact_qp',0, 'nact_qp1',0, 'nqp',0);
end

fprintf('Running %d Monte Carlo trials...\n', nMC);
for mc = 1:nMC
    [X, Y] = simulate_reactor(x0_true, K, Q, R, par);

    o.ekf  = run_ekf(x0_hat, P0, Y, Q, R, K, par);
    o.unc  = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, [], [], 1, 'scdc', 'same');
    o.con  = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, lb, ub, 1, 'scdc', 'same');
    o.uncr = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, [], [], phi_r, 'scdc', 'same');
    o.conr = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, lb, ub, phi_r, 'scdc', 'same');
    o.gnu  = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, [], [], 1, 'gn', 'same');
    o.gnc  = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, lb, ub, 1, 'gn', 'same');
    o.conrj = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, lb, ub, phi_r, 'scdc', 'jac');
    o.gncs  = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, lb, ub, 1, 'gn', 'scdc');

    for q = 1:numel(names)
        E = X(:, idx+1) - o.(names{q}).x(:, idx);
        RMSE.(names{q})(mc,:) = sqrt(mean(E.^2, 2))';
        MINPA.(names{q})(mc)  = min(o.(names{q}).x(1, idx));
        Ep = X(:, idx+1) - o.(names{q}).xp(:, idx);
        RMSEP.(names{q})(mc,:) = sqrt(mean(Ep.^2, 2))';
        TIME.(names{q})(mc)   = mean(o.(names{q}).t(idx));
    end
    for q = 1:numel(mhe)
        m = mhe{q};
        ITER.(m)(mc,:) = o.(m).iters;  DFIN.(m)(mc,:) = o.(m).dfinal;
        CNT.(m).nfail    = CNT.(m).nfail    + o.(m).nfail;
        CNT.(m).nact     = CNT.(m).nact     + o.(m).nact;
        CNT.(m).nact_qp  = CNT.(m).nact_qp  + o.(m).nact_qp;
        CNT.(m).nact_qp1 = CNT.(m).nact_qp1 + o.(m).nact_qp1;
        CNT.(m).nqp      = CNT.(m).nqp      + o.(m).nqp;
    end

    if mc == 1, X1 = X; o1 = o; end              % trial shown in the figure
    if mod(mc,10) == 0, fprintf('  trial %d of %d\n', mc, nMC); end
end

%% ---- Part 2: noise-free first window (no random numbers) ------------------------
fw = first_window_study(x0_true, x0_hat, P0, Q, R, ell, eps_tol, par, [1, phi_r], lb, ub);

%% ---- Output ----------------------------------------------------------------------
if exist(log_name,'file'), delete(log_name); end
diary(log_name);
fprintf('\n===== BEGIN iSCD-MHE EXAMPLE 5 OUTPUT (v10) =====\n');
fprintf('script: %s.m\n', mfilename);
fprintf('paper: iSCD_MHE_journal_v41.tex, Example 5\n');
fprintf('run date: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
if exist('OCTAVE_VERSION','builtin'), plat = 'GNU Octave'; else, plat = 'MATLAB'; end
fprintf('platform: %s %s on %s\n', plat, version, computer);
fprintf('random numbers: rng(42) at the start of the script\n');
A0p = scdc_A(x0_hat, par);  P1p = A0p*P0*A0p' + Q;
fprintf('par.predict_prior = %d; the prediction step changes xbar_1 by %.3e atm and P_1 by %.3e (norm, relative to P_0)\n', ...
        par.predict_prior, norm(f_dynamics(x0_hat, par) - x0_hat), norm(P1p - P0)/norm(P0));
fprintf('nMC = %d, K = %d, ell = %d, rho = %d, eps = %g, Ts = %g min, kr = %g, P_reg = %g, phi_r = %.6f\n', ...
        nMC, K, ell, rho_max, eps_tol, par.Ts, par.kr, P_reg, phi_r);

fprintf('\n--- Table 2 ---\n');
fprintf('RMSE: mean over the trials of the per-trial RMSE over k >= ell.\n');
fprintf('min pA: minimum of the estimate of p_A over k >= ell and over the trials.\n');
fprintf('%-28s %9s %9s %10s %9s %7s %10s %9s %9s\n', 'Method', 'pA (atm)', 'pB (atm)', ...
        'min pA', 'mean i*', 'max i*', 'time (ms)', 'std pA', 'std pB');
for q = 1:numel(names)
    r = RMSE.(names{q});
    if isfield(ITER, names{q})
        it = ITER.(names{q})(:, idx);  s_it = sprintf('%9.2f %7d', mean(it(:)), max(it(:)));
    else
        s_it = sprintf('%9s %7s', '---', '---');
    end
    fprintf('%-28s %9.4f %9.4f %10.4f %s %10.4f %9.4f %9.4f\n', labels{q}, ...
            mean(r(:,1)), mean(r(:,2)), min(MINPA.(names{q})), s_it, ...
            1e3*mean(TIME.(names{q})), std(r(:,1)), std(r(:,2)));
end

fprintf('\n--- Table 3 (v61): predicted estimates and all windows ---\n');
fprintf('RMSE of the predicted estimates (last block of the initial trajectory; EKF: predicted mean) over k >= ell\n');
for q = 1:numel(names)
    rp = RMSEP.(names{q});
    fprintf('%-28s  pred pA %9.4f  pred pB %9.4f\n', labels{q}, mean(rp(:,1)), mean(rp(:,2)));
end
for q = 1:numel(mhe)
    m = mhe{q};  ita = ITER.(m);  da = DFIN.(m);  missa = (ita == rho_max) & (da >= eps_tol);
    fprintf('%-28s  all windows k = 1..K: mean i* %.2f, max %d, misses %d of %d (k < ell: %d)\n', labels{q+1}, ...
            mean(ita(:)), max(ita(:)), sum(missa(:)), numel(ita), sum(sum(missa(:,1:ell-1))));
end

fprintf('\n--- Counts over the %d trials ---\n', nMC);
for q = 1:numel(names)
    fprintf('%-28s: trials with a negative estimate of p_A at some k >= ell = %d; trials with RMSE of p_A > 1 atm = %d\n', ...
            labels{q}, sum(MINPA.(names{q}) < 0), sum(RMSE.(names{q})(:,1) > 1));
end
for q = 1:numel(mhe)
    m = mhe{q};  it = ITER.(m)(:, idx);  d = DFIN.(m)(:, idx);  lab = labels{q+1};
    fprintf('%-28s: windows with i* = rho: %d of %d; first window mean i* = %.2f; last step k with i* = rho in some trial: %d\n', ...
            lab, sum(it(:) == rho_max), numel(it), mean(ITER.(m)(:,ell)), ...
            max([0, find(any(ITER.(m) == rho_max, 1), 1, 'last')]));
    if any(it(:) == rho_max)
        fprintf('%-28s: displacement at termination in the windows with i* = rho: median = %.2e, max = %.2e; windows with i* = rho and displacement >= eps: %d\n', ...
                lab, median(d(it == rho_max)), max(d(it == rho_max)), sum(d(it == rho_max) >= eps_tol));
    end
    fprintf('%-28s: mean over the trials of i* at k = ell,...,K:', lab);
    fprintf(' %.1f', mean(ITER.(m)(:,idx),1));  fprintf('\n');
end
for q = [2 4 6 7 8]
    m = mhe{q};
    fprintf('%-28s: windows whose final iterate has an active bound = %d of %d; QPs whose solution has an active bound = %d of %d (%d of them in the first window k = ell); quadprog exit flag <= 0 in %d QPs\n', ...
            labels{q+1}, CNT.(m).nact, numel(ITER.(m)), CNT.(m).nact_qp, CNT.(m).nqp, CNT.(m).nact_qp1, CNT.(m).nfail);
end
gu = MINPA.unc >= 0;  ge = MINPA.ekf >= 0;
fprintf('trials in which the unconstrained (phi = 1) estimate of p_A stays nonnegative for k >= ell: %d; RMSE [pA pB] over these trials: unconstrained [%.4f %.4f], constrained [%.4f %.4f]\n', ...
        sum(gu), mean(RMSE.unc(gu,:),1), mean(RMSE.con(gu,:),1));
fprintf('trials in which the EKF estimate of p_A stays nonnegative for k >= ell: %d; RMSE [pA pB] over these trials: EKF [%.4f %.4f], constrained [%.4f %.4f]\n', ...
        sum(ge), mean(RMSE.ekf(ge,:),1), mean(RMSE.con(ge,:),1));
fprintf('a bound is counted as active if the solution is within 1e-6 atm of it\n');

fprintf('\n--- Constants quoted in the text ---\n');
fprintf('prior total pressure = %.2f atm, true initial total pressure = %.2f atm\n', ...
        sum(x0_hat), sum(x0_true));
fprintf('true p_A at k = K (noise-free model) = %.4f atm\n', noise_free_pA(x0_true, K, par));

fprintf('\n--- Trial 1 (shown in the figure) ---\n');
for q = 1:numel(names)
    xe = o1.(names{q}).x;
    fprintf('%-28s: min over k >= ell of pA estimate = %.4f; estimate at k = ell: [%.4f; %.4f]; at k = K: [%.4f; %.4f]\n', ...
            labels{q}, min(xe(1,idx)), xe(1,ell), xe(2,ell), xe(1,K), xe(2,K));
end
fprintf('true state at k = ell: [%.4f; %.4f]; at k = K: [%.4f; %.4f]\n', ...
        X1(1,ell+1), X1(2,ell+1), X1(1,K+1), X1(2,K+1));
for q = 1:numel(mhe)
    fprintf('displacements of the first window, %-28s:', labels{q+1});
    fprintf(' %.2e', o1.(mhe{q}).delta_first);  fprintf('\n');
end
fprintf('initial trajectory of the first window (EKF), p_A: unprojected min = %.4f\n', min(o1.ekf.x(1,1:ell-1)));

fprintf('\n--- Part 2: noise-free first window k = ell (deterministic) ---\n');
fpn = {'fixed point 1 (from the true trajectory)', 'fixed point 2 (from the EKF initial trajectory)'};
for q = 1:2
    c = fw.fp(q);
    fprintf('%s: |M(x) - x| = %.2e; p_A blocks in [%.4f, %.4f] atm; max_j |x_j - xtrue_j| = %.4e atm; sqrt(J) = %.4e\n', ...
            fpn{q}, c.res, c.pA_min, c.pA_max, c.err, c.sqrtJ);
    fprintf('   G = H^{-1}(Gamma^T W F'' + S): |I - G - DM_num| = %.2e (DM_num: central differences of M, step 1e-6); |S| = %.4e; kappa_S*sqrt(J) = %.4f\n', ...
            c.DM_err, c.normS, fw.kS*c.sqrtJ);
    fprintf('   eigenvalues of G: max |imag| = %.2e; real parts sorted:', c.eig_imag);
    fprintf(' %.4f', c.eigG);  fprintf('\n');
    fprintf('   largest real part = %.4f; the other real parts lie in [%.4f, %.4f]; bound of statement iv) = %.4f\n', ...
            c.eigG(end), c.eigG(1), c.eigG(end-1), c.phi_max);
    for r = 1:numel(fw.phi)
        fprintf('   phi = %.4f: spectral radius of I - phi*G = %.4f\n', fw.phi(r), c.sprad(r));
    end
end
fprintf('distance between the two fixed points = %.4f\n', fw.fp_dist);
runs = {'unconstrained iteration from the EKF initial trajectory', ...
        'constrained iteration from the projected initial trajectory'};
for q = 1:2
    for r = 1:numel(fw.phi)
        c = fw.run(q, r);
        fprintf('%s, phi = %.4f: ', runs{q}, fw.phi(r));
        if isnan(c.its)
            fprintf('displacement >= eps after %d iterations (last displacement %.2e)', fw.cap, c.dlast);
        else
            fprintf('displacement < eps at iteration %d', c.its);
        end
        fprintf('; displacement after %d iterations = %.2e; mean ratio of successive displacements over the last 10 iterations = %.4f; distance of the last QP solution to fixed point 1 = %.2e, to fixed point 2 = %.2e', ...
                fw.n15, c.d15, c.ratio, c.dist(1), c.dist(2));
        if q == 2, fprintf('; QPs with an active bound = %d, quadprog exit flag <= 0 in %d QPs', c.nact, c.nfail); end
        fprintf('\n');
    end
end
fprintf('EKF initial trajectory, p_A blocks: min = %.4f, max = %.4f atm\n', fw.traj0_pA(1), fw.traj0_pA(2));
gnl = {'Gauss-Newton from the true trajectory', 'Gauss-Newton from the EKF initial trajectory'};
for q = 1:2
    c = fw.gn(q);
    fprintf('%s, phi = 1: displacement < eps at iteration %d; sqrt(J) = %.6f; |gradient| = %.2e; p_A blocks in [%.4f, %.4f] atm; max_j |x_j - xtrue_j| = %.4e atm; max block distance to fixed point 1 = %.4e, to fixed point 2 = %.4e atm\n', ...
            gnl{q}, c.its, c.sqrtJ, c.grad, c.pA(1), c.pA(2), c.err, c.dfp(1), c.dfp(2));
end
fprintf('gradient norm |F''^T W F| at fixed point 1 = %.4e\n', fw.grad_fp1);

fprintf('\n--- Machine-readable results (KEY name = value) ---\n');
kv('EX5.nMC', nMC);  kv('EX5.K', K);  kv('EX5.ell', ell);  kv('EX5.rho', rho_max);  kv('EX5.phi_r', phi_r);
kv('EX5.windows_per_estimator', nMC*numel(idx));
for q = 1:numel(names)
    nm = names{q};
    kv(['EX5.' nm '.rmsep_pA'], mean(RMSEP.(nm)(:,1)));  kv(['EX5.' nm '.rmsep_pB'], mean(RMSEP.(nm)(:,2)));
end
for q = 1:numel(mhe)
    m = mhe{q};  ita = ITER.(m);  da = DFIN.(m);  missa = (ita == rho_max) & (da >= eps_tol);
    kv(['EX5.' m '.istar_all_mean'], mean(ita(:)));  kv(['EX5.' m '.istar_all_max'], max(ita(:)));
    kv(['EX5.' m '.misses_all'], sum(missa(:)));  kv(['EX5.' m '.misses_growing'], sum(sum(missa(:,1:ell-1))));
    if any(missa(:)), kv(['EX5.' m '.max_delta_of_misses_all'], max(da(missa))); end
end
kv('EX5.windows_all_per_estimator', nMC*K);
for q = 1:numel(names)
    nm = names{q};  r = RMSE.(nm);
    kv(['EX5.' nm '.rmse_pA'], mean(r(:,1)));  kv(['EX5.' nm '.rmse_pB'], mean(r(:,2)));
    kv(['EX5.' nm '.std_pA'],  std(r(:,1)));   kv(['EX5.' nm '.std_pB'],  std(r(:,2)));
    kv(['EX5.' nm '.min_pA'],  min(MINPA.(nm)));
    kv(['EX5.' nm '.time_ms'], 1e3*mean(TIME.(nm)));
    kv(['EX5.' nm '.trials_negative_pA'], sum(MINPA.(nm) < 0));
    kv(['EX5.' nm '.trials_rmse_pA_gt_1'], sum(r(:,1) > 1));
end
for q = 1:numel(mhe)
    m = mhe{q};  it = ITER.(m)(:, idx);  d = DFIN.(m)(:, idx);
    miss = (it == rho_max) & (d >= eps_tol);
    kv(['EX5.' m '.istar_mean'], mean(it(:)));  kv(['EX5.' m '.istar_max'], max(it(:)));
    kv(['EX5.' m '.windows_istar_eq_rho'], sum(it(:) == rho_max));
    kv(['EX5.' m '.misses'], sum(miss(:)));
    kv(['EX5.' m '.misses_first_window'], sum(miss(:,1)));
    if any(miss(:)), kv(['EX5.' m '.max_delta_of_misses'], max(d(miss))); end
    kv(['EX5.' m '.first_window_trials_istar_eq_rho'], sum(ITER.(m)(:,ell) == rho_max));
end
for q = [2 4 6 7 8]
    m = mhe{q};
    kv(['EX5.' m '.windows_final_iterate_active'], CNT.(m).nact);
    kv(['EX5.' m '.qps'], CNT.(m).nqp);
    kv(['EX5.' m '.qps_active'], CNT.(m).nact_qp);
    kv(['EX5.' m '.qps_active_first_window'], CNT.(m).nact_qp1);
    kv(['EX5.' m '.nfail'], CNT.(m).nfail);
end
kv('EX5.subset_unc_nonneg.trials', sum(gu));
kv('EX5.subset_unc_nonneg.unc_rmse_pA', mean(RMSE.unc(gu,1)));  kv('EX5.subset_unc_nonneg.unc_rmse_pB', mean(RMSE.unc(gu,2)));
kv('EX5.subset_unc_nonneg.con_rmse_pA', mean(RMSE.con(gu,1)));  kv('EX5.subset_unc_nonneg.con_rmse_pB', mean(RMSE.con(gu,2)));
kv('EX5.prior_total_pressure', sum(x0_hat));  kv('EX5.true_initial_total_pressure', sum(x0_true));
for q = 1:2
    c = fw.fp(q);  pre = sprintf('EX5.fp%d.', q);
    kv([pre 'residual'], c.res);  kv([pre 'max_block_error'], c.err);  kv([pre 'sqrtJ'], c.sqrtJ);
    kv([pre 'pA_min'], c.pA_min);  kv([pre 'pA_max'], c.pA_max);
    for r = 1:numel(fw.phi), kv(sprintf('%ssprad_phi%d', pre, r), c.sprad(r)); end
end
rn = {'unc','con'};
for q = 1:2
    for r = 1:numel(fw.phi)
        c = fw.run(q, r);  pre = sprintf('EX5.firstwindow.%s.phi%d.', rn{q}, r);
        kv([pre 'iterations_to_eps'], c.its);
        kv([pre 'dist_to_fp1'], c.dist(1));  kv([pre 'dist_to_fp2'], c.dist(2));
        if q == 2, kv([pre 'qps_active'], c.nact); end
    end
end
gnk = {'true','ekf'};
for q = 1:2
    c = fw.gn(q);  pre = sprintf('EX5.gn.%s.', gnk{q});
    kv([pre 'iterations_to_eps'], c.its);  kv([pre 'sqrtJ'], c.sqrtJ);  kv([pre 'grad'], c.grad);
    kv([pre 'pA_min'], c.pA(1));  kv([pre 'pA_max'], c.pA(2));  kv([pre 'max_block_error'], c.err);
    kv([pre 'block_dist_fp1'], c.dfp(1));  kv([pre 'block_dist_fp2'], c.dfp(2));
end
kv('EX5.fp1.gradient_norm', fw.grad_fp1);
fprintf('(phi1 = 1, phi2 = phi_r)\n');
fprintf('\n--- Per-trial results: trial, then RMSE pA, RMSE pB, min pA for %s ---\n', strjoin(names, ', '));
for mc = 1:nMC
    fprintf('TRIAL %3d', mc);
    for q = 1:numel(names), fprintf(' %.6f %.6f %.6f', RMSE.(names{q})(mc,1), RMSE.(names{q})(mc,2), MINPA.(names{q})(mc)); end
    fprintf('\n');
end
fprintf('===== END iSCD-MHE EXAMPLE 5 OUTPUT (v10) =====\n');
diary off;

%% ---- Figure ------------------------------------------------------------------------
set(0,'defaultAxesFontName','times', 'defaultTextFontName','times', ...
      'DefaultAxesFontSize',fs, 'DefaultTextFontSize',fs, ...
      'DefaultLineLineWidth',1, 'DefaultTextInterpreter','latex', ...
      'DefaultLegendInterpreter','latex', ...
      'DefaultAxesTickLabelInterpreter','latex');
h = figure(1);
h.Color = 'w';
h.Units = 'inches';
h.Position      = [.25 .25 fig_size];
h.PaperPosition = [.25 .25 fig_size];
np = 2;  gap = .04;  mb = .14;  mt = .14;  ml = .14;  mr = .03;   % panels, gap, and lower, upper, left, right margins (normalized)
ph = (1 - mb - mt - (np-1)*gap)/np;                              % panel height
ha = gobjects(np, 1);
for j = 1:np
    ha(j) = subplot('Position', [ml, 1 - mt - j*ph - (j-1)*gap, 1 - ml - mr, ph]);
end

t  = (0:K) * par.Ts;
pl = @(q) [x0_hat, o1.(q).x];          % estimate at k = 0,...,K

axes(ha(1)); hold on; box on;
hl = gobjects(0);
hl(end+1) = plot(t, X1(1,:), sty.true{:});
tmp = pl('con');  hl(end+1) = plot(t, tmp(1,:), sty.con{:});
tmp = pl('ekf');  hl(end+1) = plot(t, tmp(1,:), sty.ekf{:});
tmp = pl('unc');  hl(end+1) = plot(t, tmp(1,:), sty.unc{:});
ylabel('$p_{{\rm A},k}$ (atm)'); xlim([0 t(end)]);
xticklabels({}); yticklabels('auto');

axes(ha(2)); hold on; box on;
plot(t, X1(2,:), sty.true{:});
tmp = pl('con');  plot(t, tmp(2,:), sty.con{:});
tmp = pl('ekf');  plot(t, tmp(2,:), sty.ekf{:});
tmp = pl('unc');  plot(t, tmp(2,:), sty.unc{:});
ylabel('$p_{{\rm B},k}$ (atm)'); xlabel('$t_k$ (min)'); xlim([0 t(end)]);
xticklabels('auto'); yticklabels('auto');
legend_above(ha(1), hl, {'True','Constrained iSCD-MHE','EKF','Unconstrained iSCD-MHE'}, 2, fs_leg);

if save_fig
    print([fig_name '.eps'], '-depsc', '-painters');
end


%% =================================================================
%%                     FIGURE HELPER
%% =================================================================

function lg = legend_above(ax, hl, labels, ncol, fs_leg)
    % one legend centered above the axes ax; the axes are not resized
    lg = legend(hl, labels, 'NumColumns',ncol, 'FontSize',fs_leg, 'Box','off');
    try, set(lg, 'ItemTokenSize',[18 9]); catch, end
    drawnow;
    set(lg, 'Units','normalized');
    pa = get(ax, 'Position');  pg = get(lg, 'Position');
    set(lg, 'Position', [pa(1) + (pa(3) - pg(3))/2, pa(2) + pa(4) + 0.005, pg(3), pg(4)]);
end


%% =================================================================
%%                     MODEL
%% =================================================================

function xp = f_dynamics(x, par)
    a  = par.kr * par.Ts;
    xp = [x(1) - 2*a*x(1)^2;
          x(2) +   a*x(1)^2];
end

function F = f_jacobian(x, par)
    % Jacobian of f with respect to x
    a = par.kr * par.Ts;
    F = [1 - 4*a*x(1), 0;
         2*a*x(1),     1];
end

function A = scdc_A(x, par)
    % f(x) = A(x) x,  h(x) = C x with C = [1 1]
    a = par.kr * par.Ts;
    A = [1 - 2*a*x(1), 0;
         a*x(1),       1];
end

function [X, Y] = simulate_reactor(x0, K, Q, R, par)
    % X(:,k+1) = x_k for k = 0..K,  Y(k) = y_k for k = 1..K
    X = zeros(2, K+1);  Y = zeros(1, K);
    X(:,1) = x0;
    W = chol(Q,'lower') * randn(2, K);
    V = sqrt(R) * randn(1, K);
    for k = 1:K
        X(:,k+1) = f_dynamics(X(:,k), par) + W(:,k);
        Y(k)     = [1 1]*X(:,k+1) + V(k);
    end
end

function pA = noise_free_pA(x0, K, par)
    x = x0;
    for k = 1:K, x = f_dynamics(x, par); end
    pA = x(1);
end


%% =================================================================
%%                     EXTENDED KALMAN FILTER
%% =================================================================

function out = run_ekf(x0_hat, P0, Y, Q, R, K, par)
    x_est = zeros(2,K);  t = zeros(1,K);
    x_pred = zeros(size(x_est));
    xh = x0_hat;  P = P0;
    for k = 1:K
        t0 = tic;
        [xh, P, xp] = ekf_step(xh, P, Y(k), Q, R, par);
        x_pred(:,k) = xp;
        x_est(:,k) = xh;
        t(k) = toc(t0);
    end
    out.xp = x_pred;
    out.x = x_est;  out.t = t;
end

function [xh, P, xp] = ekf_step(xh, P, y, Q, R, par)
    C  = [1 1];
    xp = f_dynamics(xh, par);
    Fk = f_jacobian(xh, par);
    Pp = Fk * P * Fk' + Q;
    S  = C * Pp * C' + R;
    Kg = Pp * C' / S;
    xh = xp + Kg * (y - C*xp);
    P  = (eye(2) - Kg*C) * Pp;
end



%% =================================================================
%%                     iSCD-MHE (with and without relaxation)
%% =================================================================

function out = run_iscdmhe(x0_hat, P0, Y, Q, R, K, ell, rho_max, eps_tol, P_reg, par, lb, ub, phi, lin_kind, arr_kind)
    % arr_kind: matrix A of the arrival-cost update. 'same': as lin_kind; 'jac': Jacobian of f;
    %                'scdc': SCDC matrix. P_1 uses the SCDC matrix in all variants.
    % lin_kind = 'scdc' : iSCD-MHE.  lin_kind = 'gn': Gauss-Newton MHE, that is, the same code with
    %                the first-order model of f along the linearization trajectory in the QP and the
    %                Jacobian of f in the arrival-cost update (h is linear); full steps for phi = 1
    % lb, ub empty : unconstrained, each QP by chi = H^{-1} g (Proposition 1)
    % lb, ub n x 1 : chi_j in [lb, ub] for all j, each QP by quadprog in chi;
    %                the warm start is projected on [lb, ub]
    % phi          : relaxation parameter in (0,1]; phi = 1 is the iteration without relaxation
    n = 2;
    constrained = ~isempty(lb);
    act_tol = 1e-6;                       % a bound is counted as active within this distance
    x_est = zeros(n, K);  t = zeros(1, K);  iters = nan(1, K);
    nfail = 0;  nact = 0;  nact_qp = 0;  nact_qp1 = 0;  nqp = 0;  delta_first = [];
    dfinal = nan(1, K);
    Qinv = inv(Q);  Rinv = 1/R;

    mdl.A = @(x,u) scdc_A(x, par);
    mdl.B = @(x,u) zeros(n,1);            % no input
    mdl.C = @(x)   [1 1];
    u_win = zeros(1, ell-1);
    if strcmp(lin_kind, 'gn')             % f(x) ~ f(xi) + F(xi)(x - xi) = F(xi) x + (f(xi) - F(xi) xi)*1
        mdlq.A = @(x,u) f_jacobian(x, par);
        mdlq.B = @(x,u) f_dynamics(x, par) - f_jacobian(x, par)*x;
        mdlq.C = @(x)   [1 1];
        u_q = ones(1, ell-1);
    else
        mdlq = mdl;  u_q = u_win;
    end
    mdla = mdlq;
    if strcmp(arr_kind, 'jac'),  mdla.A = @(x,u) f_jacobian(x, par); end
    if strcmp(arr_kind, 'scdc'), mdla.A = mdl.A; end

    if constrained
        proj  = @(x) min(max(x, lb), ub);
        lbv   = repmat(lb, ell, 1);  ubv = repmat(ub, ell, 1);
        qp_opts = optimoptions('quadprog','Display','off', ...
            'Algorithm','interior-point-convex', ...
            'OptimalityTolerance',1e-12, 'ConstraintTolerance',1e-12, ...
            'StepTolerance',1e-14, 'MaxIterations',500);
    else
        proj = @(x) x;
    end

    % ---- arrival cost of the first window ----
    x_bar = x0_hat;  P_arr = P0;          % par.predict_prior = false
    if par.predict_prior                  % paper: prior for x_0 predicted to x_1 with the SCDC matrix
        A0 = scdc_A(x0_hat, par);
        x_bar = f_dynamics(x0_hat, par);  P_arr = A0*P0*A0' + Q;
    end

    traj = proj(x_bar);                   % initial trajectory of window 1
    x_pred = zeros(n, size(x_est, 2));    % predicted estimates

    for k = 1:K
        t0 = tic;
        L = min(k, ell);                  % window length
        x_pred(:,k) = traj(:,L);          % predicted estimate of x_k
        if constrained, lbL = lbv(1:n*L); ubL = ubv(1:n*L); end
        y_win = Y(k-L+1 : k);
        Parr_inv = inv(P_arr);

        lin = traj;                       % linearization trajectory xi_{k|0} = xhat_{k|0}
        for iter = 1:rho_max
            [Hr, gr] = reduced_qp(lin, x_bar, Parr_inv, Qinv, Rinv, y_win, u_q(:,1:L-1), mdlq);
            if constrained
                [chi, ~, flag] = quadprog(2*Hr, -2*gr, [],[],[],[], lbL, ubL, [], qp_opts);
                if flag <= 0 || isempty(chi), nfail = nfail + 1; break; end
                chi = min(max(chi, lbL), ubL);
            else
                chi = Hr \ gr;
            end
            traj  = reshape(chi, n, L);             % QP solution xhat_{k|i} = M(xi_{k|i-1})
            delta = norm(traj(:) - lin(:));           % displacement delta_{k|i}
            lin   = lin + phi*(traj - lin);           % xi_{k|i}; equals traj for phi = 1
            iters(k) = iter;
            nqp = nqp + 1;
            if constrained
                act = any(chi - lbL < act_tol | ubL - chi < act_tol);
                nact_qp  = nact_qp + act;
                nact_qp1 = nact_qp1 + (act && k == ell);
            end
            dfinal(k) = delta;
            if k == ell, delta_first(end+1) = delta; end %#ok<AGROW>
            if delta < eps_tol, break; end
        end
        if isnan(iters(k)), iters(k) = 0; end
        if constrained
            nact = nact + any(traj(:) - lbL < act_tol | ubL - traj(:) < act_tol);
        end

        x_est(:,k) = traj(:,L);         % estimate: last block of the final QP solution

        % ---- arrival cost of the next window ----
        if k >= ell                       % the next window shifts
            A_bar = mdla.A(traj(:,1), 0);
            P_arr = riccati_update(P_arr, A_bar, [1 1], Q, R, P_reg);
            x_bar = traj(:,2);
        end

        % ---- warm start of the next window: shift and (projected) prediction ----
        if k < K
            if k >= ell, traj = traj(:,2:L); end      % shift
            traj = [traj, proj(f_dynamics(traj(:,end), par))];
        end
        t(k) = toc(t0);
    end
    out.xp = x_pred;
    out.x = x_est;  out.t = t;  out.iters = iters;
    out.nfail = nfail;  out.nact = nact;  out.nact_qp = nact_qp;  out.nqp = nqp;
    out.delta_first = delta_first;  out.dfinal = dfinal;  out.nact_qp1 = nact_qp1;
end


%% =================================================================
%%                     NOISE-FREE FIRST WINDOW (Part 2)
%% =================================================================

function fw = first_window_study(x0_true, x0_hat, P0, Q, R, ell, eps_tol, par, phi_list, lb, ub)
    % Window k = ell with noise-free data. Computes two fixed points of the
    % unconstrained iteration map M, the matrix G of Proposition (local_rate)
    % with M'(xstar) = I - G at each of them, the unconstrained iteration from
    % the EKF initial trajectory, and the constrained iteration from the
    % projected initial trajectory.
    n = 2;  N = n*ell;  a = par.kr*par.Ts;
    Qinv = inv(Q);  Rinv = 1/R;  Pinv = inv(P0);
    mdl.A = @(x,u) scdc_A(x, par);
    mdl.B = @(x,u) zeros(n,1);
    mdl.C = @(x)   [1 1];
    u_win = zeros(1, ell-1);

    % noise-free states x_1,...,x_ell and measurements
    Xw = zeros(n, ell);  x = x0_true;
    for k = 1:ell, x = f_dynamics(x, par);  Xw(:,k) = x; end
    Yw = [1 1]*Xw;
    x_bar = x0_hat;
    if par.predict_prior                  % prior predicted to x_1 with the SCDC matrix
        A0 = scdc_A(x0_hat, par);
        x_bar = f_dynamics(x0_hat, par);  Pinv = inv(A0*P0*A0' + Q);
    end
    Mmap = @(xin) solve_reduced(reshape(xin, n, ell), x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl);

    % initial trajectories: EKF for k = 1,...,ell-1 and one-step prediction;
    % the constrained estimator projects each of them on [lb, ub]
    proj  = @(x) min(max(x, lb), ub);
    traj0 = zeros(n, ell);  trajp = zeros(n, ell);  xh = x0_hat;  P = P0;
    for k = 1:ell-1
        [xh, P] = ekf_step(xh, P, Yw(k), Q, R, par);
        traj0(:,k) = xh;  trajp(:,k) = proj(xh);
    end
    traj0(:,ell) = f_dynamics(traj0(:,ell-1), par);
    trajp(:,ell) = proj(f_dynamics(trajp(:,ell-1), par));
    fw.traj0_pA = [min(traj0(1,:)), max(traj0(1,:))];

    % fixed points by the relaxed iteration with phi = 1/2
    starts = {Xw(:), traj0(:)};
    LA = sqrt(5)*a;                                % |A(x) - A(x')| = a*sqrt(5)*|x(1) - x'(1)|
    fw.kS = sqrt(LA^2/min(eig(Q)));                % L_C = 0
    fw.phi = phi_list;  fw.cap = 3000;  fw.n15 = 15;
    XS = zeros(N, 2);
    for q = 1:2
        xi = starts{q};
        for it = 1:20000
            xn = Mmap(xi);
            if norm(xn - xi) < 1e-13, break; end
            xi = xi + 0.5*(xn - xi);
        end
        xs = xi;  Xs = reshape(xs, n, ell);  XS(:,q) = xs;
        c.res = norm(Mmap(xs) - xs);
        c.err = max(sqrt(sum((Xs - Xw).^2, 1)));
        c.pA_min = min(Xs(1,:));  c.pA_max = max(Xs(1,:));

        % derivative of M by central differences
        hstep = 1e-6;  DM = zeros(N);
        for r = 1:N
            e = zeros(N,1);  e(r) = hstep;
            DM(:,r) = (Mmap(xs + e) - Mmap(xs - e))/(2*hstep);
        end

        % G = H^{-1}(Gamma' W F' + S) of Proposition (local_rate)
        [H, ~, T, Cc, W, Rr, theta, Yv] = reduced_qp(Xs, x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl);
        Gam = [T; -Cc];  Wb = blkdiag(W, Rr);
        Tj = eye(N);                               % T with the Jacobians of f in place of A
        for sl = 1:ell-1
            Tj(sl*n + (1:n), (sl-1)*n + (1:n)) = -f_jacobian(Xs(:,sl), par);
        end
        Fp = [Tj; -Cc];                            % F'(xstar); h is linear, C is its Jacobian
        F  = [T*xs - theta; Yv - Cc*xs];           % F(xstar)
        S  = zeros(N);                             % S d = (DGamma[d])' W F; A is affine in x
        dA = [-2*a, 0; a, 0];                      % derivative of A(x) with respect to x(1)
        for sl = 1:ell-1
            dT = zeros(N);  dT(sl*n + (1:n), (sl-1)*n + (1:n)) = -dA;
            dG = [dT; zeros(size(Cc))];
            S(:, (sl-1)*n + 1) = dG'*Wb*F;
        end
        G = H \ (Gam'*Wb*Fp + S);
        c.DM_err = norm(eye(N) - G - DM);
        eg = eig(G);
        c.eig_imag = max(abs(imag(eg)));
        c.eigG  = sort(real(eg))';
        c.normS = norm(S);
        c.sqrtJ = sqrt(F'*Wb*F);
        c.phi_max = min(2*real(eg)./abs(eg).^2);
        for r = 1:numel(phi_list)
            c.sprad(r) = max(abs(eig(eye(N) - phi_list(r)*G)));
        end
        fw.fp(q) = c;
    end
    fw.fp_dist = norm(XS(:,1) - XS(:,2));

    % Gauss-Newton iteration: F' in place of Gamma, phi = 1, started from
    % the true trajectory (q = 1) and from the EKF initial trajectory (q = 2)
    for q = 1:2
        xs = starts{q};  its = NaN;
        for it = 1:fw.cap
            xn = gn_step(xs, x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl, par);
            dgn = norm(xn - xs);  xs = xn;
            if dgn < eps_tol, its = it; break; end
        end
        [~, Jq, grq] = gn_step(xs, x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl, par);
        Xs = reshape(xs, n, ell);
        gq.its = its;  gq.sqrtJ = sqrt(Jq);  gq.grad = grq;
        gq.pA = [min(Xs(1,:)), max(Xs(1,:))];
        gq.err = max(sqrt(sum((Xs - Xw).^2, 1)));
        gq.dfp = [max(sqrt(sum((Xs - reshape(XS(:,1), n, ell)).^2, 1))), ...
                  max(sqrt(sum((Xs - reshape(XS(:,2), n, ell)).^2, 1)))];
        fw.gn(q) = gq;
    end
    [~, ~, fw.grad_fp1] = gn_step(XS(:,1), x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl, par);

    % iterations: q = 1 unconstrained from the EKF initial trajectory,
    %             q = 2 constrained from the projected initial trajectory
    lbv = repmat(lb, ell, 1);  ubv = repmat(ub, ell, 1);
    qp_opts = optimoptions('quadprog','Display','off', ...
        'Algorithm','interior-point-convex', ...
        'OptimalityTolerance',1e-12, 'ConstraintTolerance',1e-12, ...
        'StepTolerance',1e-14, 'MaxIterations',500);
    for q = 1:2
        for r = 1:numel(phi_list)
            phi = phi_list(r);
            if q == 1, lin = traj0(:); else, lin = trajp(:); end
            d = [];  c2.its = NaN;  c2.nact = 0;  c2.nfail = 0;  xq = lin;
            for it = 1:fw.cap
                if q == 1
                    xq = Mmap(lin);
                else
                    [Hm, gm] = reduced_qp(reshape(lin, n, ell), x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl);
                    [xq, ~, flag] = quadprog(2*Hm, -2*gm, [],[],[],[], lbv, ubv, [], qp_opts);
                    if flag <= 0 || isempty(xq), c2.nfail = c2.nfail + 1; break; end
                    xq = min(max(xq, lbv), ubv);
                    c2.nact = c2.nact + any(xq - lbv < 1e-6 | ubv - xq < 1e-6);
                end
                d(end+1) = norm(xq - lin); %#ok<AGROW>
                lin = lin + phi*(xq - lin);
                if d(end) < eps_tol, c2.its = it; break; end
            end
            c2.dlast = d(end);
            c2.d15   = d(min(fw.n15, numel(d)));
            m = numel(d);  j0 = max(2, m-9);
            c2.ratio = mean(d(j0:m)./d(j0-1:m-1));
            c2.dist  = [norm(xq - XS(:,1)), norm(xq - XS(:,2))];
            fw.run(q, r) = c2;
        end
    end
end

function xo = solve_reduced(xin, x_bar, Pinv, Qinv, Rinv, y_win, u_win, mdl)
    % iteration map M: state block of the QP solution for the linearization trajectory xin
    [Hm, gm] = reduced_qp(xin, x_bar, Pinv, Qinv, Rinv, y_win, u_win, mdl);
    xo = Hm \ gm;
end

function [H, g, T, Cc, W, Rr, theta, Yv] = reduced_qp(xi, x_bar, Pinv, Qinv, Rinv, y_win, u_win, mdl)
    % Proposition 1: V(chi) = |T chi - theta|^2_W + |Y - Cc chi|^2_Rr,
    % H = T' W T + Cc' Rr Cc,  g = T' W theta + Cc' Rr Y,  minimizer H \ g.
    % xi: n x ell linearization trajectory, y_win: p x ell, u_win: m x (ell-1)
    [n, ell] = size(xi);  p = size(y_win, 1);
    T = eye(n*ell);  W = zeros(n*ell);  theta = zeros(n*ell, 1);
    Cc = zeros(p*ell, n*ell);  Rr = zeros(p*ell);
    W(1:n,1:n) = Pinv;  theta(1:n) = x_bar;
    for sl = 1:ell
        rs = (sl-1)*n + (1:n);  ps = (sl-1)*p + (1:p);
        Cc(ps, rs) = mdl.C(xi(:,sl));
        Rr(ps, ps) = Rinv;
        if sl < ell
            rn = sl*n + (1:n);
            T(rn, rs) = -mdl.A(xi(:,sl), u_win(:,sl));
            theta(rn) =  mdl.B(xi(:,sl), u_win(:,sl)) * u_win(:,sl);
            W(rn, rn) =  Qinv;
        end
    end
    Yv = y_win(:);
    H = T'*W*T + Cc'*Rr*Cc;  H = (H + H')/2;
    g = T'*W*theta + Cc'*Rr*Yv;
end

function [xn, J, gr] = gn_step(xs, x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl, par)
    % one Gauss-Newton step for MHE_ell: F' in place of Gamma in the reduced QP;
    % J and gr are the cost and the norm of the gradient F'^T W F at the input xs
    n = 2;  ell = numel(xs)/n;  N = n*ell;  Xs = reshape(xs, n, ell);
    [~, ~, T, Cc, W, Rr, theta, Yv] = reduced_qp(Xs, x_bar, Pinv, Qinv, Rinv, Yw, u_win, mdl);
    Tj = eye(N);
    for sl = 1:ell-1
        Tj(sl*n + (1:n), (sl-1)*n + (1:n)) = -f_jacobian(Xs(:,sl), par);
    end
    Fp = [Tj; -Cc];  F = [T*xs - theta; Yv - Cc*xs];  Wb = blkdiag(W, Rr);
    J = F'*Wb*F;  gr = norm(Fp'*Wb*F);
    xn = xs - (Fp'*Wb*Fp) \ (Fp'*Wb*F);
end

function P = riccati_update(P, A, C, Q, R, P_reg)
    % one-step-predicted covariance recursion of the paper
    S = C*P*C' + R;
    K = A*P*C' / S;
    P = A*P*A' - K*S*K' + Q;
    P = (P + P')/2 + P_reg*eye(size(P,1));
end


%% =================================================================
%%                     MACHINE-READABLE OUTPUT
%% =================================================================

function kv(name, value)
    % one machine-readable result line, KEY name = value, with 17 significant
    % digits; python/check_claims.py reads these lines
    fprintf('KEY %s = %.17g\n', name, value);
end
