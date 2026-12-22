% =========================================================================
% iSCD_MHE_Ex3_Quadrotor_v13.m
%
% Example 1 of the paper (quadrotor with a rangefinder of limited range),
% Monte Carlo study with the saturating rangefinder:
%   M. Kamaldar, "Jacobian-Free Moving-Horizon Estimation via Iterated
%   State- and Control-Dependent Quadratic Programs."
% Generates Table 2, Fig. 4 (quadrotor_benchmark.eps), and the numbers of
% the text of Example 1 that follow Table 2.
%
% The file name, the log, and the KEY names keep the example number of an
% earlier draft ("Ex3", "Example 3"). README.md has the map to the paper.
%
% Requires : MATLAB with the Optimization Toolbox (quadprog, fmincon).
%            The results of the paper are from MATLAB R2023a Update 5.
% Produces : quadrotor_benchmark.eps
%            iSCD_MHE_Ex3_output_matlab.txt, the log of the results. The
%            lines that start with KEY are machine-readable (name = value
%            with up to 17 significant digits).
% Settings : run_nmhe = false skips the fmincon N-MHE (quick test).
%            run_reduced = false skips the linear-solve implementation.
%            predict_prior = true is the setting of the paper.
%
% Estimators: EKF, UKF, N-MHE (fmincon, multiple shooting), iSCD-MHE with
% quadprog ('mhe'), iSCD-MHE with the linear solve of Proposition 1
% ('red'), and 'gn', which uses the Jacobians of f and h in the QP and the
% SCDC matrices in the arrival-cost update. The paper does not report 'gn'
% of this script: the GN-MHE of the paper uses the Jacobians in the
% arrival-cost update as well (iSCD_MHE_Ex3_Sweep_v04.m, 'gnj' and 'lsj').
%
% Index convention (same as the paper):
%   x_{k+1} = f(x_k,u_k) + w_k,   y_k = h(x_k) + v_k,
%   X(:,k+1) = x_k   for k = 0,...,N       (true state)
%   U(k+1)   = u_k   for k = 0,...,N-1     (u_k = g + 0.5 sin(k+1))
%   Y(k)     = y_k   for k = 1,...,N
% Window k covers the time steps k+1-L,...,k with L = min(k, ell). For
% k <= ell, its arrival cost is the prior (xbar_1, P_1).
% =========================================================================
clear; clc; close all;
rng(42);

%% ---- User settings -----------------------------------------------------
nMC         = 100;      % number of Monte Carlo trials
run_nmhe    = true;     % false: skip the fmincon N-MHE (quick test)
run_reduced = true;     % true: in addition, run iSCD-MHE with the reduced solve
run_gn      = true;     % true: in addition, run Gauss-Newton MHE with the reduced solve
predict_prior = true;   % true (paper): prior for x_0 predicted to x_1; false: xbar_1 = xhat_0, P_1 = P_0
save_fig    = true;     % true: write the EPS file
fig_name    = 'quadrotor_benchmark';
log_name    = 'iSCD_MHE_Ex3_output_matlab.txt';

%% ---- Figure style (edit here) -------------------------------------------
fs       = 10;                 % font size (pt)
fs_leg   = 8;                  % legend font size (pt)
fig_size = [3.5 3.6];          % figure width and height (in)
sty.meas = {'-',  'Color',[0.60 0.60 0.60], 'LineWidth',0.6};
sty.true = {'-',  'Color',[0.00 0.00 0.00], 'LineWidth',1.2};
sty.mhe  = {'-',  'Color',[0.47 0.67 0.19], 'LineWidth',1.4};
sty.ekf  = {'--', 'Color',[0.85 0.33 0.10], 'LineWidth',1.2};
sty.ukf  = {':',  'Color',[0.00 0.45 0.74], 'LineWidth',1.4};
sty.nmhe = {'-.', 'Color',[0.49 0.18 0.56], 'LineWidth',1.2};
sty.hmax = {'--', 'Color',[0.00 0.00 0.00], 'LineWidth',0.6};

%% ---- System parameters ---------------------------------------------------
sys.m    = 1.5;     % mass (kg)
sys.cd   = 0.25;    % drag coefficient (kg/m)
sys.g    = 9.81;    % gravitational acceleration (m/s^2)
sys.hmax = 30.0;    % rangefinder saturation level (m)
sys.dt   = 0.05;    % sampling period (s)

n = 2;              % state dimension: [altitude; velocity]
N = 120;            % number of steps (6 s)

%% ---- Weights (noise covariances) -----------------------------------------
Q = diag([1e-3, 5e-2]);
R = 0.5;

%% ---- MHE parameters ------------------------------------------------------
ell     = 12;
rho_max = 15;
eps_tol = 1e-6;
H_reg   = 1e-8;     % added to the Hessian of the full QP (quadprog)
P_reg   = 1e-5;     % added to the arrival-cost covariance

%% ---- Initial conditions --------------------------------------------------
x0_true = [10.0; 0.0];
x0_hat  = [100.0; -20.0];
P0      = eye(2);

%% ---- Input: U(k+1) = u_k = g + 0.5 sin(k+1), k = 0,...,N-1 ---------------
U = sys.g + 0.5 * sin(1:N);

%% ---- Monte Carlo ---------------------------------------------------------
names = {'ekf','ukf','nmhe','mhe','red','gn'};
for q = 1:numel(names)
    RMSE.(names{q}) = nan(nMC, n);
    RMSEP.(names{q}) = nan(nMC, n);  RMSEA.(names{q}) = nan(nMC, n);
    RMSEPA.(names{q}) = nan(nMC, n);  TIMEA.(names{q}) = nan(nMC, 1);
    TIME.(names{q}) = nan(nMC, 1);
end
idx      = ell:N;                       % post-horizon steps
ITER     = nan(nMC, N);                 % final iteration index, iSCD-MHE (quadprog)
ITER_red = nan(nMC, N);                 % final iteration index, iSCD-MHE (reduced)
ITER_gn  = nan(nMC, N);  DFIN_gn = nan(nMC, N);   % Gauss-Newton MHE
DFIN_red = nan(nMC, N);
DFIN     = nan(nMC, N);                 % displacement at termination, iSCD-MHE (quadprog)
ratios   = [];                          % delta_{k|i+1}/delta_{k|i}, iSCD-MHE (quadprog)
nfail_qp = 0;  nfail_nlp = 0;
RMSE_pp  = nan(nMC, n);                 % reduced solve with the other setting of predict_prior

fprintf('Running %d Monte Carlo trials...\n', nMC);
for mc = 1:nMC
    [X, Y] = simulate_quadrotor(x0_true, U, N, Q, R, sys);

    o.ekf = run_ekf(x0_hat, P0, Y, U, Q, R, N, sys);
    o.ukf = run_ukf(x0_hat, P0, Y, U, Q, R, N, sys);
    o.mhe = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, ...
                        H_reg, P_reg, sys, 'quadprog', predict_prior);
    if run_reduced
        o.red = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, ...
                            H_reg, P_reg, sys, 'reduced', predict_prior);
        opp   = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, ...
                            H_reg, P_reg, sys, 'reduced', ~predict_prior);   % other setting
        Epp   = X(:, idx+1) - opp.x(:, idx);
        RMSE_pp(mc,:) = sqrt(mean(Epp.^2, 2))'; %#ok<SAGROW>
    end
    if run_gn
        o.gn = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, ...
                           H_reg, P_reg, sys, 'gn', predict_prior);
    end
    if run_nmhe
        o.nmhe = run_nmhe_fmincon(x0_hat, P0, Y, U, Q, R, N, ell, H_reg, P_reg, sys, predict_prior);
        nfail_nlp = nfail_nlp + o.nmhe.nfail;
    end

    fn = fieldnames(o);
    for q = 1:numel(fn)
        E = X(:, idx+1) - o.(fn{q}).x(:, idx);
        RMSE.(fn{q})(mc,:) = sqrt(mean(E.^2, 2))';
        TIME.(fn{q})(mc)   = mean(o.(fn{q}).t(idx));
        Ep = X(:, idx+1) - o.(fn{q}).xp(:, idx);
        RMSEP.(fn{q})(mc,:) = sqrt(mean(Ep.^2, 2))';
        Ea = X(:, 2:N+1) - o.(fn{q}).x;
        RMSEA.(fn{q})(mc,:) = sqrt(mean(Ea.^2, 2))';
        Epa = X(:, 2:N+1) - o.(fn{q}).xp;
        RMSEPA.(fn{q})(mc,:) = sqrt(mean(Epa.^2, 2))';
        TIMEA.(fn{q})(mc)  = mean(o.(fn{q}).t);
    end
    ITER(mc,:) = o.mhe.iters;
    DFIN(mc,:) = o.mhe.dfinal;
    ratios     = [ratios, o.mhe.ratios]; %#ok<AGROW>
    nfail_qp   = nfail_qp + o.mhe.nfail;
    if run_reduced, ITER_red(mc,:) = o.red.iters; DFIN_red(mc,:) = o.red.dfinal; end
    if run_gn, ITER_gn(mc,:) = o.gn.iters; DFIN_gn(mc,:) = o.gn.dfinal; end

    if mc == 1, X1 = X; Y1 = Y; o1 = o; end      % trial shown in the figure
    if mod(mc,10) == 0, fprintf('  trial %d of %d\n', mc, nMC); end
end

%% ---- Results -------------------------------------------------------------
if exist(log_name,'file'), delete(log_name); end
diary(log_name);
fprintf('\n===== BEGIN iSCD-MHE EXAMPLE 3 OUTPUT (v13) =====\n');
fprintf('script: %s.m\n', mfilename);
fprintf('paper: iSCD_MHE_journal_v41.tex, Example 3\n');
fprintf('run date: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
if exist('OCTAVE_VERSION','builtin'), plat = 'GNU Octave'; else, plat = 'MATLAB'; end
fprintf('platform: %s %s on %s\n', plat, version, computer);
fprintf('random numbers: rng(42) at the start of the script\n');
fprintf('nMC = %d, N = %d, ell = %d, rho = %d, eps = %g, Ts = %g\n', ...
        nMC, N, ell, rho_max, eps_tol, sys.dt);
fprintf('H_reg = %g, P_reg = %g, run_nmhe = %d, run_reduced = %d\n', ...
        H_reg, P_reg, run_nmhe, run_reduced);

fprintf('\n--- Table 1 ---\n');
fprintf('RMSE: mean over the trials of the per-trial RMSE over k >= ell.\n');
fprintf('Time: mean over the trials and over k >= ell of the time of one step.\n');
fprintf('%-26s %10s %10s %10s %10s %10s\n', 'Method', 'z (m)', 'zdot (m/s)', ...
        'time (ms)', 'std z', 'std zdot');
labels = {'EKF','UKF','N-MHE (fmincon)','iSCD-MHE (quadprog)','iSCD-MHE (reduced)','Gauss-Newton MHE (reduced)'};
for q = 1:numel(names)
    r = RMSE.(names{q});
    if all(isnan(r(:))), continue; end
    fprintf('%-26s %10.4f %10.4f %10.4f %10.4f %10.4f\n', labels{q}, ...
            mean(r(:,1)), mean(r(:,2)), 1e3*mean(TIME.(names{q})), ...
            std(r(:,1)), std(r(:,2)));
end
if run_nmhe
    fprintf('time ratio N-MHE / iSCD-MHE (quadprog) = %.2f\n', ...
            mean(TIME.nmhe)/mean(TIME.mhe));
    if run_reduced
        fprintf('time ratio N-MHE / iSCD-MHE (reduced)  = %.2f\n', ...
                mean(TIME.nmhe)/mean(TIME.red));
    end
end
fprintf('sampling period = %.1f ms\n', 1e3*sys.dt);

fprintf('\n--- Table 2 (v61): estimates xhat_k and predicted estimates xhat_{k|k-1} ---\n');
fprintf('RMSE: mean over the trials of the per-trial RMSE; all k: k = 1,...,N; full: k >= ell.\n');
fprintf('%-26s %9s %9s %9s %9s | %9s %9s %9s %9s | %9s %9s\n', 'Method', 'z all', 'zd all', 'zp all', 'zdp all', ...
        'z full', 'zd full', 'zp full', 'zdp full', 'ms full', 'ms all');
for q = 1:numel(names)
    r = RMSEA.(names{q});
    if all(isnan(r(:))), continue; end
    ra = RMSEPA.(names{q});  rf = RMSE.(names{q});  rp = RMSEP.(names{q});
    fprintf('%-26s %9.4f %9.4f %9.4f %9.4f | %9.4f %9.4f %9.4f %9.4f | %9.4f %9.4f\n', labels{q}, ...
            mean(r(:,1)), mean(r(:,2)), mean(ra(:,1)), mean(ra(:,2)), mean(rf(:,1)), mean(rf(:,2)), ...
            mean(rp(:,1)), mean(rp(:,2)), 1e3*mean(TIME.(names{q})), 1e3*mean(TIMEA.(names{q})));
end
it0 = ITER(:, 1:ell-1);
fprintf('iSCD-MHE (quadprog), growing windows k < ell: mean i* = %.2f, max = %d\n', mean(it0(:)), max(it0(:)));
itall = ITER(:, 1:N);
fprintf('iSCD-MHE (quadprog), all windows: mean i* = %.2f, max = %d, windows with i* = rho: %d\n', ...
        mean(itall(:)), max(itall(:)), sum(itall(:) == rho_max));

fprintf('\n--- Iteration statistics of iSCD-MHE (quadprog) ---\n');
it1 = ITER(:, ell);  it2 = ITER(:, ell+1:N);  ita = ITER(:, ell:N);
fprintf('first window k = ell : mean i* = %.2f, min = %d, max = %d\n', ...
        mean(it1), min(it1), max(it1));
fprintf('windows k >= ell+1   : mean i* = %.2f, max = %d\n', mean(it2(:)), max(it2(:)));
fprintf('all windows k >= ell : mean i* = %.2f, max = %d\n', mean(ita(:)), max(ita(:)));
fprintf('fraction of windows with i* = rho : %.4f (%d of %d)\n', ...
        mean(ita(:) == rho_max), sum(ita(:) == rho_max), numel(ita));
dfa = DFIN(:, ell:N);
if any(ita(:) == rho_max)
    fprintf('displacement at termination in the windows with i* = rho: median = %.2e, max = %.2e\n', ...
            median(dfa(ita == rho_max)), max(dfa(ita == rho_max)));
end
fprintf('displacement at termination, first window: median = %.2e, max = %.2e\n', ...
        median(DFIN(:,ell)), max(DFIN(:,ell)));
fprintf('displacement ratio delta_{i+1}/delta_i over all windows, trials, i < i*:\n');
fprintf('   mean = %.4f, median = %.4f, max = %.4f, count = %d\n', ...
        mean(ratios), median(ratios), max(ratios), numel(ratios));
if run_reduced
    itr = ITER_red(:, ell:N);
    fprintf('iSCD-MHE (reduced), all windows: mean i* = %.2f, max = %d\n', ...
            mean(itr(:)), max(itr(:)));
end
if run_gn
    itg = ITER_gn(:, ell:N);  dfg = DFIN_gn(:, ell:N);
    fprintf('Gauss-Newton MHE (reduced), all windows: mean i* = %.2f, max = %d; windows with i* = rho: %d; with final displacement >= eps: %d\n', ...
            mean(itg(:)), max(itg(:)), sum(itg(:) == rho_max), sum(dfg(:) >= eps_tol));
end

fprintf('\n--- Solver failures ---\n');
fprintf('quadprog exit flag <= 0 : %d of the QPs of iSCD-MHE (quadprog)\n', nfail_qp);
if run_nmhe
    fprintf('fmincon  exit flag <= 0 : %d of %d windows of N-MHE\n', ...
            nfail_nlp, nMC*N);
end

if run_reduced
    fprintf('\n--- Sensitivity to the first arrival cost (iSCD-MHE, linear solve) ---\n');
    lab = {'xbar_1 = xhat_0, P_1 = P_0          ', 'xbar_1 = f(xhat_0,u_0), P_1 = APA''+Q'};
    fprintf('predict_prior = %d (all tables of this log)\n', predict_prior);
    fprintf('%s : RMSE z = %.4f m, zdot = %.4f m/s\n', lab{1 + predict_prior},  mean(RMSE.red(:,1)), mean(RMSE.red(:,2)));
    fprintf('%s : RMSE z = %.4f m, zdot = %.4f m/s\n', lab{2 - predict_prior},  mean(RMSE_pp(:,1)),  mean(RMSE_pp(:,2)));
    fprintf('max over the trials of the difference of the per-trial RMSE: z %.2e m, zdot %.2e m/s\n', ...
            max(abs(RMSE.red(:,1) - RMSE_pp(:,1))), max(abs(RMSE.red(:,2) - RMSE_pp(:,2))));
end

fprintf('\n--- Constants quoted in the text ---\n');
zc = 100;
xp1 = f_dynamics(x0_hat, U(1), sys);
F1  = f_jacobian(x0_hat, U(1), sys);
Pp1 = F1*P0*F1' + Q;  H1 = h_jacobian(xp1, sys);
K1  = Pp1*H1'/(H1*Pp1*H1' + R);
fprintf('c(100)            = %.4f\n', sys.hmax*tanh(zc/sys.hmax)/zc);
fprintf('sech^2(100/30)    = %.4e\n', sech(zc/sys.hmax)^2);
fprintf('h(100)            = %.4f m\n', sys.hmax*tanh(zc/sys.hmax));
fprintf('EKF gain at k = 1 = [%.4e; %.4e]\n', K1(1), K1(2));
fprintf('n_z               = %d\n', n*ell + n*(ell-1) + ell);

fprintf('\n--- Trial 1 (shown in the figure), altitude ---\n');
t = (0:N) * sys.dt;
fn = fieldnames(o1);
for q = 1:numel(fn)
    zh = [x0_hat(1), o1.(fn{q}).x(1,:)];
    [t60, t2, emax] = event_times(X1(1,:), zh, t);
    fprintf('%-5s: last t with zhat > 60 m = %.2f s; |z - zhat| <= 2 m from t = %.2f s through the end; max |z - zhat| from then on = %.2f m\n', ...
            fn{q}, t60, t2, emax);
end
for q = 1:numel(fn)
    zh = [x0_hat(1), o1.(fn{q}).xp(1,:)];
    [t60, t2, emax] = event_times(X1(1,:), zh, t);
    fprintf('%-5s predicted: |z - zpred| <= 2 m from t = %.2f s through the end; max from then on = %.2f m\n', fn{q}, t2, emax);
end
fprintf('first window ends at t_ell = %.2f s\n', ell*sys.dt);
fprintf('y_k over k = 1..ell in trial 1: min = %.2f, max = %.2f m\n', ...
        min(Y1(1:ell)), max(Y1(1:ell)));

fprintf('\n--- Machine-readable results (KEY name = value) ---\n');
kv('EX3.nMC', nMC);  kv('EX3.N', N);  kv('EX3.ell', ell);  kv('EX3.rho', rho_max);
kv('EX3.windows_per_estimator', nMC*numel(idx));
for q = 1:numel(names)
    r = RMSE.(names{q});
    if all(isnan(r(:))), continue; end
    kv(['EX3.' names{q} '.rmse_z'],    mean(r(:,1)));
    kv(['EX3.' names{q} '.rmse_zdot'], mean(r(:,2)));
    kv(['EX3.' names{q} '.std_z'],     std(r(:,1)));
    kv(['EX3.' names{q} '.std_zdot'],  std(r(:,2)));
    kv(['EX3.' names{q} '.time_ms'],   1e3*mean(TIME.(names{q})));
end
if run_nmhe
    kv('EX3.time_ratio_nmhe_over_mhe', mean(TIME.nmhe)/mean(TIME.mhe));
    if run_reduced, kv('EX3.time_ratio_nmhe_over_red', mean(TIME.nmhe)/mean(TIME.red)); end
    kv('EX3.nmhe.nfail', nfail_nlp);
end
for q = 1:numel(names)
    r = RMSEA.(names{q});
    if all(isnan(r(:))), continue; end
    kv(['EX3.' names{q} '.rmse_z_all'],     mean(r(:,1)));
    kv(['EX3.' names{q} '.rmse_zdot_all'],  mean(r(:,2)));
    kv(['EX3.' names{q} '.rmsep_z_all'],    mean(RMSEPA.(names{q})(:,1)));
    kv(['EX3.' names{q} '.rmsep_zdot_all'], mean(RMSEPA.(names{q})(:,2)));
    kv(['EX3.' names{q} '.rmsep_z'],        mean(RMSEP.(names{q})(:,1)));
    kv(['EX3.' names{q} '.rmsep_zdot'],     mean(RMSEP.(names{q})(:,2)));
    kv(['EX3.' names{q} '.time_ms_all'],    1e3*mean(TIMEA.(names{q})));
end
kv('EX3.mhe.istar_growing_mean', mean(it0(:)));  kv('EX3.mhe.istar_growing_max', max(it0(:)));
kv('EX3.mhe.istar_all_mean', mean(itall(:)));  kv('EX3.mhe.istar_all_max', max(itall(:)));
kv('EX3.mhe.windows_all_istar_eq_rho', sum(itall(:) == rho_max));
kv('EX3.mhe.istar_first_mean', mean(it1));  kv('EX3.mhe.istar_first_min', min(it1));
kv('EX3.mhe.istar_first_max', max(it1));
kv('EX3.mhe.istar_later_mean', mean(it2(:)));  kv('EX3.mhe.istar_later_max', max(it2(:)));
kv('EX3.mhe.windows_istar_eq_rho', sum(ita(:) == rho_max));
kv('EX3.mhe.windows_final_delta_ge_eps', sum(dfa(:) >= eps_tol));
kv('EX3.mhe.ratio_mean', mean(ratios));  kv('EX3.mhe.ratio_max', max(ratios));
kv('EX3.mhe.nfail_qp', nfail_qp);
if run_reduced
    itr = ITER_red(:, ell:N);  dfr = DFIN_red(:, ell:N);
    kv('EX3.red.istar_mean', mean(itr(:)));  kv('EX3.red.istar_max', max(itr(:)));
    kv('EX3.red.windows_final_delta_ge_eps', sum(dfr(:) >= eps_tol));
end
if run_gn
    itg = ITER_gn(:, ell:N);  dfg = DFIN_gn(:, ell:N);
    kv('EX3.gn.istar_mean', mean(itg(:)));  kv('EX3.gn.istar_max', max(itg(:)));
    kv('EX3.gn.windows_istar_eq_rho', sum(itg(:) == rho_max));
    kv('EX3.gn.windows_final_delta_ge_eps', sum(dfg(:) >= eps_tol));
    if run_reduced, kv('EX3.time_ratio_gn_over_red', mean(TIME.gn)/mean(TIME.red)); end
end
kv('EX3.ekf_k1_predicted_z', xp1(1));
kv('EX3.sech2_at_predicted_z', sech(xp1(1)/sys.hmax)^2);
kv('EX3.ekf_k1_gain_z', K1(1));
kv('EX3.n_z', n*ell + n*(ell-1) + ell);
for q = 1:numel(fn)
    zh = [x0_hat(1), o1.(fn{q}).x(1,:)];
    [~, t2, emax] = event_times(X1(1,:), zh, t);
    kv(['EX3.trial1.' fn{q} '.t_stays_within_2m'], t2);
    kv(['EX3.trial1.' fn{q} '.max_err_after_that'], emax);
    zh = [x0_hat(1), o1.(fn{q}).xp(1,:)];
    [~, t2, emax] = event_times(X1(1,:), zh, t);
    kv(['EX3.trial1.' fn{q} '.pred_t_stays_within_2m'], t2);
end
fprintf('\n--- Per-trial RMSE: trial, then z and zdot for %s ---\n', strjoin(names, ', '));
for mc = 1:nMC
    fprintf('TRIAL %3d', mc);
    for q = 1:numel(names), fprintf(' %.6f %.6f', RMSE.(names{q})(mc,1), RMSE.(names{q})(mc,2)); end
    fprintf('\n');
end
fprintf('===== END iSCD-MHE EXAMPLE 3 OUTPUT (v13) =====\n');
diary off;

%% ---- Figure --------------------------------------------------------------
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
np = 3;  gap = .03;  mb = .11;  mt = .14;  ml = .14;  mr = .03;   % panels, gap, and lower, upper, left, right margins (normalized)
ph = (1 - mb - mt - (np-1)*gap)/np;                              % panel height
ha = gobjects(np, 1);
for j = 1:np
    ha(j) = subplot('Position', [ml, 1 - mt - j*ph - (j-1)*gap, 1 - ml - mr, ph]);
end

pl = @(q) [x0_hat, o1.(q).x];          % estimate at k = 0,...,N
hp = @(z) sys.hmax * tanh(z / sys.hmax);
show_nmhe = isfield(o1,'nmhe');

% ---- altitude (carries the legend for all three panels) ----
axes(ha(1)); hold on; box on;
hl = gobjects(0);  lb = {};
hl(end+1) = plot(nan, nan, sty.meas{:});                  lb{end+1} = 'Measured';
hl(end+1) = plot(t, X1(1,:), sty.true{:});                lb{end+1} = 'True';
tmp = pl('mhe');  hl(end+1) = plot(t, tmp(1,:), sty.mhe{:});  lb{end+1} = 'iSCD-MHE';
tmp = pl('ekf');  hl(end+1) = plot(t, tmp(1,:), sty.ekf{:});  lb{end+1} = 'EKF';
tmp = pl('ukf');  hl(end+1) = plot(t, tmp(1,:), sty.ukf{:});  lb{end+1} = 'UKF';
if show_nmhe
    tmp = pl('nmhe'); hl(end+1) = plot(t, tmp(1,:), sty.nmhe{:}); lb{end+1} = 'N-MHE';
end
hl(end+1) = plot(nan, nan, sty.hmax{:});                  lb{end+1} = '$h_{\max}$';
ylabel('$z_k$ (m)'); xlim([0 t(end)]); ylim([0 105]);
xticklabels({}); yticklabels('auto');

% ---- velocity ----
axes(ha(2)); hold on; box on;
plot(t, X1(2,:), sty.true{:});
tmp = pl('mhe');  plot(t, tmp(2,:), sty.mhe{:});
tmp = pl('ekf');  plot(t, tmp(2,:), sty.ekf{:});
tmp = pl('ukf');  plot(t, tmp(2,:), sty.ukf{:});
if show_nmhe
    tmp = pl('nmhe'); plot(t, tmp(2,:), sty.nmhe{:});
end
ylabel('$\dot z_k$ (m/s)'); xlim([0 t(end)]);
xticklabels({}); yticklabels('auto');

% ---- measured and predicted outputs ----
axes(ha(3)); hold on; box on;
plot(t(2:end), Y1, sty.meas{:});
tmp = pl('mhe');  plot(t, hp(tmp(1,:)), sty.mhe{:});
tmp = pl('ekf');  plot(t, hp(tmp(1,:)), sty.ekf{:});
tmp = pl('ukf');  plot(t, hp(tmp(1,:)), sty.ukf{:});
if show_nmhe
    tmp = pl('nmhe'); plot(t, hp(tmp(1,:)), sty.nmhe{:});
end
plot([0 t(end)], sys.hmax*[1 1], sty.hmax{:});
ylabel('$y_k$, $h(\hat x_k)$ (m)'); xlabel('$t_k$ (s)');
xlim([0 t(end)]); ylim([0 35]);
xticklabels('auto'); yticklabels('auto');

legend_above(ha(1), hl, lb, 3, fs_leg);     % one legend for the three panels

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

function xp = f_dynamics(x, u, s)
    % f(x,u): used by the simulation, the EKF, the UKF, the N-MHE, and the
    % warm-start prediction of iSCD-MHE
    xp = [x(1) + s.dt * x(2);
          x(2) + s.dt * (u - s.g - (s.cd/s.m)*x(2)*abs(x(2)))];
end

function y = h_meas(x, s)
    y = s.hmax * tanh(x(1) / s.hmax);
end

function F = f_jacobian(x, ~, s)
    % Jacobian of f with respect to x
    F = [1.0,  s.dt;
         0.0,  1.0 - 2.0*s.dt*(s.cd/s.m)*abs(x(2))];
end

function H = h_jacobian(x, s)
    % Jacobian of h with respect to x
    H = [sech(x(1)/s.hmax)^2,  0.0];
end

function A = scdc_A(x, ~, s)
    % f(x,u) = A(x) x + B(u) u
    A = [1.0,  s.dt;
         0.0,  1.0 - s.dt*(s.cd/s.m)*abs(x(2))];
end

function B = scdc_B(~, u, s)
    B = [0.0;
         s.dt*(1.0 - s.g/u)];
end

function C = scdc_C(x, s)
    % h(x) = C(x) x
    z = x(1);
    if abs(z) < 1e-8
        C = [1.0, 0.0];
    else
        C = [s.hmax*tanh(z/s.hmax)/z, 0.0];
    end
end


%% =================================================================
%%                     SIMULATION
%% =================================================================

function [X, Y] = simulate_quadrotor(x0, U, N, Q, R, s)
    % X(:,k+1) = x_k for k = 0..N,  Y(k) = y_k for k = 1..N
    X = zeros(2, N+1);  Y = zeros(1, N);
    X(:,1) = x0;
    W = chol(Q,'lower') * randn(2, N);      % W(:,k+1) = w_k
    V = sqrt(R) * randn(1, N);              % V(k)     = v_k
    for k = 1:N
        X(:,k+1) = f_dynamics(X(:,k), U(k), s) + W(:,k);
        Y(k)     = h_meas(X(:,k+1), s) + V(k);
    end
end

function [t60, t2, emax] = event_times(z, zh, t)
    % last time with zh > 60 m; first time t2 from which |z - zh| <= 2 m
    % holds through the final sample (NaN counts as > 2 m); and the maximum
    % of |z - zh| from t2 on
    i60 = find(zh > 60, 1, 'last');
    if isempty(i60), t60 = NaN; else, t60 = t(i60); end
    ibad = find(~(abs(z - zh) <= 2), 1, 'last');
    if isempty(ibad), i2 = 1; else, i2 = ibad + 1; end
    if i2 > numel(t)
        t2 = NaN;  emax = NaN;
    else
        t2 = t(i2);  emax = max(abs(z(i2:end) - zh(i2:end)));
    end
end


%% =================================================================
%%                     EXTENDED KALMAN FILTER
%% =================================================================

function out = run_ekf(x0_hat, P0, Y, U, Q, R, N, s)
    x_est = zeros(2,N);  t = zeros(1,N);
    x_pred = zeros(size(x_est));
    xh = x0_hat;  P = P0;
    for k = 1:N
        t0 = tic;
        [xh, P, xp] = ekf_step(xh, P, Y(k), U(k), Q, R, s);
        x_pred(:,k) = xp;
        x_est(:,k) = xh;
        t(k) = toc(t0);
    end
    out.xp = x_pred;
    out.x = x_est;  out.t = t;
end

function [xh, P, xp] = ekf_step(xh, P, y, u, Q, R, s)
    % one EKF step: (xhat_{k-1}, P_{k-1}, y_k, u_{k-1}) -> (xhat_k, P_k)
    xp = f_dynamics(xh, u, s);
    Fk = f_jacobian(xh, u, s);
    Pp = Fk * P * Fk' + Q;
    Hk = h_jacobian(xp, s);
    S  = Hk * Pp * Hk' + R;
    K  = Pp * Hk' / S;
    xh = xp + K * (y - h_meas(xp, s));
    P  = (eye(2) - K*Hk) * Pp;
end


%% =================================================================
%%                     UNSCENTED KALMAN FILTER
%% =================================================================

function out = run_ukf(x0_hat, P0, Y, U, Q, R, N, s)
    ns = 2;
    x_est = zeros(ns, N);  t = zeros(1,N);
    x_pred = zeros(size(x_est));
    xh = x0_hat;  P = P0;

    alpha_u = 1e-3;  kappa_u = 0;  beta_u = 2;
    lam = alpha_u^2*(ns+kappa_u) - ns;
    Wm = [lam/(ns+lam), repmat(1/(2*(ns+lam)),1,2*ns)];
    Wc = Wm;  Wc(1) = Wc(1) + (1 - alpha_u^2 + beta_u);

    for k = 1:N
        t0 = tic;
        Psq = (ns+lam)*P;  Psq = (Psq+Psq')/2;
        [Lp, flag] = chol(Psq,'lower');
        if flag > 0, Lp = chol(Psq + 1e-6*eye(ns),'lower'); end
        sig = [xh, xh+Lp, xh-Lp];

        sp = zeros(ns, 2*ns+1);
        for si = 1:2*ns+1
            sp(:,si) = f_dynamics(sig(:,si), U(k), s);
        end
        xp = sp * Wm';
        x_pred(:,k) = xp;
        Pp = Q;
        for si = 1:2*ns+1
            dx = sp(:,si) - xp;
            Pp = Pp + Wc(si)*(dx*dx');
        end

        zs = zeros(1, 2*ns+1);
        for si = 1:2*ns+1
            zs(si) = h_meas(sp(:,si), s);
        end
        zp = zs * Wm';

        Pzz = R;  Pxz = zeros(ns,1);
        for si = 1:2*ns+1
            dz = zs(si) - zp;
            Pzz = Pzz + Wc(si)*dz^2;
            Pxz = Pxz + Wc(si)*(sp(:,si)-xp)*dz;
        end

        if Pzz < 1e-12, K = zeros(ns,1); else, K = Pxz/Pzz; end
        xh = xp + K*(Y(k) - zp);
        P  = Pp - K*Pzz*K';  P = (P+P')/2;
        x_est(:,k) = xh;
        t(k) = toc(t0);
    end
    out.xp = x_pred;
    out.x = x_est;  out.t = t;
end


%% =================================================================
%%                     iSCD-MHE
%% =================================================================

function out = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, ...
                           H_reg, P_reg, s, solver, predict_prior)
    % solver = 'quadprog' : full QP in zeta = [chi; omega; nu] (as in the paper)
    % solver = 'reduced'  : chi = H^{-1} g of Proposition 1 (no QP solver)
    n = 2;  pm = 1;
    x_est = zeros(n, N);  t = zeros(1, N);  iters = nan(1, N);  dfinal = nan(1, N);
    ratios = [];  nfail = 0;
    Qinv = inv(Q);  Rinv = 1/R;

    if strcmp(solver,'quadprog')
        qp_opts = optimoptions('quadprog','Display','off', ...
                               'Algorithm','interior-point-convex');
    else
        qp_opts = [];
    end
    mdl.A = @(x,u) scdc_A(x, u, s);
    mdl.B = @(x,u) scdc_B(x, u, s);
    mdl.C = @(x)   scdc_C(x, s);
    % Gauss-Newton MHE: the reduced QP of the first-order model of f and h
    % along traj, that is, Gamma_k replaced by F_k'. f(x) ~ f(xi) + F(xi)(x - xi)
    % gives the pair (F(xi), b) with b*u = f(xi,u) - F(xi) xi, and h(x) ~ h(xi) + H(xi)(x - xi)
    % gives C = H(xi) and the shifted measurement y - (h(xi) - H(xi) xi).
    mdlg.A = @(x,u) f_jacobian(x, u, s);
    mdlg.B = @(x,u) (f_dynamics(x, u, s) - f_jacobian(x, u, s)*x)/u;
    mdlg.C = @(x)   h_jacobian(x, s);

    % ---- arrival cost of the first window ----
    x_bar = x0_hat;  P_arr = P0;          % predict_prior = false
    if predict_prior                      % paper: prior for x_0 predicted to x_1
        x_bar = f_dynamics(x0_hat, U(1), s);
        Ab    = mdl.A(x0_hat, U(1));
        P_arr = Ab*P0*Ab' + Q;
    end

    traj = x_bar;                         % initial trajectory of window 1
    x_pred = zeros(n, size(x_est, 2));    % predicted estimates

    for k = 1:N
        t0 = tic;
        L = min(k, ell);                  % window length
        x_pred(:,k) = traj(:,L);          % predicted estimate of x_k
        y_win = Y(k-L+1 : k);               % y_{k+1-ell},...,y_k
        u_win = U(k-L+2 : k);               % u_{k+1-ell},...,u_{k-1}
        Parr_inv = inv(P_arr);

        if strcmp(solver,'quadprog')
            [H_qp, fv, ix] = full_qp_cost(Parr_inv, Qinv, Rinv, x_bar, n, pm, L, H_reg);
        end

        % ---- SCDC iteration ----
        d_prev = NaN;
        for iter = 1:rho_max
            if strcmp(solver,'quadprog')
                [Aeq, beq] = full_qp_constraints(traj, y_win, u_win, mdl, ix, n, pm, L);
                [zeta, ~, flag] = quadprog(H_qp, fv, [],[], Aeq, beq, [],[],[], qp_opts);
                if flag <= 0 || isempty(zeta), nfail = nfail + 1; break; end
                traj_new = reshape(zeta(1:n*L), n, L);
            else
                if strcmp(solver,'gn')
                    yg = y_win;
                    for sl = 1:L
                        yg(:,sl) = y_win(:,sl) - (h_meas(traj(:,sl), s) - h_jacobian(traj(:,sl), s)*traj(:,sl));
                    end
                    [Hr, gr] = reduced_qp(traj, x_bar, Parr_inv, Qinv, Rinv, yg, u_win, mdlg);
                else
                    [Hr, gr] = reduced_qp(traj, x_bar, Parr_inv, Qinv, Rinv, y_win, u_win, mdl);
                end
                traj_new = reshape(Hr \ gr, n, L);
            end
            delta = norm(traj_new(:) - traj(:));
            traj  = traj_new;
            iters(k) = iter;  dfinal(k) = delta;
            if iter > 1 && d_prev > 0, ratios(end+1) = delta/d_prev; end %#ok<AGROW>
            d_prev = delta;
            if delta < eps_tol, break; end
        end
        if isnan(iters(k)), iters(k) = 0; end

        x_est(:,k) = traj(:,L);

        % ---- arrival cost of the next window (SCDC matrices at xhat_{k,1-ell}) ----
        if k >= ell                       % the next window shifts
            A_bar = mdl.A(traj(:,1), u_win(1));           % u_{k+1-ell}
            C_bar = mdl.C(traj(:,1));
            P_arr = riccati_update(P_arr, A_bar, C_bar, Q, R, P_reg);
            x_bar = traj(:,2);
        end

        % ---- warm start of the next window: shift and predict with u_k ----
        if k < N
            if k >= ell, traj = traj(:,2:L); end      % shift
            traj = [traj, f_dynamics(traj(:,end), U(k+1), s)];
        end
        t(k) = toc(t0);
    end
    out.xp = x_pred;
    out.x = x_est;  out.t = t;  out.iters = iters;
    out.ratios = ratios;  out.nfail = nfail;  out.dfinal = dfinal;
end

function [H_qp, fv, ix] = full_qp_cost(Parr_inv, Qinv, Rinv, x_bar, n, pm, ell, H_reg)
    % cost (1/2) zeta' H zeta + f' zeta of the paper, zeta = [chi; omega; nu]
    nchi = n*ell;  nom = n*(ell-1);  nz = nchi + nom + pm*ell;
    ix.chi = @(j) (j+ell-1)*n + (1:n);
    ix.om  = @(j) nchi + (j+ell-1)*n + (1:n);
    ix.nu  = @(j) nchi + nom + (j+ell-1)*pm + (1:pm);
    ix.nz  = nz;
    H_qp = zeros(nz);
    H_qp(ix.chi(1-ell), ix.chi(1-ell)) = 2*Parr_inv;
    for j = 1-ell:-1, H_qp(ix.om(j), ix.om(j)) = 2*Qinv; end
    for j = 1-ell:0,  H_qp(ix.nu(j), ix.nu(j)) = 2*Rinv; end
    H_qp = (H_qp + H_qp')/2 + H_reg*eye(nz);
    fv = zeros(nz,1);
    fv(ix.chi(1-ell)) = -2*Parr_inv*x_bar;
end

function [Aeq, beq] = full_qp_constraints(traj, y_win, u_win, mdl, ix, n, pm, ell)
    % pseudo-linear constraints with the SCDC matrices frozen along traj
    nd = n*(ell-1);
    Aeq = zeros(nd + pm*ell, ix.nz);  beq = zeros(nd + pm*ell, 1);
    for j = 1-ell:-1                          % chi_{j+1} = A chi_j + B u + omega_j
        row = (j+ell-1)*n + (1:n);
        u_j = u_win(j+ell);
        Aeq(row, ix.chi(j+1)) =  eye(n);
        Aeq(row, ix.chi(j))   = -mdl.A(traj(:,j+ell), u_j);
        Aeq(row, ix.om(j))    = -eye(n);
        beq(row)              =  mdl.B(traj(:,j+ell), u_j) * u_j;
    end
    for j = 1-ell:0                           % y = C chi_j + nu_j
        row = nd + (j+ell-1)*pm + (1:pm);
        Aeq(row, ix.chi(j)) = mdl.C(traj(:,j+ell));
        Aeq(row, ix.nu(j))  = eye(pm);
        beq(row)            = y_win(:, j+ell);
    end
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

function P = riccati_update(P, A, C, Q, R, P_reg)
    % one-step-predicted covariance recursion of the paper
    S = C*P*C' + R;
    K = A*P*C' / S;
    P = A*P*A' - K*S*K' + Q;
    P = (P + P')/2 + P_reg*eye(size(P,1));
end


%% =================================================================
%%                     NONLINEAR MHE (fmincon)
%% =================================================================

function out = run_nmhe_fmincon(x0_hat, P0, Y, U, Q, R, N, ell, H_reg, P_reg, s, predict_prior)
    n = 2;  pm = 1;
    x_est = zeros(n, N);  t = zeros(1, N);  nfail = 0;
    nchi = n*ell;  nom = n*(ell-1);  nz = nchi + nom + pm*ell;

    chi_idx = @(j) (j+ell-1)*n + (1:n);
    om_idx  = @(j) nchi + (j+ell-1)*n + (1:n);
    nu_idx  = @(j) nchi + nom + (j+ell-1)*pm + 1;

    opt = optimoptions('fmincon','Display','off', ...
        'Algorithm','interior-point', ...
        'SpecifyObjectiveGradient',true, ...
        'SpecifyConstraintGradient',true, ...
        'MaxFunctionEvaluations',5000, ...
        'MaxIterations',500, ...
        'OptimalityTolerance',1e-8);

    x_bar = x0_hat;  P_arr = P0;
    if predict_prior                      % prior predicted to x_1 with the Jacobian of f
        x_bar = f_dynamics(x0_hat, U(1), s);
        Fb    = f_jacobian(x0_hat, U(1), s);
        P_arr = Fb*P0*Fb' + Q;
    end
    Qinv = inv(Q);  Rinv = 1/R;
    Z0 = zeros(nz, 1);

    traj = x_bar;                         % initial trajectory of window 1
    x_pred = zeros(n, N);

    for k = 1:N
        t0 = tic;
        L = min(k, ell);                  % window length
        x_pred(:,k) = traj(:,L);
        nchi = n*L;  nom = n*(L-1);  nz = nchi + nom + pm*L;
        chi_idx = @(j) (j+L-1)*n + (1:n);
        om_idx  = @(j) nchi + (j+L-1)*n + (1:n);
        nu_idx  = @(j) nchi + nom + (j+L-1)*pm + 1;
        if numel(Z0) ~= nz, Z0 = zeros(nz, 1); end   % growing window: zero disturbance guess
        y_win = Y(k-L+1 : k);
        u_win = U(k-L+2 : k);
        Parr_inv = inv(P_arr);

        H_mat = zeros(nz);
        H_mat(chi_idx(1-L), chi_idx(1-L)) = 2*Parr_inv;
        for j = 1-L:-1, H_mat(om_idx(j), om_idx(j)) = 2*Qinv; end
        for j = 1-L:0,  H_mat(nu_idx(j), nu_idx(j)) = 2*Rinv; end
        H_mat = (H_mat + H_mat')/2 + H_reg*eye(nz);
        fv = zeros(nz,1);
        fv(chi_idx(1-L)) = -2*Parr_inv*x_bar;

        for j = 1-L:0, Z0(chi_idx(j)) = traj(:,j+L); end

        aux.H = H_mat; aux.fv = fv; aux.u_win = u_win; aux.y_win = y_win;
        aux.s = s; aux.ell = L; aux.n = n; aux.pm = pm;
        aux.chi_idx = chi_idx; aux.om_idx = om_idx; aux.nu_idx = nu_idx;
        aux.nz = nz;

        obj_fun = @(Z) nmhe_objective(Z, aux);
        nl_con  = @(Z) nmhe_constraints(Z, aux);

        [Z_opt, ~, flag] = fmincon(obj_fun, Z0, [],[],[],[],[],[], nl_con, opt);
        if flag > 0
            Z0 = Z_opt;
            for j = 1-L:0, traj(:,j+L) = Z_opt(chi_idx(j)); end
        else
            nfail = nfail + 1;            % the warm start is kept as the estimate
        end
        x_est(:,k) = traj(:,L);

        % arrival cost with the Jacobians of f and h
        if k >= ell                       % the next window shifts
            F_bar = f_jacobian(traj(:,1), u_win(1), s);
            H_bar = h_jacobian(traj(:,1), s);
            P_arr = riccati_update(P_arr, F_bar, H_bar, Q, R, P_reg);
            x_bar = traj(:,2);
        end

        if k < N
            if k >= ell, traj = traj(:,2:L); end      % shift
            traj = [traj, f_dynamics(traj(:,end), U(k+1), s)];
        end
        t(k) = toc(t0);
    end
    out.xp = x_pred;
    out.x = x_est;  out.t = t;  out.nfail = nfail;
end

function [J, grad] = nmhe_objective(Z, a)
    J = 0.5*Z'*a.H*Z + a.fv'*Z;
    if nargout > 1
        grad = a.H*Z + a.fv;
    end
end

function [c, ceq, Dc, Dceq] = nmhe_constraints(Z, a)
    c = [];  Dc = [];
    n = a.n;  pm = a.pm;  ell = a.ell;  s = a.s;
    nceq = n*(ell-1) + pm*ell;
    ceq  = zeros(nceq, 1);
    if nargout > 2
        Dceq = sparse(a.nz, nceq);      % fmincon expects the transpose of the Jacobian
    end
    for j = 1-ell : -1
        row = (j+ell-1)*n + (1:n);
        chi_j   = Z(a.chi_idx(j));
        chi_jp1 = Z(a.chi_idx(j+1));
        om_j    = Z(a.om_idx(j));
        u_j     = a.u_win(j+ell);
        ceq(row) = chi_jp1 - f_dynamics(chi_j, u_j, s) - om_j;
        if nargout > 2
            Fj = f_jacobian(chi_j, u_j, s);
            Dceq(a.chi_idx(j),   row) = -Fj';
            Dceq(a.chi_idx(j+1), row) =  eye(n);
            Dceq(a.om_idx(j),    row) = -eye(n);
        end
    end
    off = n*(ell-1);
    for j = 1-ell : 0
        row = off + (j+ell-1)*pm + 1;
        chi_j = Z(a.chi_idx(j));
        nu_j  = Z(a.nu_idx(j));
        ceq(row) = a.y_win(j+ell) - h_meas(chi_j, s) - nu_j;
        if nargout > 2
            Hj = h_jacobian(chi_j, s);
            Dceq(a.chi_idx(j), row) = -Hj';
            Dceq(a.nu_idx(j),  row) = -1;
        end
    end
end


%% =================================================================
%%                     MACHINE-READABLE OUTPUT
%% =================================================================

function kv(name, value)
    % one machine-readable result line, KEY name = value, with 17 significant
    % digits; python/check_claims.py reads these lines
    fprintf('KEY %s = %.17g\n', name, value);
end
