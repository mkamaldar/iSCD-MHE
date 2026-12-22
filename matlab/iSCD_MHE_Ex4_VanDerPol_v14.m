% =========================================================================
% iSCD_MHE_Ex4_VanDerPol_v14.m
%
% Example 2 of the paper (Van der Pol oscillator with a cubic measurement):
%   M. Kamaldar, "Jacobian-Free Moving-Horizon Estimation via Iterated
%   State- and Control-Dependent Quadratic Programs."
% Part 3 of this script generates the floating-point values of Example 2:
% the run of K = 200 time steps with bounded deterministic disturbances,
% the constants of Theorem 2, and the comparison of the error bound with
% the estimation errors, for the inflations 2.5e6 and 1e4, and the
% estimation errors without inflation. The bounds that the paper states
% as verified are confirmed by interval arithmetic in
% checks/example2_interval_check.py.
%
% Parts 1 and 2 (five parameter pairs, one window) evaluate constants of
% earlier drafts of the paper. The paper does not report them.
%
% The file name, the log, and the KEY names keep the example number of an
% earlier draft ("Ex4", "Example 4"). README.md has the map to the paper.
%
% Requires : MATLAB (no toolbox); each QP is solved by the linear system
%            of Proposition 1. The results of the paper are from MATLAB
%            R2023a Update 5.
% Produces : iSCD_MHE_Ex4_output_matlab.txt, the log of the results, with
%            machine-readable KEY lines.
% =========================================================================

%% ---- User settings -----------------------------------------------------
if exist('OCTAVE_VERSION','builtin')
    log_name = 'iSCD_MHE_Ex4_output_octave.txt';
else
    log_name = 'iSCD_MHE_Ex4_output_matlab.txt';
end

%% ---- Parameters -----------------------------------------------------------
par.Ts    = 0.02;
par.ell   = 3;
par.rho   = 20;
par.eps   = 1e-10;
par.xbarX = 0.30;                    % radius of the ball X = D
par.ngrid = 21;                      % grid points per block for the minimum of the Gramian over D^N
par.ubar  = 0.05;
par.x1    = [0.15; -0.10];           % first state of the window
par.off   = [0.08; -0.08];           % warm-start offset, all slots
par.w0    = 0.02;                    % wbar / sigma
par.v0    = 0.02;                    % vbar / sigma
par.pi0   = 0.05;                    % prior error / sigma
% unit weights: P = I, Q = I, R = 1
par.pl = 1; par.pb = 1; par.ql = 1; par.qb = 1; par.rl = 1; par.rb = 1;

% Part 3 (Theorem 2 of the paper): first pair, K3 time steps
par.K3     = 200;                    % time steps of the run (windows k = ell,...,K3)
par.xbarX3 = 0.25;                   % radius of the ball X
par.r3     = 0.05;                   % tube radius r, D = X_r
par.w3     = 1e-5;                   % wbar
par.v3     = 1e-5;                   % vbar
par.pl3    = 2.5e6;                  % covariance floor p_lower (Remark floor)
par.pi3    = 0.02;                   % error of the prior estimate, pi_ell
par.off3   = [0.02; -0.02];          % offset of the initial trajectory, all slots

pairs    = [0.005 0.0005; 0.015 0.0015; 0.030 0.0030; 0.100 0.0100; 0.500 0.0500];
sig_list = [0.01 0.02 0.05 0.1 0.2 0.5 1];
i_sweep  = 4;                        % pair used in the sigma sweep

%% ---- Part 1: five pairs, sigma = 1 ----------------------------------------
np = size(pairs,1);
res = cell(np,1);
for q = 1:np
    res{q} = run_window(pairs(q,1), pairs(q,2), 1, par);
end

%% ---- Part 2: sigma sweep ---------------------------------------------------
ns = numel(sig_list);
sw_res = zeros(1,ns);  sw_bnd = zeros(1,ns);  sw_J = zeros(1,ns);  sw_it = zeros(1,ns);
for q = 1:ns
    r = run_window(pairs(i_sweep,1), pairs(i_sweep,2), sig_list(q), par);
    sw_res(q) = r.kkt_res;  sw_bnd(q) = r.kkt_bnd;  sw_J(q) = r.J;  sw_it(q) = r.iters;
end
slope_res = polyfit(log(sig_list), log(sw_res), 1);
slope_bnd = polyfit(log(sig_list), log(sw_bnd), 1);

%% ---- Part 3: hypotheses of Theorem 2 and the bound (52) -------
t3 = theorem3_study(pairs(1,1), pairs(1,2), par);
% the same run without inflation (P_1 = I, recursion (27) of the paper) and with p_lower = 1e4
parF = par;  parF.pl3 = 0;    tF0 = theorem3_study(pairs(1,1), pairs(1,2), parF);
parF.pl3 = 1e4;               tF4 = theorem3_study(pairs(1,1), pairs(1,2), parF);

%% ---- Output -----------------------------------------------------------------
if exist(log_name,'file'), delete(log_name); end
diary(log_name);
fprintf('\n===== BEGIN iSCD-MHE EXAMPLE 4 OUTPUT (v14) =====\n');
fprintf('script: %s.m\n', mfilename);
fprintf('paper: iSCD_MHE_journal_v41.tex, Example 4\n');
fprintf('run date: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
if exist('OCTAVE_VERSION','builtin'), plat = 'GNU Octave'; else, plat = 'MATLAB'; end
fprintf('platform: %s %s on %s\n', plat, version, computer);
fprintf('random numbers: none (deterministic data)\n');
fprintf('Ts = %g, ell = %d, rho = %d, eps = %g, xbarX = %g, ubar = %g\n', ...
        par.Ts, par.ell, par.rho, par.eps, par.xbarX, par.ubar);
fprintf('x_1 = [%g; %g], offset = [%g; %g], wbar = %g sigma, vbar = %g sigma, pi_0 = %g sigma\n', ...
        par.x1, par.off, par.w0, par.v0, par.pi0);

fprintf('\n--- Part 1: five pairs (sigma = 1) ---\n');
fprintf('%-16s %10s %10s %8s %8s %4s %5s %11s %11s\n', '(mu, varsigma)', 'Lhat', 'sprad(M'')', ...
        'L_M', 'vtheta_3', 'i*', 'i_ub', '|grad L|', 'kKKT sqrtJ', 'bnd_dist', 'res/bnd', 'res/bnd_d');
for q = 1:np
    r = res{q};
    if r.LM < 1, s_ub = sprintf('%d', r.i_ub); else, s_ub = '---'; end
    fprintf('(%5.3f, %6.4f) %10.3e %10.3e %8.4f %8.4f %4d %5s %11.3e %11.3e %11.3e %9.6f %9.6f\n', ...
            pairs(q,1), pairs(q,2), r.Lhat, r.sprad, r.LM, r.theta_l, r.iters, s_ub, ...
            r.kkt_res, r.kkt_bnd, r.kkt_bnd_d, r.kkt_res/r.kkt_bnd, r.kkt_res/r.kkt_bnd_d);
end

fprintf('\n--- Per-pair constants (sigma = 1) ---\n');
fprintf('alpha_N: minimum over a grid of D^N (%d points per block); alpha_N true: along the true trajectory.\n', par.ngrid);
fprintf('%-7s %10s %10s %12s %12s %9s %8s %10s %10s %10s %11s\n', 'mu', 'alpha_3', 'alpha_2', ...
        'alpha_3 true', 'alpha_2 true', 'delta_1', 'mu_w', 'Lhat/mu', 'vth3/mu', 'L_M/mu', 'L_M/Lhat');
for q = 1:np
    r = res{q};  mu = pairs(q,1);
    fprintf('%-7.3f %10.3e %10.3e %12.3e %12.3e %9.4f %8.4f %10.3e %10.3f %10.3f %11.3e\n', mu, ...
            r.alpha_l, r.alpha_lm1, r.alpha_l_true, r.alpha_lm1_true, r.delta(1), r.mu_w, ...
            r.Lhat/mu, r.theta_l/mu, r.LM/mu, r.LM/r.Lhat);
end

fprintf('\n--- Gains of (gains), N = ell (sigma = 1) ---\n');
fprintf('%-7s %10s %10s %10s %10s %10s %10s %10s %10s\n', 'mu', 'L_f', 'L_h', 'gamma_p', ...
        'gamma_w', 'gamma_v', 'vtheta_3', 'vth_{0,2}', 'psi_{p,2}');
for q = 1:np
    r = res{q};
    fprintf('%-7.3f %10.3e %10.3e %10.3f %10.3f %10.3f %10.4f %10.4f %10.3f\n', pairs(q,1), ...
            r.Lf, r.Lh, r.gam_p, r.gam_w, r.gam_v, r.theta_l, r.theta0_lm1, r.psi_p_lm1);
end

fprintf('\n--- Error of the iterates and the bound of Corollary (iterates) (sigma = 1) ---\n');
fprintf('%-7s %12s %12s %12s %16s %14s\n', 'mu', 'e_k warm', 'e_k final', 'ebar_k(beta)', 'vth3*e_warm+ebar', 'ebar/e_final');
for q = 1:np
    r = res{q};
    fprintf('%-7.3f %12.4e %12.4e %12.4f %16.4f %14.1f\n', pairs(q,1), r.err0, r.errf, r.gk, r.theta_l*r.err0 + r.gk, r.gk/r.errf);
end

fprintf('\n--- Spectral radius of M'' at the final iterate for three central-difference steps (sigma = 1) ---\n');
fprintf('%-7s %14s %14s %14s\n', 'mu', 'step 1e-5', 'step 1e-6', 'step 1e-7');
for q = 1:np
    r = res{q};
    fprintf('%-7.3f %14.4e %14.4e %14.4e\n', pairs(q,1), r.sprad_steps);
end

fprintf('\n--- Hypotheses and thresholds (sigma = 1) ---\n');
fprintf('%-7s %12s %12s %12s %10s %12s %14s\n', 'mu', 'max|x_true|', 'max|x_warm|', ...
        'max|x_iter|', 'all in X', 'vth3<1/mu_w', 'p_floor');
for q = 1:np
    r = res{q};
    if r.theta_l < 1/r.mu_w, s_p = sprintf('%.3e', r.p_floor); else, s_p = '---'; end
    fprintf('%-7.3f %12.4f %12.4f %12.4f %10d %12d %14s\n', pairs(q,1), ...
            r.max_true, r.max_warm, r.max_iter, r.in_X, r.theta_l < 1/r.mu_w, s_p);
end
fprintf('p_floor: (mu_w gamma_p)^2/(1 - (mu_w vartheta_ell)^2); lambda_e < 1 if and only if mu_w vartheta_ell < 1 and p_lower > p_floor.\n');

fprintf('\n--- Residual constants and checks (sigma = 1) ---\n');
fprintf('%-7s %11s %11s %11s %11s %11s %13s %13s\n', 'mu', 'kappa_KKT', 'kappa_delta', ...
        'kappa_feas', 'sqrt(J)', 'delta_i*', 'feas res i=1', 'kfeas*delta_1');
for q = 1:np
    r = res{q};
    fprintf('%-7.3f %11.3e %11.3e %11.3e %11.3e %11.3e %13.3e %13.3e\n', pairs(q,1), ...
            r.kKKT, r.kdel, r.kfeas, sqrt(r.J), r.delta(end), r.feas1, r.kfeas*r.delta(1));
end
fprintf('max over the pairs of the frozen-QP stationarity residual (zero in exact arithmetic) = %.2e\n', ...
        max(cellfun(@(r) r.kkt_frozen, res)));
fprintf('max over the pairs of kappa_delta*delta_i*/kappa_KKT = %.3e\n', ...
        max(cellfun(@(r) r.kdel*r.delta(end)/r.kKKT, res)));

fprintf('\n--- Displacements delta_{k|i} (sigma = 1) ---\n');
for q = 1:np
    fprintf('mu = %5.3f :', pairs(q,1));  fprintf(' %.3e', res{q}.delta);  fprintf('\n');
end

fprintf('\n--- Sigma sweep, (mu, varsigma) = (%g, %g) ---\n', pairs(i_sweep,1), pairs(i_sweep,2));
fprintf('%-8s %12s %12s %12s %4s\n', 'sigma', '|grad L|', 'kKKT sqrtJ', 'ratio', 'i*');
for q = 1:ns
    fprintf('%-8.3g %12.4e %12.4e %12.4f %4d\n', sig_list(q), sw_res(q), sw_bnd(q), ...
            sw_res(q)/sw_bnd(q), sw_it(q));
end
fprintf('log-log slope of the residual = %.4f, of the bound = %.4f\n', slope_res(1), slope_bnd(1));

fprintf('\n--- Part 3: Theorem (coupled_iss), (mu, varsigma) = (%g, %g), windows k = %d,...,%d ---\n', ...
        pairs(1,1), pairs(1,2), par.ell, par.K3);
fprintf('X: ball of radius %g, r = %g, D = X_r: ball of radius %g; wbar = %g, vbar = %g; unit weights Q = I, R = 1\n', ...
        par.xbarX3, par.r3, par.xbarX3 + par.r3, par.w3, par.v3);
fprintf('(A1) max |x_k| over the run                 = %.4f (<= %g: %d)\n', t3.max_true, par.xbarX3, t3.max_true <= par.xbarX3);
fprintf('alpha_circ,N (true trajectory), N = %d, %d    = %.4e, %.4e\n', par.ell-1, par.ell, t3.alpha0);
fprintf('L_o,N of (LO),                  N = %d, %d    = %.4e, %.4e\n', par.ell-1, par.ell, t3.LO);
fprintf('alpha_N = (sqrt(alpha_circ,N) - L_o,N r)^2, N = %d, %d = %.4e, %.4e\n', par.ell-1, par.ell, t3.alpha);
fprintf('gamma_p, gamma_w, gamma_v (N = ell)         = %.4f, %.4f, %.4f\n', t3.gam);
fprintf('(C1) vartheta_ell = %.6f, mu_w = %.6f, c_e = %.6f, lambda_e = %.6f < 1 : %d\n', t3.theta, t3.mu_w, t3.ce, t3.lam, t3.C1);
fprintf('threshold: lambda_e < 1 iff p_lower > %.6e; enforced p_lower = %.4e\n', t3.p_floor, par.pl3);
fprintf('min over the run of lambda_min(P_{k+1-ell}) = %.4e (>= p_lower: %d)\n', t3.pmin, t3.pmin >= par.pl3);
fprintf('pi_ell = %.6f, V_ell = %.6f; ebar = %.6e, dbar = %.6e, (1 - lambda_e) r = %.6e, dbar/(1 - lambda_e) = %.6e; region: %d\n', ...
        t3.pi_ell, t3.V_ell, t3.eb, t3.dbar, (1 - t3.lam)*par.r3, t3.dbar/(1 - t3.lam), t3.region);
fprintf('max over k >= ell+1 of pi_k - e_k(xhat_{k|0}) = %.3e (<= 0 expected)\n', t3.pidom);
fprintf('max over k of r_k = max{Vbar_k, c_e Vbar_k + ebar} = %.6f (<= r: %d)\n', t3.rmax, t3.rmax <= par.r3);
fprintf('statement (i):  max over k and i of e_k(xhat_{k|i}) = %.4f (<= r: %d)\n', t3.emax, t3.emax <= par.r3);
fprintf('statement (ii): max over k of V_k / right-hand side of (Vk_iss) = %.6f\n', t3.Vratio_max);
ix3 = par.ell:par.K3;
fprintf('statement (iii): estimation error |x_k - xhat_k|: max = %.4e, at k = K3: %.4e\n', max(t3.err(ix3)), t3.err(end));
fprintf('                 right-hand side of (xk_iss):     min = %.6e, max = %.6e, at k = K3: %.6e\n', min(t3.bnd(ix3)), max(t3.bnd(ix3)), t3.bnd(end));
fprintf('                 ratio bound/error: min = %.2f, max = %.1f, at k = K3: %.1f; violations: %d\n', t3.ratio, t3.bnd(end)/t3.err(end), t3.viol);
fprintf('                 window error max over k, i >= 1 of e_k(xhat_{k|i}) = %.4e; min ratio bound/window error = %.2f\n', max(t3.ewin(par.ell:end)), t3.ratio_win);
fprintf('max i_* = %d, max displacement at termination = %.1e\n', t3.its_max, t3.dmax);
idx3 = par.ell:par.K3;
fprintf('same run without inflation: min lambda_min(P) = %.4f; max over k and i >= 1 of e_k(xhat_{k|i}) = %.4e\n', tF0.pmin, max(tF0.ewin(idx3)));
fprintf('same run with p_lower = 1e4: lambda_e = %.6f, region %d; max over k and i >= 1 of e_k(xhat_{k|i}) = %.4e; right-hand side of (xk_iss) in [%.4e, %.4e]; violations: %d\n', ...
        tF4.lam, tF4.region, max(tF4.ewin(idx3)), min(tF4.bnd(idx3)), max(tF4.bnd(idx3)), tF4.viol);

fprintf('\n--- Machine-readable results (KEY name = value) ---\n');
for q = 1:np
    r = res{q};  pre = sprintf('EX4.pair%d.', q);
    kv([pre 'mu'], pairs(q,1));  kv([pre 'varsigma'], pairs(q,2));
    kv([pre 'Lhat'], r.Lhat);  kv([pre 'sprad_Mprime'], r.sprad);
    kv([pre 'rel_diff_Lhat_sprad'], abs(r.Lhat - r.sprad)/r.sprad);
    kv([pre 'istar'], r.iters);  kv([pre 'final_delta'], r.delta(end));
    kv([pre 'stationarity_residual'], r.kkt_res);
    kv([pre 'rhs_finite_KKT'], r.kkt_bnd_d);
    kv([pre 'ratio_residual_rhs'], r.kkt_res/r.kkt_bnd_d);
    kv([pre 'max_norm_true'], r.max_true);  kv([pre 'max_norm_warm'], r.max_warm);
    kv([pre 'max_norm_iter'], r.max_iter);
end
kv('EX4.part3.windows', par.K3 - par.ell + 1);
kv('EX4.part3.max_norm_true', t3.max_true);
kv('EX4.part3.alpha_circ_3', t3.alpha0(2));  kv('EX4.part3.alpha_3', t3.alpha(2));
kv('EX4.part3.mu_w_vartheta', t3.mu_w*t3.theta);
kv('EX4.part3.p_floor', t3.p_floor);  kv('EX4.part3.p_lower', par.pl3);
kv('EX4.part3.c_e', t3.ce);  kv('EX4.part3.lambda_e', t3.lam);
kv('EX4.part3.V_ell', t3.V_ell);  kv('EX4.part3.dbar', t3.dbar);
kv('EX4.part3.one_minus_lambda_r', (1 - t3.lam)*par.r3);
kv('EX4.part3.max_err_all_iterates', t3.emax);
kv('EX4.part3.max_err_iterates_i_ge_1', max(t3.ewin(par.ell:end)));
kv('EX4.part3.rhs_xk_iss_min', min(t3.bnd(ix3)));  kv('EX4.part3.rhs_xk_iss_max', max(t3.bnd(ix3)));
kv('EX4.part3.min_ratio_rhs_over_err', t3.ratio_win);
kv('EX4.part3.violations', t3.viol);
kv('EX4.floor0.pmin', tF0.pmin);  kv('EX4.floor0.max_err_iterates_i_ge_1', max(tF0.ewin(idx3)));
kv('EX4.floor1e4.lambda_e', tF4.lam);  kv('EX4.floor1e4.region', tF4.region);
kv('EX4.floor1e4.max_err_iterates_i_ge_1', max(tF4.ewin(idx3)));
kv('EX4.floor1e4.rhs_xk_iss_min', min(tF4.bnd(idx3)));  kv('EX4.floor1e4.rhs_xk_iss_max', max(tF4.bnd(idx3)));
kv('EX4.floor1e4.violations', tF4.viol);
fprintf('===== END iSCD-MHE EXAMPLE 4 OUTPUT (v14) =====\n');
diary off;

%% =================================================================
%%                     LOCAL FUNCTIONS
%% =================================================================

function r = run_window(mu, vs, sigma, par)
    Ts = par.Ts;  ell = par.ell;  n = 2;  p = 1;
    wbar = par.w0*sigma;  vbar = par.v0*sigma;  pi0 = par.pi0*sigma;

    mdl.A = @(x,u) [1, Ts; -Ts, 1 + Ts*mu*(1 - x(1)^2)];
    mdl.B = @(x,u) [0; Ts];
    mdl.C = @(x)   [1 + vs*x(1)^2, 0];
    f  = @(x,u) mdl.A(x,u)*x + mdl.B(x,u)*u;
    hm = @(x)   mdl.C(x)*x;
    % Jacobians of f and h, used to evaluate the stationarity residual alone
    Fx = @(x,u) [1, Ts; -Ts - 2*Ts*mu*x(1)*x(2), 1 + Ts*mu*(1 - x(1)^2)];
    Hx = @(x)   [1 + 3*vs*x(1)^2, 0];

    % ---- data of the window k = ell: slot s holds x_s ----
    kk  = 1:ell-1;
    u_w = par.ubar * cos(0.5 * kk * Ts);                 % u_1,...,u_{ell-1}
    Xw  = zeros(n, ell);  Yw = zeros(p, ell);
    Xw(:,1) = par.x1;
    for s = 1:ell
        if s < ell
            phi = 3*pi/4 - (s-1)*pi/2;
            Xw(:,s+1) = f(Xw(:,s), u_w(s)) + wbar*[cos(phi); sin(phi)];
        end
        Yw(:,s) = hm(Xw(:,s)) + vbar*(-1)^(s+1);
    end
    x_bar = par.x1 + pi0*[1; 1]/sqrt(2);
    Pinv = eye(n)/par.pb;  Qinv = eye(n)/par.qb;  Rinv = 1/par.rb;   % unit weights

    % ---- SCDC iteration (reduced form of Proposition 1) ----
    traj = Xw + repmat(par.off, 1, ell);                 % warm start
    err0 = max(sqrt(sum((traj - Xw).^2, 1)));            % e_k of the warm start
    max_warm = max(sqrt(sum(traj.^2,1)));
    max_iter = 0;  delta = [];
    for it = 1:par.rho
        xi = traj;
        [H, g, T, Cc, W, Rr, theta, Yv] = reduced_qp(xi, x_bar, Pinv, Qinv, Rinv, Yw, u_w, mdl);
        chi  = H \ g;
        traj = reshape(chi, n, ell);
        delta(end+1) = norm(traj(:) - xi(:)); %#ok<AGROW>
        max_iter = max(max_iter, max(sqrt(sum(traj.^2,1))));
        if it == 1, feas1 = feas_residual(traj, T, theta, Cc, Yv, Yw, u_w, f, hm); end
        if delta(end) < par.eps, break; end
    end
    iters = it;

    % ---- final iterate: disturbance estimates, cost, multipliers ----
    ed  = T*chi - theta;                  % [chi_1 - xbar; w_hat_1; ...; w_hat_{ell-1}]
    w_h = reshape(ed(n+1:end), n, ell-1);
    v_h = reshape(Yv - Cc*chi, p, ell);
    J   = ed'*W*ed + (Yv - Cc*chi)'*Rr*(Yv - Cc*chi);
    lam = 2*Qinv*w_h;                     % lambda_j = 2 Q^{-1} w_hat_j
    mul = 2*Rinv*v_h;                     % mu_j     = 2 R^{-1} v_hat_j

    % gradient of the Lagrangian with respect to chi (nonlinear and frozen)
    G = zeros(n, ell);  Gf = zeros(n, ell);
    for s = 1:ell
        gs = zeros(n,1);
        if s == 1, gs = gs + 2*Pinv*(traj(:,1) - x_bar); end
        if s > 1,  gs = gs + lam(:,s-1); end
        gn = gs - Hx(traj(:,s))'*mul(:,s);
        gf = gs - mdl.C(xi(:,s))'*mul(:,s);
        if s < ell
            gn = gn - Fx(traj(:,s), u_w(s))'*lam(:,s);
            gf = gf - mdl.A(xi(:,s), u_w(s))'*lam(:,s);
        end
        G(:,s) = gn;  Gf(:,s) = gf;
    end

    % ---- spectral radius of M'(xstar) by central differences at the final iterate ----
    Nn = n*ell;  hs_list = [1e-5 1e-6 1e-7];  sprad_steps = zeros(1,3);
    for qs = 1:3
        hs = hs_list(qs);  DM = zeros(Nn);
        for q = 1:Nn
            e = zeros(Nn,1);  e(q) = hs;
            DM(:,q) = (solve_reduced(reshape(chi + e, n, ell), x_bar, Pinv, Qinv, Rinv, Yw, u_w, mdl) ...
                     - solve_reduced(reshape(chi - e, n, ell), x_bar, Pinv, Qinv, Rinv, Yw, u_w, mdl))/(2*hs);
        end
        sprad_steps(qs) = max(abs(eig(DM)));
    end

    % ---- constants of the paper ----
    c = theory_constants(mu, vs, sigma, Xw, mdl, u_w, par);

    r = c;
    r.iters = iters;  r.delta = delta;  r.J = J;
    r.kkt_res = norm(G(:));  r.kkt_frozen = norm(Gf(:));
    r.err0 = err0;
    r.errf = max(sqrt(sum((traj - Xw).^2, 1)));          % e_k of the final iterate
    r.gk   = c.gam_p*pi0/sqrt(par.pl) + c.Om(wbar, vbar);   % g_k(beta), beta = pi_0^2/p_lower
    r.sprad = sprad_steps(2);  r.sprad_steps = sprad_steps;      % the table uses the step 1e-6
    r.kkt_bnd = (c.kKKT + c.kdel*delta(end))*sqrt(J);   % right-hand side of a bound of an earlier draft
    Ja = (traj(:,1)-x_bar)'*Pinv*(traj(:,1)-x_bar);
    r.kkt_bnd_d = (c.kKKT + c.kdel*delta(end))*sqrt(J - Ja);   % disturbance-cost form
    if iters >= 2, r.Lhat = max(delta(2:end)./delta(1:end-1)); else, r.Lhat = NaN; end
    if c.LM < 1 && delta(1) > 0
        r.i_ub = min(par.rho, max(1, 2 + floor(log(par.eps/delta(1))/log(c.LM))));
    else
        r.i_ub = NaN;
    end
    r.feas1    = feas1;
    r.max_true = max(sqrt(sum(Xw.^2,1)));
    r.max_warm = max_warm;  r.max_iter = max_iter;
    r.in_X = max([r.max_true, max_warm, max_iter, norm(x_bar)]) <= par.xbarX;
end

function t = theorem3_study(mu, vs, par)
    % Verifies the hypotheses of Theorem 2 for the windows k = ell,...,K
    % of one run with bounded deterministic disturbances and evaluates the bound (52).
    Ts = par.Ts;  ell = par.ell;  n = 2;  K = par.K3;  ub = par.ubar;
    xbX = par.xbarX3;  r = par.r3;  xbD = xbX + r;  wbar = par.w3;  vbar = par.v3;  pl = par.pl3;
    ql = 1;  qb = 1;  rl = 1;                                  % unit weights Q = I, R = 1

    mdl.A = @(x,u) [1, Ts; -Ts, 1 + Ts*mu*(1 - x(1)^2)];
    mdl.B = @(x,u) [0; Ts];
    mdl.C = @(x)   [1 + vs*x(1)^2, 0];
    f  = @(x,u) mdl.A(x,u)*x + mdl.B(x,u)*u;
    hm = @(x)   mdl.C(x)*x;

    % ---- true trajectory x_1,...,x_K, inputs u_1,...,u_{K-1}, measurements y_1,...,y_K ----
    U = ub*cos(0.5*(1:K)*Ts);
    X = zeros(n,K);  Y = zeros(1,K);  X(:,1) = par.x1;
    for k = 1:K
        if k < K
            phi = 3*pi/4 - (k-1)*pi/2;
            X(:,k+1) = f(X(:,k), U(k)) + wbar*[cos(phi); sin(phi)];
        end
        Y(k) = hm(X(:,k)) + vbar*(-1)^(k+1);
    end
    t.max_true = max(sqrt(sum(X.^2,1)));

    % ---- constants of (A2), (A3) on D = X_r (ball of radius xbD) ----
    LA = 2*Ts*mu*xbD;  LC = 2*vs*xbD;  ab = sqrt(1 + Ts^2) + Ts*mu;  cb = 1 + vs*xbD^2;   % abar
    Lf = LA*xbX;  Lh = LC*xbX;

    % ---- observability along the true trajectory and on the tube (Proposition 4) ----
    a0 = [inf inf];                                            % N = ell-1, N = ell
    for k = ell:K
        Xw = X(:,k-ell+1:k);  uw = U(k-ell+1:k-1);
        a0(1) = min(a0(1), min(eig(gramian(Xw, uw, mdl, ell-1, 1/rl))));
        a0(2) = min(a0(2), min(eig(gramian(Xw, uw, mdl, ell,   1/rl))));
    end
    Nn = [ell-1, ell];  LO = zeros(1,2);
    for q = 1:2
        N = Nn(q);  aN = max(1,ab)^(N-1);
        m = 0:N-1;
        LO(q) = sqrt(sum((ab.^m*LC + m.*ab.^(m-1)*cb*LA).^2)/rl);   % L_{o,N} of (53)
    end
    al = (sqrt(a0) - LO*r).^2;   al(LO*r >= sqrt(a0)) = 0;
    t.alpha0 = a0;  t.LO = LO;  t.alpha = al;

    % ---- gains for N = ell, condition (C1), constants of Theorem 2 ----
    kk.ell = ell; kk.ql = ql; kk.qb = qb; kk.rl = rl; kk.ab = ab; kk.cb = cb; kk.Lf = Lf; kk.Lh = Lh;
    g3 = gains(ell, al(2), kk);
    th = g3.vth;  muw = max(1, ab + Lf);  sp = sqrt(pl);
    ce  = sqrt(th^2 + g3.gam_p^2/pl);  lam = muw*ce;
    t.theta = th;  t.mu_w = muw;  t.ce = ce;  t.lam = lam;  t.C1 = lam < 1;
    t.p_floor = (muw*g3.gam_p)^2/(1 - (muw*th)^2);
    eb   = g3.Om(wbar, vbar)/(1 - th);          % ebar_k = Omega(wbar_k, vbar_k)/(1 - vartheta) (all window maxima equal wbar, vbar)
    dbar = muw*eb + wbar;
    t.eb = eb;  t.dbar = dbar;
    t.gam = [g3.gam_p, g3.gam_w, g3.gam_v];

    % ---- iSCD-MHE with the covariance floor of Remark (floor): P_1 + pl I, recursion + pl I ----
    Q = eye(n);  R = 1;  Qinv = eye(n);  Rinv = 1;
    P_arr = eye(n) + pl*eye(n);
    x_bar = X(:,1) + par.pi3*[1; 1]/sqrt(2);
    traj  = X(:,1:ell) + repmat(par.off3, 1, ell);
    ewin = nan(1,K);  err = nan(1,K);  Vk = nan(1,K);  bnd = nan(1,K);  Vb = nan(1,K);  its = nan(1,K);
    emax = 0;  pmin = inf;  dmax = 0;  pidom = -inf;  rmax = 0;
    for k = ell:K
        Xw = X(:,k-ell+1:k);  uw = U(k-ell+1:k-1);  yw = Y(k-ell+1:k);
        e0 = max(sqrt(sum((traj - Xw).^2, 1)));
        pik = norm(Xw(:,1) - x_bar);
        if k > ell, pidom = max(pidom, pik - e0); end          % pi_k - e_k(xhat_{k|0}) <= 0 for k >= ell+1
        Vk(k) = max(pik, e0);
        if k == ell, Vb(k) = Vk(k); else, Vb(k) = lam*Vb(k-1) + dbar; end
        rk = max(Vb(k), ce*Vb(k) + eb);  rmax = max(rmax, rk);
        emax = max(emax, e0);  pmin = min(pmin, min(eig(P_arr)));
        Pinv = inv(P_arr);  ew = 0;
        for it = 1:par.rho
            xi = traj;
            [H, g] = reduced_qp(xi, x_bar, Pinv, Qinv, Rinv, yw, uw, mdl);
            traj = reshape(H\g, n, ell);
            emax = max(emax, max(sqrt(sum((traj - Xw).^2, 1))));
            ew = max(ew, max(sqrt(sum((traj - Xw).^2, 1))));   % e_k(xhat_{k|i}), i >= 1
            dl = norm(traj(:) - xi(:));
            if dl < par.eps, break; end
        end
        its(k) = it;  dmax = max(dmax, dl);
        err(k) = norm(Xw(:,ell) - traj(:,ell));  ewin(k) = ew;
        bnd(k) = ce*Vb(k) + eb;
        % arrival-cost update with the floor, and warm start
        Ab = mdl.A(traj(:,1), uw(1));  Cb = mdl.C(traj(:,1));
        S  = Cb*P_arr*Cb' + R;
        P_arr = Ab*P_arr*Ab' + Q - Ab*P_arr*Cb'*(S\(Cb*P_arr*Ab')) + pl*eye(n);
        P_arr = (P_arr + P_arr')/2;
        x_bar = traj(:,2);
        if k < K, traj = [traj(:,2:ell), f(traj(:,ell), U(k))]; end
    end
    t.V_ell = Vk(ell);  t.pi_ell = par.pi3;
    t.region = (t.V_ell <= r) && (dbar <= (1 - lam)*r);
    t.pidom = pidom;  t.rmax = rmax;
    t.emax = emax;  t.pmin = pmin;  t.its_max = max(its);  t.dmax = dmax;
    t.err = err;  t.bnd = bnd;  t.Vk = Vk;  t.Vb = Vb;
    idx = ell:K;
    t.ratio = [min(bnd(idx)./err(idx)), max(bnd(idx)./err(idx))];
    t.Vratio_max = max(Vk(idx)./Vb(idx));
    t.viol = sum(err(idx) > bnd(idx)) + sum(Vk(idx) > Vb(idx)*(1 + 1e-12)) + sum(ewin(idx) > bnd(idx));
    t.ewin = ewin;  t.ratio_win = min(bnd(idx)./ewin(idx));
end

function fr = feas_residual(traj, T, theta, Cc, Yv, Yw, u_w, f, hm)
    % square root of the left-hand side of (finite_feas): nonlinear
    % constraint residuals of the iterate with its QP disturbance estimates
    [n, ell] = size(traj);  chi = traj(:);
    ed  = T*chi - theta;  w_h = reshape(ed(n+1:end), n, ell-1);
    v_h = reshape(Yv - Cc*chi, size(Yw,1), ell);
    ss = 0;
    for s = 1:ell
        if s < ell
            ss = ss + norm(traj(:,s+1) - f(traj(:,s), u_w(s)) - w_h(:,s))^2;
        end
        ss = ss + norm(Yw(:,s) - hm(traj(:,s)) - v_h(:,s))^2;
    end
    fr = sqrt(ss);
end

function c = theory_constants(mu, vs, sigma, Xw, mdl, u_w, par)
    Ts = par.Ts;  ell = par.ell;  xb = par.xbarX;  ub = par.ubar;
    wbar = par.w0*sigma;  vbar = par.v0*sigma;
    pl = par.pl; pb = par.pb; ql = par.ql; qb = par.qb; rl = par.rl; rb = par.rb;

    % (A2), (A3) on the ball of radius xb
    LA = 2*Ts*mu*xb;  LB = 0;  LC = 2*vs*xb;
    ab = sqrt(1 + Ts^2) + Ts*mu;  bb = Ts;  cb = 1 + vs*xb^2;   % abar
    al = max(1, ab)^(ell-1);
    Lf = LA*xb + LB*ub;  Lh = LC*xb;

    % Proposition 2 (LM_constants)
    tau = sum(ab.^(0:ell-1));  wl = min(1/pb, 1/qb);  wu = max(1/pl, 1/ql);  eta = tau^2/wl;
    thb = xb + sqrt(ell-1)*bb*ub;  yb = sqrt(ell)*(cb*xb + vbar);
    gb  = (1 + ab)*wu*thb + cb*yb/rl;
    LH  = 2*(1 + ab)*wu*LA + 2*cb*LC/rl;
    Lg  = wu*(LA*thb + (1 + ab)*LB*ub) + LC*yb/rl;
    c.LM = eta*(Lg + eta*LH*gb);

    c.Lf = Lf;  c.Lh = Lh;

    % Proposition 2 of an earlier draft (X = D, and thus xbar_D = xb)
    c.kKKT  = 2*sqrt(Lf^2/ql + Lh^2/rl);
    c.kdel  = 2*sqrt(LA^2/ql + LC^2/rl);
    c.kfeas = sqrt(Lf^2 + Lh^2);

    % observability constants: minimum over a grid of D^N of the smallest
    % eigenvalue of the Gramian (gramian) with R^{-1} = 1/rb, and the value
    % along the true trajectory
    c.alpha_l        = gramian_min(mdl, ell,   1/rb, xb, par.ngrid);
    c.alpha_lm1      = gramian_min(mdl, ell-1, 1/rb, xb, par.ngrid);
    c.alpha_l_true   = min(eig(gramian(Xw, u_w, mdl, ell,   1/rb)));
    c.alpha_lm1_true = min(eig(gramian(Xw, u_w, mdl, ell-1, 1/rb)));

    % gains (gains) for N = ell and N = ell-1
    k.ell = ell; k.ql = ql; k.qb = qb; k.rl = rl; k.ab = ab; k.cb = cb; k.Lf = Lf; k.Lh = Lh;
    gl   = gains(ell,   c.alpha_l,   k);
    glm1 = gains(ell-1, c.alpha_lm1, k);
    c.theta_l = gl.vth;  c.gam_p = gl.gam_p;  c.gam_w = gl.gam_w;  c.gam_v = gl.gam_v;  c.Om = gl.Om;
    c.theta0_lm1 = glm1.vth0;  c.psi_p_lm1 = glm1.psi_p;

    % condition (C1) and the bound (55)
    c.mu_w = max(1, ab + Lf);
    if c.theta_l < 1/c.mu_w
        c.p_floor = (c.mu_w*gl.gam_p)^2/(1 - (c.mu_w*c.theta_l)^2);  % lambda_e < 1 iff p_lower > p_floor
    else
        c.p_floor = NaN;
    end
end

function G = gains(N, alphaN, k)
    % constants (gains) of the paper for the horizon N and the observability constant alphaN
    aN      = max(1, k.ab)^(N-1);                       % abar_N
    sN      = sum(k.ab.^(0:N-2));                       % s_N (zero for N = 1)
    sj      = arrayfun(@(j) sum(k.ab.^(0:j-2)), 1:N);   % s_1,...,s_N
    sNt     = sqrt(sum(sj.^2));                         % tilde s_N
    sgj     = arrayfun(@(j) sqrt(sum(k.ab.^(2*(0:j-2)))), 1:N);  % sigma_1,...,sigma_N
    sgN     = sgj(end);                                 % sigma_N
    sgNt    = sqrt(sum(sgj.^2));                        % tilde sigma_N
    psiN    = aN/sqrt(alphaN*k.rl);                     % psi_N
    G.psi_p = psiN;                                     % reported in the per-pair table
    G.gam_p = sqrt(k.rl*psiN^2 + k.qb*(k.cb*psiN*sgNt + sgN)^2);
    G.gam_w = 0;                                        % not used
    G.gam_v = 0;                                        % not used
    gp = G.gam_p;  gw = G.gam_w;  gv = G.gam_v;  ql = k.ql;  rl = k.rl;  ell = k.ell;
    G.Om    = @(w,v) gp*sqrt((ell-1)*w.^2/ql + ell*v.^2/rl);   % Omega_N(w,v) = gamma_p Jbar(w,v)^(1/2)
    G.vth0  = NaN;                                      % not used
    G.vth   = G.Om(k.Lf, k.Lh);                         % vartheta_N = Omega_N(L_f, L_h)
end

function amin = gramian_min(mdl, N, Rinv, xb, ng)
    % minimum over a grid of the smallest eigenvalue of O_{k,N}(xi). The
    % matrices A and C of this example depend on xi_j through xi_{j,(1)}^2
    % alone and not on the input, and thus the grid is over the first
    % components c_s in [0, xb] of the N blocks (ng points per block).
    gridv = linspace(0, xb, ng);
    idx = ones(1, N);  amin = inf;
    while true
        O = zeros(2);  Phi = eye(2);
        for s = 1:N
            xs = [gridv(idx(s)); 0];
            Cs = mdl.C(xs);
            O  = O + Phi'*Cs'*Rinv*Cs*Phi;
            if s < N, Phi = mdl.A(xs, 0)*Phi; end
        end
        amin = min(amin, min(eig((O + O')/2)));
        q = N;                                   % next grid index (odometer)
        while q >= 1 && idx(q) == ng, idx(q) = 1; q = q - 1; end
        if q == 0, break; end
        idx(q) = idx(q) + 1;
    end
end

function xo = solve_reduced(xin, x_bar, Pinv, Qinv, Rinv, y_win, u_win, mdl)
    % iteration map M: state block of the QP solution for the linearization trajectory xin
    [Hm, gm] = reduced_qp(xin, x_bar, Pinv, Qinv, Rinv, y_win, u_win, mdl);
    xo = Hm \ gm;
end

function O = gramian(Xw, u_w, mdl, N, Rinv)
    % O_{k,N} of Definition 1 for the window whose last slot is x_k:
    % sum over the last N slots of Phi' C' R^{-1} C Phi, Phi anchored at
    % the first of these slots
    [n, ell] = size(Xw);
    O = zeros(n);  Phi = eye(n);
    for s = ell-N+1 : ell
        Cs = mdl.C(Xw(:,s));
        O  = O + Phi'*Cs'*Rinv*Cs*Phi;
        if s < ell, Phi = mdl.A(Xw(:,s), u_w(s))*Phi; end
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


%% =================================================================
%%                     MACHINE-READABLE OUTPUT
%% =================================================================

function kv(name, value)
    % one machine-readable result line, KEY name = value, with 17 significant
    % digits; python/check_claims.py reads these lines
    fprintf('KEY %s = %.17g\n', name, value);
end
