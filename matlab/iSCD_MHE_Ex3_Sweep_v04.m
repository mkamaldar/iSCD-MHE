% =========================================================================
% iSCD_MHE_Ex3_Sweep_v04.m
%
% Example 1 of the paper (quadrotor with a rangefinder of limited range),
% disturbance-free sweep over the initial altitude estimate:
%   M. Kamaldar, "Jacobian-Free Moving-Horizon Estimation via Iterated
%   State- and Control-Dependent Quadratic Programs."
% Generates Table 1 and the numbers of the two paragraphs of Example 1
% that discuss Table 1.
%
% The file name, the log, and the KEY names keep the example number of an
% earlier draft ("Ex3"). README.md has the map to the paper.
%
% Requires : MATLAB (no toolbox). The results of the paper are from
%            MATLAB R2023a Update 5.
% Produces : iSCD_MHE_Ex3_sweep_output_matlab.txt (KEY lines SWEEP.*)
%
% Data: w_k = 0, v_k = 0, initial estimate [zhat_0; 0] with zhat_0 in
% {10,20,30,40,50,60,80,100,150} m (the paper reports 20, 40, 60, 80,
% 100, and 150 m), and P_0 = I_2. Two rangefinders:
%   'tanh': y = hmax*tanh(z/hmax),         C(x) = [y/z, 0], dh/dz = sech^2(z/hmax)
%   'clip': y = max(-hmax, min(z, hmax)),  C(x) = [y/z, 0], dh/dz = 1 (|z| < hmax), 0 otherwise
% Estimators (columns of the log):
%   'ekf'  : EKF
%   'mhe'  : iSCD-MHE, linear solve of Proposition 1
%   'mhe1' : iSCD-MHE with the iteration limit rho = 1
%   'gnj'  : GN-MHE of the paper, full steps (Jacobians of f and h in the
%            QP and in the arrival-cost update)
%   'lsj'  : GN-MHE of the paper with the Armijo line search: step a in
%            {1, 2^-1, ..., 2^-30}, the largest a with
%            J(X + a d) <= J(X) + 1e-4 a J'(X) d, and a zero step if no a
%            is accepted
%   'gn', 'ls' : as 'gnj' and 'lsj', with the SCDC matrices in the
%            arrival-cost update (the paper reports their result for
%            zhat_0 = 150 m with the saturating rangefinder)
% Metric t_rec: first time from which |z_k - zhat_k| <= 2 m holds through
% t = 6 s (Inf if |z_K - zhat_K| > 2 m), for the estimates and for the
% predicted estimates. For each estimator, the log prints t_rec of the
% estimates, t_rec of the predicted estimates, and the RMSE.
%
% The KEY lines "windows_istar_eq_rho" count the windows with i* = 15,
% also for 'mhe1', whose iteration limit is 1. For 'mhe1', this count is
% therefore zero, although each of its windows ends at its limit.
% =========================================================================

sys.m = 1.5; sys.cd = 0.25; sys.g = 9.81; sys.hmax = 30.0; sys.dt = 0.05;
N = 120;  Q = diag([1e-3, 5e-2]);  R = 0.5;
ell = 12;  rho_max = 15;  eps_tol = 1e-6;  H_reg = 1e-8;  P_reg = 1e-5;
x0_true = [10.0; 0.0];  P0 = eye(2);
U = sys.g + 0.5*sin(1:N);
z0_list = [10 20 30 40 50 60 80 100 150];
sensors = {'tanh', 'clip'};
est = {'ekf', 'mhe', 'gn', 'ls', 'gnj', 'lsj', 'mhe1'};
if exist('OCTAVE_VERSION', 'builtin'), plat = 'GNU Octave'; tag = 'octave'; else, plat = 'MATLAB'; tag = 'matlab'; end
log_name = ['iSCD_MHE_Ex3_sweep_output_' tag '.txt'];
if exist(log_name, 'file'), delete(log_name); end
diary(log_name);
fprintf('\n===== BEGIN iSCD-MHE EXAMPLE 3 SWEEP OUTPUT (v04) =====\n');
fprintf('script: %s.m\npaper: iSCD_MHE_journal_v61.tex, Example 1\n', mfilename);
fprintf('run date: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
fprintf('platform: %s %s on %s\nrandom numbers: none (noise-free data)\n', plat, version, computer);
fprintf('initial estimate [zhat_0; 0], P_0 = I_2; t_rec: first time from which |z - zhat| <= 2 m through t = 6 s\n');
t = (0:N)*sys.dt;
res = struct();
for q = 1:2
    s = sys;  s.clip = strcmp(sensors{q}, 'clip');
    X = simulate_det(x0_true, U, N, s);
    Y = zeros(1, N);  for k = 1:N, Y(k) = h_meas(X(:,k+1), s); end
    fprintf('\n--- sensor: %s (true altitude between %.4f m and %.4f m) ---\n', sensors{q}, min(X(1,:)), max(X(1,:)));
    res.zmin = min(X(1,:));  res.zmax = max(X(1,:));
    fprintf('gn, ls: Gauss-Newton MHE (full step, Armijo) with the SCDC matrices in the arrival-cost update; gnj, lsj: with the Jacobians; mhe1: iSCD-MHE with rho = 1\n');
    fprintf('%8s | %21s | %21s | %21s | %21s | %21s | %21s | %21s\n', 'zhat_0', 'EKF t_rec pred RMSE', 'iSCD-MHE t_rec  RMSE', 'gn t_rec  RMSE', 'ls t_rec RMSE', 'gnj t_rec  RMSE', 'lsj t_rec  RMSE', 'mhe1 t_rec  RMSE');
    for i = 1:numel(z0_list)
        x0_hat = [z0_list(i); 0];
        o.ekf = run_ekf(x0_hat, P0, Y, U, Q, R, N, s);
        o.mhe = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, H_reg, P_reg, s, 'reduced', true, 'scdc');
        o.gn  = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, H_reg, P_reg, s, 'gn', true, 'scdc');
        o.ls  = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, H_reg, P_reg, s, 'gnls', true, 'scdc');
        o.gnj = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, H_reg, P_reg, s, 'gn', true, 'jac');
        o.lsj = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, H_reg, P_reg, s, 'gnls', true, 'jac');
        o.mhe1 = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, 1, eps_tol, H_reg, P_reg, s, 'reduced', true, 'scdc');
        fprintf('%8.0f', z0_list(i));
        for e = 1:numel(est)
            zh = [x0_hat(1), o.(est{e}).x(1,:)];
            [tr, rm] = recovery(X(1,:), zh, t, ell);
            zp = [x0_hat(1), o.(est{e}).xp(1,:)];
            [trp, ~] = recovery(X(1,:), zp, t, ell);
            fprintf(' | %6.2f %6.2f s %8.3f m', tr, trp, rm);
            res.(sensors{q}).(est{e})(i,:) = [tr, rm, trp];
            if e > 1
                it = o.(est{e}).iters(ell:N);
                res.(sensors{q}).([est{e} '_its'])(i,:) = [mean(it), max(it), sum(it == rho_max), sum(o.(est{e}).dfinal(ell:N) >= eps_tol), o.(est{e}).nevals, ...
                    max(o.(est{e}).gradn(ell:N)), o.(est{e}).gradn(N), o.(est{e}).costf(N), max(abs(o.(est{e}).x(1,ell:N) - X(1,ell+1:N+1)))];
            end
        end
        fprintf('\n');
    end
end
fprintf('\n--- Machine-readable results (KEY name = value; t_rec = Inf if no recovery) ---\n');
kv('SWEEP.true_z_min', res.zmin);  kv('SWEEP.true_z_max', res.zmax);
for q = 1:2
    for e = 1:numel(est)
        for i = 1:numel(z0_list)
            pre = sprintf('SWEEP.%s.z%d.%s.', sensors{q}, z0_list(i), est{e});
            kv([pre 't_rec'], res.(sensors{q}).(est{e})(i,1));
            kv([pre 't_rec_pred'], res.(sensors{q}).(est{e})(i,3));
            kv([pre 'rmse_z'], res.(sensors{q}).(est{e})(i,2));
            if e > 1
                kv([pre 'istar_mean'], res.(sensors{q}).([est{e} '_its'])(i,1));
                kv([pre 'istar_max'], res.(sensors{q}).([est{e} '_its'])(i,2));
                kv([pre 'windows_istar_eq_rho'], res.(sensors{q}).([est{e} '_its'])(i,3));
                kv([pre 'windows_final_delta_ge_eps'], res.(sensors{q}).([est{e} '_its'])(i,4));
                if e == 4 || e == 6, kv([pre 'cost_evaluations'], res.(sensors{q}).([est{e} '_its'])(i,5)); end
                kv([pre 'grad_norm_final_max'], res.(sensors{q}).([est{e} '_its'])(i,6));
                kv([pre 'grad_norm_final_K'], res.(sensors{q}).([est{e} '_its'])(i,7));
                kv([pre 'cost_final_K'], res.(sensors{q}).([est{e} '_its'])(i,8));
                kv([pre 'max_abs_err_z'], res.(sensors{q}).([est{e} '_its'])(i,9));
            end
        end
    end
end
fprintf('===== END iSCD-MHE EXAMPLE 3 SWEEP OUTPUT (v04) =====\n');
diary off;

%% =================================================================
%%                     FUNCTIONS
%% =================================================================

function xp = f_dynamics(x, u, s)
    % f(x,u): used by the simulation, the EKF, the UKF, the N-MHE, and the
    % warm-start prediction of iSCD-MHE
    xp = [x(1) + s.dt * x(2);
          x(2) + s.dt * (u - s.g - (s.cd/s.m)*x(2)*abs(x(2)))];
end

function y = h_meas(x, s)
    % s.clip = false: y = hmax*tanh(z/hmax);  s.clip = true: y = max(-hmax, min(z, hmax))
    if s.clip, y = max(-s.hmax, min(x(1), s.hmax)); else, y = s.hmax * tanh(x(1) / s.hmax); end
end

function F = f_jacobian(x, ~, s)
    % Jacobian of f with respect to x
    F = [1.0,  s.dt;
         0.0,  1.0 - 2.0*s.dt*(s.cd/s.m)*abs(x(2))];
end

function H = h_jacobian(x, s)
    % Jacobian of h with respect to x
    if s.clip, H = [double(abs(x(1)) < s.hmax), 0.0]; else, H = [sech(x(1)/s.hmax)^2, 0.0]; end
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
        C = [h_meas(x, s)/z, 0.0];
    end
end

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

function out = run_iscdmhe(x0_hat, P0, Y, U, Q, R, N, ell, rho_max, eps_tol, ...
                           H_reg, P_reg, s, solver, predict_prior, arrival)
    % arrival = 'scdc' : SCDC matrices in the arrival-cost update (Pk_update)
    % arrival = 'jac'  : Jacobians of f and h in the arrival-cost update
    % solver = 'quadprog' : full QP in zeta = [chi; omega; nu] (as in the paper)
    % solver = 'reduced'  : chi = H^{-1} g of Proposition 1 (no QP solver)
    % solver = 'gn'       : full Gauss-Newton step (F_k' in place of Gamma_k)
    % solver = 'gnls'     : Gauss-Newton direction with Armijo backtracking (armijo_step)
    n = 2;  pm = 1;
    x_est = zeros(n, N);  t = zeros(1, N);  iters = nan(1, N);  dfinal = nan(1, N);
    ratios = [];  nfail = 0;  nevals = 0;  gradn = nan(1, N);  costf = nan(1, N);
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
                if strcmp(solver,'gn') || strcmp(solver,'gnls')
                    yg = y_win;
                    for sl = 1:L
                        yg(:,sl) = y_win(:,sl) - (h_meas(traj(:,sl), s) - h_jacobian(traj(:,sl), s)*traj(:,sl));
                    end
                    [Hr, gr] = reduced_qp(traj, x_bar, Parr_inv, Qinv, Rinv, yg, u_win, mdlg);
                else
                    [Hr, gr] = reduced_qp(traj, x_bar, Parr_inv, Qinv, Rinv, y_win, u_win, mdl);
                end
                traj_new = reshape(Hr \ gr, n, L);
                if strcmp(solver,'gnls')   % Armijo backtracking on the cost of MHE_k along the Gauss-Newton direction
                    [traj_new, ne] = armijo_step(traj, traj_new, Hr, x_bar, Parr_inv, Qinv, Rinv, y_win, u_win, s);
                    nevals = nevals + ne;
                end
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
        % ---- gradient of the cost of MHE_k at the returned trajectory. The reduced QP of the
        % first-order model at traj has the cost chi'*Hg*chi - 2*gg'*chi + const, whose gradient at
        % chi = traj, 2*(Hg*traj(:) - gg), equals the gradient of |F_k(chi)|^2 in the weight Wbar_k.
        yg2 = y_win;
        for sl = 1:L
            yg2(:,sl) = y_win(:,sl) - (h_meas(traj(:,sl), s) - h_jacobian(traj(:,sl), s)*traj(:,sl));
        end
        [Hg, gg] = reduced_qp(traj, x_bar, Parr_inv, Qinv, Rinv, yg2, u_win, mdlg);
        gradn(k) = norm(2*(Hg*traj(:) - gg));
        costf(k) = mhe_cost(traj, x_bar, Parr_inv, Qinv, Rinv, y_win, u_win, s);

        if k >= ell                       % the next window shifts
            if strcmp(arrival, 'jac')
                A_bar = mdlg.A(traj(:,1), u_win(1));
                C_bar = mdlg.C(traj(:,1));
            else
                A_bar = mdl.A(traj(:,1), u_win(1));           % u_{k+1-ell}
                C_bar = mdl.C(traj(:,1));
            end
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
    out.gradn = gradn;  out.costf = costf;
    out.xp = x_pred;
    out.x = x_est;  out.t = t;  out.iters = iters;
    out.nevals = nevals;  out.ratios = ratios;  out.nfail = nfail;  out.dfinal = dfinal;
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

function J = mhe_cost(X, x_bar, Pinv, Qinv, Rinv, y_win, u_win, s)
    % cost of MHE_k after elimination of the disturbances: |F_k(chi)|^2 in the weight Wbar_k
    ell = size(X, 2);
    e = X(:,1) - x_bar;  J = e'*Pinv*e;
    for sl = 1:ell
        v = y_win(:,sl) - h_meas(X(:,sl), s);  J = J + v'*Rinv*v;
        if sl < ell
            w = X(:,sl+1) - f_dynamics(X(:,sl), u_win(:,sl), s);  J = J + w'*Qinv*w;
        end
    end
end

function [X_new, ne] = armijo_step(X, X_gn, B, x_bar, Pinv, Qinv, Rinv, y_win, u_win, s)
    % d = X_gn - X is the Gauss-Newton direction, B = F'^T Wbar F' is its matrix, and the
    % directional derivative of the cost at X along d is -2 d'Bd. Accept the largest
    % a in {1, 1/2, ..., 2^-30} with J(X + a d) <= J(X) - 1e-4 * a * 2 d'Bd.
    % If no a is accepted, the step is zero. ne counts the evaluations of the cost.
    d = X_gn(:) - X(:);  slope = -2*(d'*B*d);
    J0 = mhe_cost(X, x_bar, Pinv, Qinv, Rinv, y_win, u_win, s);  ne = 1;
    X_new = X;
    if slope >= 0, return; end
    a = 1;
    for it = 0:30
        Xa = reshape(X(:) + a*d, size(X));
        Ja = mhe_cost(Xa, x_bar, Pinv, Qinv, Rinv, y_win, u_win, s);  ne = ne + 1;
        if Ja <= J0 + 1e-4*a*slope, X_new = Xa; return; end
        a = a/2;
    end
end

function X = simulate_det(x0, U, N, s)
    % noise-free trajectory x_0, ..., x_N
    X = zeros(2, N+1);  X(:,1) = x0;
    for k = 1:N, X(:,k+1) = f_dynamics(X(:,k), U(k), s); end
end

function [trec, rmse] = recovery(z, zh, t, ell)
    % trec: first time from which |z - zhat| <= 2 m through the final sample (Inf if none)
    % rmse: RMSE of z over k >= ell (t(1) corresponds to k = 0)
    e = abs(z - zh);
    ib = find(~(e <= 2), 1, 'last');
    if isempty(ib), i2 = 1; else, i2 = ib + 1; end
    if i2 > numel(t), trec = Inf; else, trec = t(i2); end
    idx = ell+1:numel(t);
    rmse = sqrt(mean(e(idx).^2));
end

function kv(name, value)
    fprintf('KEY %s = %.17g\n', name, value);
end
