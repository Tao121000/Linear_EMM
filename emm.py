import numpy as np
import casadi as ca
import time
from collections import deque
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import control as ct
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from scipy.linalg import solve_triangular

# ==============================================================================
#                               配置中心 (Config)
# ==============================================================================
class Config:
    # --- 1. 控制器权重 ---
    Q_WEIGHTS = [20.0, 0.1, 10.0]  
    R_WEIGHT = 5.0

    # --- 2. 仿真参数 ---
    DT    = 0.1
    T_SIM = 30.0
    
    # --- 3. 约束模式 ---
    USE_SOFT_CONSTRAINTS = True
    
    # --- 4. 预测与学习 ---
    N_HORIZON = 15    
    N_GP_DATA = 50     # [修改] 改为 50 个离线数据点
    
    # --- 5. GP 超参数设置 ---
    # 如果为 True，则每次拟合 GP 时使用最大似然估计自动寻找最佳超参数
    # 如果为 False，则使用手动提供的固定超参数 (GP_L, GP_sf, GP_NOISE)
    OPTIMIZE_GP_HYPERPARAMS = True
    
    # --- 6. 求解器配置 ---
    SOLVER_TOL = 1e-3
    MAX_ITER = 350
    MAX_CPU_TIME = 3.0 

# ==============================================================================
#                            核心逻辑 (Core Logic)
# ==============================================================================

class GroundTruthAUV:
    """ 真实 AUV 物理模型 (保持不变) """
    def __init__(self):
        self.p = {
            "m": 30.48,           
            "Iyy": 3.45,         
            "xG": 0.0,            
            "zG": 0.0196,        
            "xB": 0.0,            
            "zB": 0.0,           
            
            "W": 299.0,           
            "B": 306.0,          
            
            "Z_w_dot": -35.5,    
            "Z_q_dot": -1.93,     
            "M_w_dot": -1.93,    
            "M_q_dot": -4.88,     
            
            "Z_w": -28.6 * 2.0,   
            "Z_q": -5.22 * 2.0,   
            "M_w": 24.0 * 2.0,    
            "M_q": -2.0 * 2.0,    
            
            "Z_ww": -131.0,       
            "Z_qq": -0.632,      
            "M_ww": 3.18,         
            "M_qq": -188.0,       

            "Z_delta": 0.0,
            "M_delta": 0.0,
            "Z_uu_delta": -6.15,
            "M_uu_delta": -6.15,
            
            "u": 2.0,
        }
        m, xG, Iyy = self.p['m'], self.p['xG'], self.p['Iyy']
        M_11 = m - self.p['Z_w_dot']
        M_12 = -m * xG - self.p['Z_q_dot']
        M_21 = -m * xG - self.p['M_w_dot']
        M_22 = Iyy - self.p['M_q_dot']
        self.M = np.array([[M_11, M_12], [M_21, M_22]])
        self.M_inv = np.linalg.inv(self.M)

    def dynamics(self, t, x, u):
        theta, w, q = x
        delta = u
        p = self.p
        u_fwd = p['u']
        Z_g = (p["W"] - p["B"]) * np.cos(theta)
        M_g = -(p["zG"] * p["W"] - p["zB"] * p["B"]) * np.sin(theta) - (p["xG"] * p["W"] - p["xB"] * p["B"]) * np.cos(theta)
        Z_lin = p["Z_w"] * w + p["Z_q"] * q + p["m"] * p["u"] * q + p["m"] * p["zG"] * (q**2)
        M_lin = p["M_w"] * w + p["M_q"] * q - p["m"] * p["xG"] * p["u"] * q - p["m"] * p["zG"] * w * q
        Z_quad = p['Z_ww'] * w * abs(w) + p['Z_qq'] * q * abs(q)
        M_quad = p['M_ww'] * w * abs(w) + p['M_qq'] * q * abs(q)
        Z_u = p['Z_delta'] * delta + p['Z_uu_delta'] * u_fwd**2 * delta
        M_u = p['M_delta'] * delta + p['M_uu_delta'] * u_fwd**2 * delta
        Z_total = Z_g + Z_lin + Z_quad + Z_u
        M_total = M_g + M_lin + M_quad + M_u
        acc = self.M_inv @ np.array([Z_total, M_total])
        return np.array([q, acc[0], acc[1]])

    def step(self, x_k, u_k, Ts):
        sol = solve_ivp(lambda t, x: self.dynamics(t, x, u_k), (0, Ts), x_k)
        return sol.y[:, -1]

class CautiousMPC_EMM:
    """
    [True EMM] 使用解析积分计算互协方差，改为离线 GP 模式
    """
    def __init__(self):
        self.Ts = Config.DT
        self.soft_constraints = Config.USE_SOFT_CONSTRAINTS
        self.N_horizon = Config.N_HORIZON
        self.N_GP_DATA = Config.N_GP_DATA
        
        # --- 线性模型参数 ---
        self.A_nom = np.array([
            [9.96543891e-01, 2.84611294e-02, 9.73894954e-02],
            [-6.55570010e-04, 9.22592144e-01, 7.26742947e-02],
            [-6.83941975e-02, 5.55040369e-01, 9.54407448e-01]
        ])
        self.B_nom = np.array([[-0.01444151], [-0.03835191], [-0.2893095]])
        self.B_d = np.array([[0.0, 0.5 * self.Ts**2], [self.Ts, 0.0], [0.0, self.Ts]])
        
        self.Q_mpc = np.diag(Config.Q_WEIGHTS)
        self.R_mpc = np.array([[Config.R_WEIGHT]])
        
        self.P_lqr, _, self.K_lqr = ct.dare(self.A_nom, self.B_nom, self.Q_mpc, self.R_mpc)
        self.A_cl = self.A_nom - self.B_nom @ self.K_lqr
        
        self.U_MAX = 20.0 * np.pi / 180.0
        self.X_MARGIN = 5.0 * np.pi / 180.0
        
        # --- 分别初始化 L1 和 L2 ---
        self.GP_L1 = np.array([0.35, 0.15]) 
        self.GP_L2 = np.array([0.35, 0.15]) 
        self.GP_sf_1 = np.sqrt(0.04)
        self.GP_sf_2 = np.sqrt(0.25)
        self.GP_NOISE = 1e-3
        self.Sigma_w_val = np.diag([self.GP_NOISE, self.GP_NOISE])
        
        # --- [新增] 保持与有限样本、Linear 方法完全一致的噪声下界 ---
        lambda_sq_lower_bound = 1e-3
        
        # Sklearn Models (分别使用 L1 和 L2)
        # 增加 noise_level_bounds 约束！
        kernel_1 = (self.GP_sf_1**2) * RBF(length_scale=self.GP_L1) + \
                   WhiteKernel(noise_level=self.GP_NOISE, noise_level_bounds=(lambda_sq_lower_bound, 1.0))
                   
        kernel_2 = (self.GP_sf_2**2) * RBF(length_scale=self.GP_L2) + \
                   WhiteKernel(noise_level=self.GP_NOISE, noise_level_bounds=(lambda_sq_lower_bound, 1.0))
        
        # 决定是否自动优化超参数
        optimizer_mode = "fmin_l_bfgs_b" if Config.OPTIMIZE_GP_HYPERPARAMS else None
        
        self.gp_sk_1 = GaussianProcessRegressor(
            kernel=kernel_1, 
            optimizer=optimizer_mode, 
            normalize_y=False,
            n_restarts_optimizer=5 if Config.OPTIMIZE_GP_HYPERPARAMS else 0,
            random_state=42  # 【新增】固定优化器的随机重启种子
        )
        self.gp_sk_2 = GaussianProcessRegressor(
            kernel=kernel_2, 
            optimizer=optimizer_mode, 
            normalize_y=False,
            n_restarts_optimizer=5 if Config.OPTIMIZE_GP_HYPERPARAMS else 0,
            random_state=42  # 【新增】固定优化器的随机重启种子
        )
        
        # 初始化数据容器 (离线模式下，这里将直接存储 numpy array)
        self.gp_z_data = np.zeros((self.N_GP_DATA, 2))
        self.gp_y_data = np.zeros((self.N_GP_DATA, 2))
        self.fitted = False 
        self.u_warm_start = np.zeros(self.N_horizon)
        
        self._init_emm_solver()
        # 2. 【新增】初始化 Sigma 序列提取器
        self._init_sigma_propagator()

    def _create_emm_function(self):
        """
        [完全解析 EMM]
        计算:
        1. EMM Mean (期望)
        2. EMM Variance (方差)
        3. Input-Output Covariance (输入-输出互协方差) - 使用解析积分公式
        """
        # --- Inputs ---
        invK1 = ca.MX.sym('invK1', self.N_GP_DATA, self.N_GP_DATA)
        invK2 = ca.MX.sym('invK2', self.N_GP_DATA, self.N_GP_DATA)
        X = ca.MX.sym('X', self.N_GP_DATA, 2) 
        Y = ca.MX.sym('Y', self.N_GP_DATA, 2) 
        hyper_lin = ca.MX.sym('hyper', 2, 3) 
        inputmean = ca.MX.sym('mean_in', 1, 2) 
        inputcov = ca.MX.sym('cov_in', 2, 2)   

        def explicit_inv_det_2x2(A):
            det = A[0,0]*A[1,1] - A[0,1]*A[1,0]
            det_safe = det + 1e-12 
            invA = ca.MX(2, 2)
            invA[0,0] =  A[1,1] / det_safe
            invA[0,1] = -A[0,1] / det_safe
            invA[1,0] = -A[1,0] / det_safe
            invA[1,1] =  A[0,0] / det_safe
            return invA, det_safe

        def maha(a, b, Q, N):
            aQ = ca.mtimes(a, Q)
            bQ = ca.mtimes(b, Q)
            term1 = ca.sum2(aQ * a)
            term2 = ca.sum2(bQ * b).T
            term1_rep = ca.repmat(term1, 1, N)
            term2_rep = ca.repmat(term2, N, 1)
            term3 = 2 * ca.mtimes(aQ, b.T)
            return term1_rep + term2_rep - term3
        
        hyper = ca.log(hyper_lin) 
        Ny = 2; Nx = 2; N = self.N_GP_DATA
        invK_list = [invK1, invK2]
        
        mean_out = ca.MX.zeros(Ny, 1)
        beta = ca.MX.zeros(N, Ny)
        log_k = ca.MX.zeros(N, Ny)
        v = X - ca.repmat(inputmean, N, 1) # x_i - mu
        cov_out = ca.MX.zeros(Ny, Ny)
        
        cov_io = ca.MX.zeros(Nx, Ny) 
        
        # --- Mean & Input-Output Covariance Calculation ---
        for a in range(Ny):
            beta[:, a] = ca.mtimes(invK_list[a], Y[:, a])
            iLambda = ca.diag(ca.exp(-2 * hyper[a, :Nx]))
            R_mat = inputcov + ca.diag(ca.exp(2 * hyper[a, :Nx]))
            
            term = ca.mtimes(inputcov, iLambda)
            i_plus_term = ca.MX.eye(Nx) + term
            
            inv_i_plus, _ = explicit_inv_det_2x2(i_plus_term)
            inv_part = ca.mtimes(inv_i_plus, term)
            iR = ca.mtimes(iLambda, (ca.MX.eye(Nx) - inv_part))
            
            T = ca.mtimes(v, iR)
            
            _, det_R = explicit_inv_det_2x2(R_mat)
            sf2 = ca.exp(2 * hyper[a, Nx])
            sum_log_ell = ca.sum2(hyper[a, :Nx])
            
            c = sf2 / ca.sqrt(ca.fmax(det_R, 1e-12)) * ca.exp(sum_log_ell)
            
            q2 = c * ca.exp(-ca.sum2(T * v) * 0.5)
            
            qb = q2 * beta[:, a]
            mean_out[a] = ca.sum1(qb)
            
            M_cov = ca.mtimes(term, inv_i_plus) 
            
            weighted_diff = ca.mtimes(v.T, qb)
            cov_io_col = ca.mtimes(M_cov, weighted_diff)
            
            cov_io[0, a] = cov_io_col[0]
            cov_io[1, a] = cov_io_col[1]

            t_vec = ca.repmat(ca.exp(hyper[a, :Nx]), N, 1)
            v1 = v / t_vec
            log_k[:, a] = 2 * hyper[a, Nx] - ca.sum2(v1 * v1) * 0.5

        # --- Covariance Calculation (Output-Output) ---
        for a in range(Ny):
            ii = v / ca.repmat(ca.exp(2 * hyper[a, :Nx]), N, 1)
            for b in range(a + 1):
                inv_La2 = ca.diag(ca.exp(-2 * hyper[a, :Nx]))
                inv_Lb2 = ca.diag(ca.exp(-2 * hyper[b, :Nx]))
                R_mat = ca.mtimes(inputcov, inv_La2 + inv_Lb2) + ca.MX.eye(Nx)
                
                inv_R_mat, det_R = explicit_inv_det_2x2(R_mat)
                t_val = 1.0 / ca.sqrt(ca.fmax(det_R, 1e-12))
                
                ij = v / ca.repmat(ca.exp(2 * hyper[b, :Nx]), N, 1)
                
                Q_maha = ca.mtimes(inv_R_mat, inputcov * 0.5)
                m_dist = maha(ii, -ij, Q_maha, N)
                
                Q_term = ca.exp(
                    ca.repmat(log_k[:, a], 1, N) + 
                    ca.repmat(log_k[:, b].T, N, 1) + 
                    m_dist
                )
                A_term = ca.mtimes(beta[:, a], beta[:, b].T)
                if b == a: A_term = A_term - invK_list[a]
                
                A_term = A_term * Q_term
                cov_val = t_val * ca.sum2(ca.sum1(A_term))
                cov_out[a, b] = cov_val
                cov_out[b, a] = cov_val 
            
            cov_out[a, a] = cov_out[a, a] + ca.exp(2 * hyper[a, Nx])
        
        cov_out = cov_out - ca.mtimes(mean_out, mean_out.T)

        return ca.Function('f_emm', 
            [inputmean, inputcov, X, Y, invK1, invK2, hyper_lin], 
            [mean_out, cov_out, cov_io])

    def _init_emm_solver(self):
        self.opti = ca.Opti()

        self.var_X = self.opti.variable(3, self.N_horizon + 1)
        self.var_U = self.opti.variable(1, self.N_horizon)
        if self.soft_constraints:
            self.var_Slack = self.opti.variable(1, self.N_horizon)
            self.opti.subject_to(self.var_Slack >= 0)

        self.p_x0 = self.opti.parameter(3)
        self.p_ref = self.opti.parameter(3, self.N_horizon)
        self.p_z_score = self.opti.parameter()
        
        self.p_gp_X = self.opti.parameter(self.N_GP_DATA, 2)
        self.p_gp_Y = self.opti.parameter(self.N_GP_DATA, 2)
        self.p_gp_invK1 = self.opti.parameter(self.N_GP_DATA, self.N_GP_DATA)
        self.p_gp_invK2 = self.opti.parameter(self.N_GP_DATA, self.N_GP_DATA)
        self.p_gp_hyper = self.opti.parameter(2, 3) 

        self.f_emm = self._create_emm_function()

        A_nom = ca.DM(self.A_nom)
        B_nom = ca.DM(self.B_nom)
        B_d   = ca.DM(self.B_d)
        A_cl  = ca.DM(self.A_cl)
        Sigma_w = ca.DM(self.Sigma_w_val)
        
        self.opti.subject_to(self.var_X[:, 0] == self.p_x0)
        
        Sigma_curr = 1e-6 * ca.DM.eye(3)
        obj = 0
        self.debug_sigma_val = None

        for k in range(self.N_horizon):
            x_k = self.var_X[:, k]
            u_k = self.var_U[:, k]
            x_next = self.var_X[:, k+1]
            
            mu_in = x_k[1:3].T 
            cov_in = Sigma_curr[1:3, 1:3]
            
            mu_gp, cov_gp, cov_io = self.f_emm(mu_in, cov_in, 
                                       self.p_gp_X, self.p_gp_Y, 
                                       self.p_gp_invK1, self.p_gp_invK2, 
                                       self.p_gp_hyper)
            
            x_pred_mean = ca.mtimes(A_nom, x_k) + ca.mtimes(B_nom, u_k) + ca.mtimes(B_d, mu_gp)
            self.opti.subject_to(x_next == x_pred_mean)
            
            Sigma_prop = ca.mtimes(A_cl, ca.mtimes(Sigma_curr, A_cl.T))
            Sigma_inject_mat = cov_gp + Sigma_w 
            Sigma_inject = ca.mtimes(B_d, ca.mtimes(Sigma_inject_mat, B_d.T))
            
            Cov_xf_full = ca.vertcat(ca.DM.zeros(1, 2), cov_io)
            Term_cross = ca.mtimes(A_cl, ca.mtimes(Cov_xf_full, B_d.T))
            
            Sigma_next = Sigma_prop + Sigma_inject + Term_cross + Term_cross.T
            
            var_theta = ca.fmax(Sigma_next[0,0], 1e-8)
            std_theta = ca.sqrt(var_theta)
            
            if k == self.N_horizon - 1:
                self.debug_sigma_val = std_theta
            
            ref_k = self.p_ref[:, k]
            err = x_k - ref_k
            step_cost = ca.mtimes(err.T, ca.mtimes(self.Q_mpc, err)) + \
                        ca.mtimes(u_k, self.R_mpc[0,0] * u_k)
            
            if self.soft_constraints:
                step_cost += 1e4 * (self.var_Slack[0, k]**2)
            obj += step_cost
            
            if k < self.N_horizon - 1:
                ref_next_theta = self.p_ref[0, k+1]
                
                # --- [修改开始] 双边机会约束 ---
                
                # 1. 下界约束 (原有): x >= (Ref - Margin) + Uncertainty
                #    不等式形式: (Ref - Margin) - x + z*std <= Slack
                bound_lower = (ref_next_theta - self.X_MARGIN) - x_next[0] + self.p_z_score * std_theta
                
                # 2. 上界约束 (新增): x <= (Ref + Margin) - Uncertainty
                #    不等式形式: x - (Ref + Margin) + z*std <= Slack
                bound_upper = x_next[0] - (ref_next_theta + self.X_MARGIN) + self.p_z_score * std_theta
                
                if self.soft_constraints:
                    # 使用同一个松弛变量 slack 即可，因为不可能同时违反上下界
                    self.opti.subject_to(bound_lower <= self.var_Slack[0, k])
                    self.opti.subject_to(bound_upper <= self.var_Slack[0, k])
                else:
                    self.opti.subject_to(bound_lower <= 0)
                    self.opti.subject_to(bound_upper <= 0)
            
            Sigma_curr = Sigma_next
            self.opti.subject_to(self.opti.bounded(-self.U_MAX, u_k, self.U_MAX))
            
        err_N = self.var_X[:, -1] - self.p_ref[:, -1]
        obj += ca.mtimes(err_N.T, ca.mtimes(ca.DM(self.P_lqr), err_N))
        self.opti.minimize(obj)
        
        opts = {
            'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'print_time': 0,
            'ipopt.tol': Config.SOLVER_TOL, 'ipopt.max_iter': Config.MAX_ITER,
            'ipopt.warm_start_init_point': 'yes'
        }
        self.opti.solver('ipopt', opts)
        
        self.f_debug = ca.Function('f_dbg', 
            [self.var_X, self.p_gp_X, self.p_gp_Y, self.p_gp_invK1, self.p_gp_invK2, self.p_gp_hyper],
            [self.debug_sigma_val])

    def _init_sigma_propagator(self):
        """
        【新增】构建计算全周期 EMM Sigma 的函数
        用于在 solve 后复现不确定性传播轨迹
        """
        # 定义输入
        X_s = ca.MX.sym('X_s', 3, self.N_horizon + 1)
        
        # GP 参数 (需与 f_emm 输入一致)
        p_gp_X = ca.MX.sym('p_gp_X', self.N_GP_DATA, 2)
        p_gp_Y = ca.MX.sym('p_gp_Y', self.N_GP_DATA, 2)
        p_gp_invK1 = ca.MX.sym('invK1', self.N_GP_DATA, self.N_GP_DATA)
        p_gp_invK2 = ca.MX.sym('invK2', self.N_GP_DATA, self.N_GP_DATA)
        p_gp_hyper = ca.MX.sym('hyper', 2, 3)
        
        # 常量矩阵
        A_cl  = ca.DM(self.A_cl)
        B_d   = ca.DM(self.B_d)
        Sigma_w = ca.DM(self.Sigma_w_val)
        
        # 传播循环
        sig_diag_list = []
        Sigma_curr = 1e-6 * ca.DM.eye(3) # 初始不确定性 (极小值)
        
        # 保存第0步，加入 fmax 防止微小负数导致 NaN
        sig_diag_list.append(ca.sqrt(ca.fmax(Sigma_curr[0,0], 1e-8)))
        
        for k in range(self.N_horizon):
            x_k = X_s[:, k]
            
            # 准备 EMM 输入
            mu_in = x_k[1:3].T 
            cov_in = Sigma_curr[1:3, 1:3]
            
            # 1. 调用 EMM 核心函数 (复用已有的 self.f_emm)
            mu_gp, cov_gp, cov_io = self.f_emm(mu_in, cov_in, 
                                               p_gp_X, p_gp_Y, 
                                               p_gp_invK1, p_gp_invK2, 
                                               p_gp_hyper)
            
            # 2. 动力学传播 (Lyapunov for Closed Loop)
            Sigma_prop = ca.mtimes(A_cl, ca.mtimes(Sigma_curr, A_cl.T))
            
            # 3. 注入 GP 不确定性
            Sigma_inject_mat = cov_gp + Sigma_w 
            Sigma_inject = ca.mtimes(B_d, ca.mtimes(Sigma_inject_mat, B_d.T))
            
            # 4. 计算互协方差项 (Cross Terms)
            Cov_xf_full = ca.vertcat(ca.DM.zeros(1, 2), cov_io)
            Term_cross = ca.mtimes(A_cl, ca.mtimes(Cov_xf_full, B_d.T))
            
            # 5. 合成下一步 Sigma
            Sigma_next = Sigma_prop + Sigma_inject + Term_cross + Term_cross.T
            
            Sigma_curr = Sigma_next
            
            # 提取 Theta 的标准差
            var_theta = ca.fmax(Sigma_next[0,0], 1e-12)
            sig_diag_list.append(ca.sqrt(var_theta))
            
        # ==========================================
        # 就是下面这行神秘失踪导致了你的 NameError！
        # ==========================================
        sigma_seq_s = ca.vertcat(*sig_diag_list)
        
        # 创建函数
        self.f_calc_sigma_seq = ca.Function('f_calc_sigma_seq',
            [X_s, p_gp_X, p_gp_Y, p_gp_invK1, p_gp_invK2, p_gp_hyper],
            [sigma_seq_s]
        )
    def set_offline_data(self, Z, Y):
        """
        [修改] 接收离线数据并训练 GP 模型，同步超参数给 CasADi
        """
        print(f"[MPC] Received Offline Data: {Z.shape}, {Y.shape}")
        self.gp_z_data = Z
        self.gp_y_data = Y
        
        self.gp_sk_1.fit(Z, Y[:, 0])
        self.gp_sk_2.fit(Z, Y[:, 1])
        
        if Config.OPTIMIZE_GP_HYPERPARAMS:
            print("[MPC] GP 超参数已通过数据优化更新:")
            params1 = self.gp_sk_1.kernel_.get_params()
            print(f"      Model 1 - Length Scale: {params1['k1__k2__length_scale']}, Variance: {params1['k1__k1__constant_value']:.4f}, Noise: {params1['k2__noise_level']:.4f}")
            self.GP_sf_1 = np.sqrt(params1['k1__k1__constant_value'])
            
            # 【提取 Model 1 的 L】
            self.GP_L1 = params1['k1__k2__length_scale']
            self.GP_NOISE = params1['k2__noise_level']
            self.Sigma_w_val = np.diag([self.GP_NOISE, self.GP_NOISE])
            
            params2 = self.gp_sk_2.kernel_.get_params()
            print(f"      Model 2 - Length Scale: {params2['k1__k2__length_scale']}, Variance: {params2['k1__k1__constant_value']:.4f}, Noise: {params2['k2__noise_level']:.4f}")
            self.GP_sf_2 = np.sqrt(params2['k1__k1__constant_value'])
            
            # 【提取 Model 2 的 L】
            self.GP_L2 = params2['k1__k2__length_scale']
            
        self.fitted = True
        print("[MPC] Offline GP models fitted. 正在基于最新超参数重构 EMM 求解器...")
        
        # 【修复点 2】：必须重新初始化 CasADi 求解器！
        self._init_emm_solver()
        self._init_sigma_propagator()
        print("[MPC] 求解器重构完成！")

    def solve(self, x0, ref_traj, use_gp=True, z_score=2.0):
        N = self.N_GP_DATA
        if use_gp and self.fitted:
            Z_data = self.gp_z_data
            Y_data = self.gp_y_data
            L1 = self.gp_sk_1.L_
            invK1 = solve_triangular(L1.T, solve_triangular(L1, np.eye(len(L1)), lower=True))
            L2 = self.gp_sk_2.L_
            invK2 = solve_triangular(L2.T, solve_triangular(L2, np.eye(len(L2)), lower=True))
        else:
            Z_data = np.zeros((N, 2))
            Y_data = np.zeros((N, 2))
            invK1 = np.eye(N); invK2 = np.eye(N)

        # 【修改】分别传入 L1 和 L2 给 EMM 矩阵
        hyper_val = np.array([
            [self.GP_L1[0], self.GP_L1[1], self.GP_sf_1],
            [self.GP_L2[0], self.GP_L2[1], self.GP_sf_2]
        ])

        self.opti.set_value(self.p_x0, x0)
        self.opti.set_value(self.p_ref, ref_traj.T)
        self.opti.set_value(self.p_z_score, z_score)
        
        self.opti.set_value(self.p_gp_X, Z_data)
        self.opti.set_value(self.p_gp_Y, Y_data)
        self.opti.set_value(self.p_gp_invK1, invK1)
        self.opti.set_value(self.p_gp_invK2, invK2)
        self.opti.set_value(self.p_gp_hyper, hyper_val)
        
        self.opti.set_initial(self.var_U, self.u_warm_start)

        try:
            sol = self.opti.solve()
            u_opt = sol.value(self.var_U)
            x_opt = sol.value(self.var_X) # 获取预测轨迹 (3 x N+1)
            
            # 【修改】调用提取函数计算精确 Sigma 序列
            sigma_seq_exact = self.f_calc_sigma_seq(
                x_opt, Z_data, Y_data, invK1, invK2, hyper_val
            ).full().flatten()

            self.u_warm_start = np.hstack((u_opt[1:], u_opt[-1]))
            
            # 返回: u, sigma_seq (数组), x_opt (数组)
            return u_opt[0], sigma_seq_exact, x_opt
            
        except Exception as e:
            print("Infeasible...")
            try:
                u_db = self.opti.debug.value(self.var_U)
                x_db = self.opti.debug.value(self.var_X)
                
                # 即使失败也尝试计算
                sigma_seq_exact = self.f_calc_sigma_seq(
                    x_db, Z_data, Y_data, invK1, invK2, hyper_val
                ).full().flatten()
                
                self.u_warm_start = np.hstack((u_db[1:], u_db[-1]))
                return u_db[0], sigma_seq_exact, x_db
            except:
                # 失败返回空占位符
                return 0.0, np.zeros(self.N_horizon + 1), np.zeros((3, self.N_horizon + 1))

# ==============================================================================
#                            仿真辅助
# ==============================================================================
def get_reference_trajectory(k, Ts, N):
    t0 = k * Ts
    times = t0 + np.arange(N) * Ts
    dt = 2.0 
    xp = [0, 2,   2+dt, 8,    8+dt, 16,  16+dt, 25,   25+dt, 32,  32+dt, 40,   40+dt]
    fp = [0, 0,   40,   40,   0,    0,   40,    40,   0,     0,   10,    10,   0]
    theta_ref = np.interp(times, xp, fp)
    ref_traj = np.zeros((N, 3))
    ref_traj[:, 0] = np.radians(theta_ref) 
    return ref_traj

def generate_offline_data(auv, N_points, Ts, U_MAX):
    """
    使用混合正弦激励运行 AUV，收集 N_points 个数据点
    """
    x_true = np.zeros(3) # 初始状态 (theta, w, q)
    Z_list = [] # 存放输入特征 (w, q)
    Y_list = [] # 存放动力学误差 (Target)
    
    A_nom = np.array([[9.96543891e-01, 2.84611294e-02, 9.73894954e-02],
                      [-6.55570010e-04, 9.22592144e-01, 7.26742947e-02],
                      [-6.83941975e-02, 5.55040369e-01, 9.54407448e-01]])
    B_nom = np.array([[-0.01444151], [-0.03835191], [-0.2893095]])
    B_d = np.array([[0.0, 0.5 * Ts**2], [Ts, 0.0], [0.0, Ts]])
    B_d_pinv = np.linalg.pinv(B_d)
    
    # [新增] 设定真实的物理/传感器噪声标准差
    NOISE_STD = 0.001
    
    print(f"[Offline] 正在生成离线训练数据 (Points={N_points}, Excitation=Multi-Sine, Noise={NOISE_STD})...")
    
    for k in range(N_points):
        t = k * Ts * 2
        u_k = 15.0 * np.pi/180.0 * np.sin(0.5 * t) + 5.0 * np.pi/180.0 * np.sin(1.2 * t)
        u_k = np.clip(u_k, -U_MAX, U_MAX)
        
        # === 系统推演 (加入物理噪声) ===
        x_next_pure = auv.step(x_true, u_k, Ts)
        noise = np.random.normal(0, NOISE_STD, size=x_next_pure.shape)
        x_next_noisy = x_next_pure + noise
        
        u_vec = np.array([[u_k]])
        x_pred_lin = A_nom @ x_true.reshape(-1, 1) + B_nom @ u_vec
        err = x_next_noisy - x_pred_lin.flatten()
        g_hat = B_d_pinv @ err
        
        Z_list.append(np.array([x_true[1], x_true[2]]))
        Y_list.append(g_hat)
        
        x_true = x_next_noisy

    return np.array(Z_list), np.array(Y_list)

def run_simulation(mpc, auv, T_sim, Ts):
    N_steps = int(T_sim / Ts)
    x_true = np.zeros(3)
    
    # 初始化容器
    hist_t, hist_x, hist_u, hist_ref = [], [], [], []
    hist_sigma_seqs = [] # 【新增】存所有 Sigma 序列
    hist_preds = []      # 【新增】存所有预测轨迹
    
    total_quadratic_cost = 0.0
    total_stage_cost = 0.0
    total_terminal_cost = 0.0
    total_uncertainty_sum = 0.0 # 用于统计
    
    print(f"[EMM-MPC] Start Simulation... Steps: {N_steps}, Horizon: {mpc.N_horizon}")
    t0 = time.time()
    
    for k in range(N_steps):
        ref_traj = get_reference_trajectory(k, Ts, Config.N_HORIZON)
        
        # 【修改】接收 3 个返回值
        u_val, sigma_seq_k, pred_traj_k = mpc.solve(x_true, ref_traj, use_gp=True, z_score=2.0)
        
        u_apply = np.clip(u_val, -mpc.U_MAX, mpc.U_MAX)
        
        # 统计 Cost: Stage + Terminal
        y_err = x_true[0] - ref_traj[0,0]
        stage_cost = y_err * mpc.Q_mpc[0,0] * y_err + u_apply * mpc.R_mpc[0,0] * u_apply
        total_stage_cost += stage_cost
        
        pred_N = pred_traj_k[:, -1]
        err_N = pred_N - ref_traj[-1, :]
        terminal_cost = err_N.T @ mpc.P_lqr @ err_N
        total_terminal_cost += terminal_cost
        
        total_quadratic_cost += (stage_cost + terminal_cost)
        
        # 统计 终端不确定性
        total_uncertainty_sum += sigma_seq_k[-1]

        # 记录
        hist_t.append(k * Ts)
        hist_x.append(x_true)
        hist_u.append(u_apply)
        hist_ref.append(ref_traj[0,0])
        
        # 【保存】
        hist_sigma_seqs.append(sigma_seq_k)
        hist_preds.append(pred_traj_k)
        
        # 物理步进
        x_next = auv.step(x_true, u_apply, Ts)
        x_true = x_next
        if k % 2 == 0: print(f"Step {k}/{N_steps}")

    print(f"Done. Time: {time.time()-t0:.2f}s")
    
    # 打印统计结果
    RAD2DEG = 180.0 / np.pi
    print("="*60)
    print(f"[EMM MPC - 统计结果]")
    print(f"  预测时域 (Horizon): {mpc.N_horizon}")
    print(f"  终端不确定性总和: {total_uncertainty_sum * RAD2DEG:.4f} [deg]")
    print(f"  阶段 Cost 总和: {total_stage_cost:.4f}")
    print(f"  终端 Cost (P矩阵)总和: {total_terminal_cost:.4f}")
    print(f"  总二次型 Cost: {total_quadratic_cost:.4f}")
    print(f"  GP 超参数:")
    print(f"    Length Scale L1 = {mpc.GP_L1}")
    print(f"    Length Scale L2 = {mpc.GP_L2}")
    print(f"    Model 1 sf^2 = {mpc.GP_sf_1**2:.6f}")
    print(f"    Model 2 sf^2 = {mpc.GP_sf_2**2:.6f}")
    print(f"    Noise Var = {mpc.GP_NOISE}")
    print("="*60)
    
    # 提取并保存元数据
    meta_info = {
        'total_quadratic_cost': total_quadratic_cost,
        'total_stage_cost': total_stage_cost,
        'total_terminal_cost': total_terminal_cost,
        'total_uncertainty_sum': total_uncertainty_sum * RAD2DEG,
        'horizon': mpc.N_horizon,
        'gp_L1': mpc.GP_L1,             # <--- 换成 L1
        'gp_L2': mpc.GP_L2,
        'gp_sf2_1': mpc.GP_sf_1**2,
        'gp_sf2_2': mpc.GP_sf_2**2,
        'gp_noise': mpc.GP_NOISE
    }
    
    # 【新增】保存数据到 NPZ (为了 Replay_Analysis.py)
    print("正在保存数据到  EMM_mpc_data.npz ...")
    np.savez('EMM_mpc_data.npz', 
             time=np.array(hist_t),
             states=np.array(hist_x),
             inputs=np.array(hist_u),
             preds=np.array(hist_preds),           
             sigma_seqs=np.array(hist_sigma_seqs), # (Steps, Horizon+1)
             dt=Ts,
             **meta_info
    )
    print("数据保存完毕！")
    
    # 注意：为了兼容旧的 plot_results，最后一个返回值稍微处理一下，变成数组
    return np.array(hist_t), np.array(hist_x), np.array(hist_u), np.array(hist_ref), np.array(hist_sigma_seqs)
def plot_results(results_gp):
    if results_gp is None: return

    t_g, x_g, u_g, ref_g, s_g = results_gp
    RAD2DEG = 180.0 / np.pi
    
    # 将不确定性转换为角度制用于绘图
    s_g_deg = s_g * RAD2DEG

    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # --- Plot 1: Pitch (俯仰角) ---
    ax = axs[0]
    ref_deg = ref_g * RAD2DEG
    x_deg = x_g[:,0] * RAD2DEG
    
    # 1. 绘制参考轨迹和实际轨迹
    ax.plot(t_g, ref_deg, 'k--', linewidth=2, label='Reference')
    ax.plot(t_g, x_deg, 'b-', linewidth=2, label='EMM-MPC')
    
    # 2. 定义边界 (与 Linear.py 逻辑保持一致)
    MARGIN_DEG = 5.0
    upper_bound = ref_deg + MARGIN_DEG
    lower_bound = ref_deg - MARGIN_DEG
    
    # 3. 绘制红虚线边界
    ax.plot(t_g, upper_bound, 'r--', linewidth=1.5, alpha=0.7)
    ax.plot(t_g, lower_bound, 'r--', linewidth=1.5, alpha=0.7, label='Constraints')
    
    # ================= [新增核心代码] 红色阴影逻辑 =================
    # 4. 填充超出上界的部分 (红色阴影)
    # 逻辑：当 实际值 > 上界 时，填充两者之间的区域
    ax.fill_between(t_g, upper_bound, x_deg, 
                    where=(x_deg > upper_bound), 
                    color='red', alpha=0.3, interpolate=True, label='Violation')
    
    # 5. 填充超出下界的部分 (红色阴影)
    # 逻辑：当 实际值 < 下界 时，填充两者之间的区域
    ax.fill_between(t_g, lower_bound, x_deg, 
                    where=(x_deg < lower_bound), 
                    color='red', alpha=0.3, interpolate=True)
    # =============================================================
    
    # 计算违规量并打印
    violation = np.maximum(x_deg - upper_bound, 0) + np.maximum(lower_bound - x_deg, 0)
    print(f"Constraint Violations Sum: {np.sum(violation):.4f} [deg]")
    
    ax.set_ylabel('Pitch [deg]')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Input (舵角) ---
    ax = axs[1]
    ax.step(t_g, u_g * RAD2DEG, 'b-', where='post', label='Input')
    ax.axhline(y=20, color='r', linestyle=':', alpha=0.5)
    ax.axhline(y=-20, color='r', linestyle=':', alpha=0.5)
    ax.set_ylabel('Rudder [deg]')
    ax.grid(True, alpha=0.3)
    
    # --- Plot 3: Uncertainty (不确定性) ---
    ax = axs[2]
    # 这里使用 s_g_deg (角度制) 来画图，更直观
    lines = ax.plot(t_g, s_g_deg, 'b-', linewidth=1.2, alpha=0.4)
    # 只给最后一条线加标签，防止图例重复
    lines[-1].set_label(r'EMM Uncertainty $\sigma$ (Evolution)')
        
    ax.set_ylabel(r'Uncertainty $\sigma$ [deg]')
    ax.set_xlabel('Time [s]')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    np.random.seed(42)
    print(f"--- 启动仿真 (EMM-MPC Offline Mode) ---")
    
    local_auv = GroundTruthAUV()
    local_mpc = CautiousMPC_EMM()
    
    # 1. 生成离线数据
    Z_offline, Y_offline = generate_offline_data(local_auv, Config.N_GP_DATA, Config.DT, local_mpc.U_MAX)
    
    # 2. 注入数据并训练 GP
    local_mpc.set_offline_data(Z_offline, Y_offline)
    
    # 3. 运行闭环仿真 (不再更新 GP)
    results = run_simulation(local_mpc, local_auv, Config.T_SIM, Config.DT)
    
    # 4. 绘图
    plot_results(results)