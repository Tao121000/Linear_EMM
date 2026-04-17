import numpy as np
import casadi as ca
import time
from collections import deque
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import control as ct
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from scipy.linalg import cho_solve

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
    USE_SOFT_CONSTRAINTS = True # 软约束
    
    # --- 4. 预测与学习 ---
    N_HORIZON = 15  
    
    N_GP_DATA = 50
    
    
    # --- 5. GP 超参数设置 ---
    # 如果为 True，则每次拟合 GP 时使用最大似然估计自动寻找最佳超参数
    # 如果为 False，则使用手动提供的固定超参数 (GP_L, GP_sf, GP_NOISE)
    OPTIMIZE_GP_HYPERPARAMS = True
    
    # --- 6. 求解器配置 ---
    SOLVER_TOL = 1e-3
    MAX_ITER = 350
    MAX_CPU_TIME = 3.0
    USE_JIT = False

# ==============================================================================
#                            核心逻辑 (Core Logic)
# ==============================================================================

class GroundTruthAUV:
    """
    真实 AUV 物理模型 (Naik & Singh, 2007)
    """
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
        return np.array([q, acc[0], acc[1]]) # theta 的导数 (也就是 q),  w 的导数 (加速度)也就是acc[0], q 的导数 (角加速度)也就是acc[1]

    def step(self, x_k, u_k, Ts):
        def ode(t, x):
            # 系统微分方程：给当前时间 t、状态 x、控制 u_k，返回 dx/dt
            return self.dynamics(t, x, u_k)

        t_start = 0.0
        t_end = Ts
        t_span = (t_start, t_end)
        x0 = x_k

        # 调用求解器
        sol = solve_ivp(
            fun=ode,
            t_span=t_span,
            y0=x0,
            # method 不写就是默认 'RK45'
        )

        # sol.y 的形状是 (状态维度, 时间点数)，取最后一个时间点
        x_next = sol.y[:, -1]

        return x_next


# 【修改点3】新增离线数据生成函数 (加入了真实物理噪声)
def generate_offline_data(auv, N_points, Ts, U_MAX):
    """
    使用混合正弦激励运行 AUV，收集 N_points 个数据点
    """
    x_true = np.zeros(3) # 初始状态 (theta, w, q)
    Z_list = [] # 存放输入特征 (w, q)
    Y_list = [] # 存放动力学误差 (Target)
    
    # 标称模型矩阵 (用于计算误差 label)
    A_nom = np.array([
        [9.96543891e-01, 2.84611294e-02, 9.73894954e-02],
        [-6.55570010e-04, 9.22592144e-01, 7.26742947e-02],
        [-6.83941975e-02, 5.55040369e-01, 9.54407448e-01]
    ])
    B_nom = np.array([[-0.01444151], [-0.03835191], [-0.2893095]])
    B_d = np.array([[0.0, 0.5 * Ts**2], [Ts, 0.0], [0.0, Ts]])
    B_d_pinv = np.linalg.pinv(B_d)
    
    # [新增] 设定真实的物理/传感器噪声标准差
    NOISE_STD = 0.001
    
    print(f"[Offline] 正在生成离线训练数据 (Points={N_points}, Excitation=Multi-Sine, Noise={NOISE_STD})...")
    
    for k in range(N_points):
        t = k * Ts * 2
        # 激励输入：叠加正弦波，覆盖不同的舵角范围
        u_k = 15.0 * np.pi/180.0 * np.sin(0.5 * t) + 5.0 * np.pi/180.0 * np.sin(1.2 * t)
        
        # 物理约束截断
        u_k = np.clip(u_k, -U_MAX, U_MAX)
        
        # === 系统推演 (纯理论计算) ===
        x_next_pure = auv.step(x_true, u_k, Ts)
        
        # === [核心修改] 引入真实物理世界的随机噪声 ===
        # np.random.normal(均值, 标准差, 形状)
        noise = np.random.normal(0, NOISE_STD, size=x_next_pure.shape)
        x_next_noisy = x_next_pure + noise
        
        # === 计算误差 (Data Labeling) ===
        # 注意：使用带噪声的实际观测值 x_next_noisy 来计算偏差
        u_vec = np.array([[u_k]])
        x_pred_lin = A_nom @ x_true.reshape(-1, 1) + B_nom @ u_vec
        err = x_next_noisy - x_pred_lin.flatten()
        g_hat = B_d_pinv @ err
        
        # === 存储数据 (只取 w, q) ===
        Z_list.append(np.array([x_true[1], x_true[2]]))
        Y_list.append(g_hat)
        
        # 将带噪声的状态作为下一步的起点 (模拟真实的带噪系统演化)
        x_true = x_next_noisy

    return np.array(Z_list), np.array(Y_list)


class CautiousMPC_Opti:
    """
    使用 CasADi Opti 接口 + 多重射击 (Multiple Shooting)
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
        
        # --- LQR 预计算 ---
        self.P_lqr, _, self.K_lqr = ct.dare(self.A_nom, self.B_nom, self.Q_mpc, self.R_mpc)
        
        # --- 约束与安全参数 ---
        self.U_MAX = 20.0 * np.pi / 180.0
        self.X_MARGIN = 5.0 * np.pi / 180.0
        
        # --- GP 超参数 ---
        # --- GP 超参数 ---
        self.GP_L1 = np.array([0.35, 0.15])
        self.GP_L2 = np.array([0.35, 0.15])
        self.GP_sf2_1 = 0.04
        self.GP_sf2_2 = 0.25
        self.GP_NOISE = 1e-3
        self.Sigma_w = np.diag([self.GP_NOISE, self.GP_NOISE])
        
        # --- Sklearn GP 模型 ---
        # 分别使用 L1 和 L2
        # --- 保持与有限样本方法一致的噪声下界 ---
        lambda_sq_lower_bound = 1e-3  # 必须与你另一个脚本中的值完全一致
        
        # --- Sklearn GP 模型 ---
        # 增加 noise_level_bounds 约束
        kernel_1 = self.GP_sf2_1 * RBF(length_scale=self.GP_L1) + \
                   WhiteKernel(noise_level=self.GP_NOISE, noise_level_bounds=(lambda_sq_lower_bound, 1.0))
                   
        kernel_2 = self.GP_sf2_2 * RBF(length_scale=self.GP_L2) + \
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
        
        self.reset_gp_data()
        self.u_warm_start = np.zeros(self.N_horizon)
        
        # 离线模式标志位
        self.is_offline_mode = False
        
        # *** 1. 初始化 Opti 求解器 ***
        self._init_opti_solver()

        # *** 2. 初始化 Sigma 传播计算器 (新增) ***
        self._init_sigma_propagator()

    def reset_gp_data(self):
        self.gp_z_data = deque(maxlen=self.N_GP_DATA)
        self.gp_y_data = deque(maxlen=self.N_GP_DATA)
        for _ in range(self.N_GP_DATA):
            self.gp_z_data.append(np.zeros(2))
            self.gp_y_data.append(np.zeros(2))
        self.fitted = False 
        self.u_warm_start = np.zeros(self.N_horizon)

    def _init_opti_solver(self):
        """
        构建 Opti 求解器结构
        """
        self.opti = ca.Opti()

        # 1. 定义决策变量
        self.var_X = self.opti.variable(3, self.N_horizon + 1)
        self.var_U = self.opti.variable(1, self.N_horizon)
        
        if self.soft_constraints:
            self.var_Slack = self.opti.variable(1, self.N_horizon)
            self.opti.subject_to(self.var_Slack >= 0)

        # 2. 定义参数
        self.p_x0 = self.opti.parameter(3)
        self.p_ref = self.opti.parameter(3, self.N_horizon)
        self.p_gp_Z = self.opti.parameter(2, self.N_GP_DATA) 
        self.p_gp1_alpha = self.opti.parameter(self.N_GP_DATA)
        self.p_gp2_alpha = self.opti.parameter(self.N_GP_DATA)
        self.p_gp1_Kinv = self.opti.parameter(self.N_GP_DATA, self.N_GP_DATA)
        self.p_gp2_Kinv = self.opti.parameter(self.N_GP_DATA, self.N_GP_DATA)
        
        # Z_SCORE 作为参数，方便切换 Nominal/Chance 模式.
        self.p_z_score = self.opti.parameter() 

        # 3. 转换常量矩阵
        A_nom = ca.DM(self.A_nom)
        B_nom = ca.DM(self.B_nom)
        B_d   = ca.DM(self.B_d)
        K_lqr = ca.DM(self.K_lqr)
        Sigma_w = ca.DM(self.Sigma_w)
        inv_L1_sq = 1.0 / (ca.DM(self.GP_L1)**2)
        W_L1 = ca.diag(inv_L1_sq)
        
        inv_L2_sq = 1.0 / (ca.DM(self.GP_L2)**2)
        W_L2 = ca.diag(inv_L2_sq)

        # =========================================================================
        # GP 计算函数 (Pure Symbolic Graph)
        # =========================================================================
        z_s = ca.MX.sym('z_s', 2)                 
        Z_data_s = ca.MX.sym('Z_data_s', 2, self.N_GP_DATA)
        a1_s = ca.MX.sym('a1_s', self.N_GP_DATA)
        a2_s = ca.MX.sym('a2_s', self.N_GP_DATA)
        Kinv1_s = ca.MX.sym('Kinv1_s', self.N_GP_DATA, self.N_GP_DATA)
        Kinv2_s = ca.MX.sym('Kinv2_s', self.N_GP_DATA, self.N_GP_DATA)

        diff_s = z_s - Z_data_s 
        
        # 为 Model 1 计算独立距离
        weighted_diff1_s = ca.mtimes(W_L1, diff_s)
        dist_sq1_s = ca.sum1(weighted_diff1_s * diff_s)
        
        # 为 Model 2 计算独立距离
        weighted_diff2_s = ca.mtimes(W_L2, diff_s)
        dist_sq2_s = ca.sum1(weighted_diff2_s * diff_s)
        
        # 分别代入核函数
        k_star1_s = self.GP_sf2_1 * ca.exp(-0.5 * dist_sq1_s)
        k_star2_s = self.GP_sf2_2 * ca.exp(-0.5 * dist_sq2_s)
        
        mu1_s = ca.mtimes(k_star1_s, a1_s)
        mu2_s = ca.mtimes(k_star2_s, a2_s)
        mean_s = ca.vertcat(mu1_s, mu2_s)
        
        v1_s = self.GP_sf2_1 - ca.mtimes(k_star1_s, ca.mtimes(Kinv1_s, k_star1_s.T))
        v2_s = self.GP_sf2_2 - ca.mtimes(k_star2_s, ca.mtimes(Kinv2_s, k_star2_s.T))
        var_vec_s = ca.vertcat(v1_s, v2_s)
        
        jac_s = ca.jacobian(mean_s, z_s)

        self.f_gp_eval = ca.Function('f_gp_eval', 
            [z_s, Z_data_s, a1_s, a2_s, Kinv1_s, Kinv2_s], 
            [mean_s, jac_s, var_vec_s]
        )
        # =========================================================================

        # 4. 构建多重射击循环
        obj = 0
        self.opti.subject_to(self.var_X[:, 0] == self.p_x0)
        Sigma_curr = ca.DM.zeros(3, 3) 
        
        # 用于记录调试信息的列表（第一步的方差/约束值）
        self.debug_sigma_val = None
        
        for k in range(self.N_horizon):
            x_k = self.var_X[:, k]
            u_k = self.var_U[:, k]
            x_k_next = self.var_X[:, k+1]
            ref_k = self.p_ref[:, k]
            
            z_k = x_k[1:3]
            
            mean_d, jac_mean_d_z, var_vec = self.f_gp_eval(
                z_k, 
                self.p_gp_Z, 
                self.p_gp1_alpha, self.p_gp2_alpha, 
                self.p_gp1_Kinv, self.p_gp2_Kinv
            )
            
            Sigma_d = ca.diag(
                ca.vertcat(
                    ca.fmax(var_vec[0], 1e-6), 
                    ca.fmax(var_vec[1], 1e-6)
                )
            )

            x_next_pred = ca.mtimes(A_nom, x_k) + ca.mtimes(B_nom, u_k) + ca.mtimes(B_d, mean_d)
            self.opti.subject_to(x_k_next == x_next_pred)

            jac_mean_d_x = ca.horzcat(ca.DM.zeros(2, 1), jac_mean_d_z)
            A_tilde = A_nom + ca.mtimes(B_d, jac_mean_d_x)
            A_cl_eff = A_tilde - ca.mtimes(B_nom, K_lqr)
            
            Sigma_next = ca.mtimes(A_cl_eff, ca.mtimes(Sigma_curr, A_cl_eff.T)) + \
                         ca.mtimes(B_d, ca.mtimes(Sigma_d + Sigma_w, B_d.T))

            err = x_k - ref_k
            step_cost = ca.mtimes(err.T, ca.mtimes(self.Q_mpc, err)) + \
                        ca.mtimes(u_k, self.R_mpc[0,0] * u_k)
            
            if self.soft_constraints:
                step_cost += 1e4 * (self.var_Slack[0, k]**2)
            
            obj += step_cost
            
            # --- 机会约束逻辑 ---
            theta_mean = x_k_next[0]
            # 【修复点 3】：防止浮点数误差导致微小负数触发 NaN
            std_theta = ca.sqrt(ca.fmax(Sigma_next[0,0], 1e-8))
            
            # 记录: 我们想看的是 "不确定性" 本身, 即 std_theta
            # 这里记录的是 Horizon 最后一个时间点（第25步）的不确定性
            if k == self.N_horizon - 1:
                self.debug_sigma_val = std_theta
            
            if k + 1 < self.N_horizon:
                ref_next_idx = k + 1
            else:
                ref_next_idx = self.N_horizon - 1

            ref_next_theta = self.p_ref[0, ref_next_idx]
            
            # === [修改部分：加入上下双边约束] ===
            
            # 1. 下界: theta >= ref - MARGIN
            chance_val_lower = (ref_next_theta - self.X_MARGIN) - theta_mean + self.p_z_score * std_theta
            
            # 2. 上界: theta <= ref + MARGIN (新增)
            #    即: theta - (ref + MARGIN) <= 0
            #    Cautious: theta_mean + z*sigma - (ref + MARGIN) <= 0
            chance_val_upper = theta_mean + self.p_z_score * std_theta - (ref_next_theta + self.X_MARGIN)
            
            if self.soft_constraints:
                self.opti.subject_to(chance_val_lower <= self.var_Slack[0, k])
                self.opti.subject_to(chance_val_upper <= self.var_Slack[0, k])
            else:
                self.opti.subject_to(chance_val_lower <= 0)
                self.opti.subject_to(chance_val_upper <= 0)
                
            # === [修改结束] ===
            
            Sigma_curr = Sigma_next
            self.opti.subject_to(self.opti.bounded(-self.U_MAX, u_k, self.U_MAX))

        x_N = self.var_X[:, -1]
        ref_N = self.p_ref[:, -1]
        err_N = x_N - ref_N
        term_cost = ca.mtimes(err_N.T, ca.mtimes(ca.DM(self.P_lqr), err_N))
        obj += term_cost
        
        self.opti.minimize(obj)
        
        opts = {
            'ipopt.print_level': 0, 
            'ipopt.sb': 'yes', 
            'print_time': 0, 
            'ipopt.tol': Config.SOLVER_TOL,
            'ipopt.max_iter': Config.MAX_ITER,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.max_cpu_time': Config.MAX_CPU_TIME
        }
        if Config.USE_JIT:
            opts['jit'] = True; opts['compiler'] = 'shell'; opts['jit_options'] = {'flags': ['-O3']}
            
        self.opti.solver('ipopt', opts)

        # 创建函数: 获取第一步预测的 Sigma (不确定性)
        self.f_get_debug = ca.Function('f_get_debug',
            [self.var_X, self.p_gp_Z, self.p_gp1_alpha, self.p_gp2_alpha, self.p_gp1_Kinv, self.p_gp2_Kinv],
            [self.debug_sigma_val]
        )
    
    def _init_sigma_propagator(self):
        """
        构建一个计算全周期 Sigma 的 CasADi 函数
        用于在 solve 之后提取精确的不确定性数值
        """
        # 定义输入符号
        X_s = ca.MX.sym('X_s', 3, self.N_horizon + 1)
        
        # GP 参数符号 (和 init_opti 里的保持一致)
        p_gp_Z = ca.MX.sym('p_gp_Z', 2, self.N_GP_DATA)
        p_gp1_alpha = ca.MX.sym('p_gp1_alpha', self.N_GP_DATA)
        p_gp2_alpha = ca.MX.sym('p_gp2_alpha', self.N_GP_DATA)
        p_gp1_Kinv = ca.MX.sym('p_gp1_Kinv', self.N_GP_DATA, self.N_GP_DATA)
        p_gp2_Kinv = ca.MX.sym('p_gp2_Kinv', self.N_GP_DATA, self.N_GP_DATA)
        
        # 常量
        A_nom = ca.DM(self.A_nom)
        B_nom = ca.DM(self.B_nom)
        B_d   = ca.DM(self.B_d)
        K_lqr = ca.DM(self.K_lqr)
        Sigma_w = ca.DM(self.Sigma_w)
        
        # 传播循环
        sig_diag_list = []
        Sigma_curr = ca.DM.zeros(3, 3) # 初始时刻假设完全已知，Sigma=0
        
        # 存入第 0 步的不确定性 (就是0)
        sig_diag_list.append(ca.sqrt(Sigma_curr[0,0])) 
        
        for k in range(self.N_horizon):
            x_k = X_s[:, k]
            z_k = x_k[1:3] # w, q
            
            # 1. 调用 GP (复用之前定义的 f_gp_eval)
            mean_d, jac_mean_d_z, var_vec = self.f_gp_eval(
                z_k, p_gp_Z, p_gp1_alpha, p_gp2_alpha, p_gp1_Kinv, p_gp2_Kinv
            )
            
            Sigma_d = ca.diag(ca.vertcat(ca.fmax(var_vec[0], 1e-6), ca.fmax(var_vec[1], 1e-6)))
            
            # 2. 计算闭环矩阵 A_cl
            jac_mean_d_x = ca.horzcat(ca.DM.zeros(2, 1), jac_mean_d_z)
            A_tilde = A_nom + ca.mtimes(B_d, jac_mean_d_x)
            A_cl_eff = A_tilde - ca.mtimes(B_nom, K_lqr)
            
            # 3. Lyapunov 更新
            Sigma_next = ca.mtimes(A_cl_eff, ca.mtimes(Sigma_curr, A_cl_eff.T)) + \
                         ca.mtimes(B_d, ca.mtimes(Sigma_d + Sigma_w, B_d.T))
            
            Sigma_curr = Sigma_next
            
            # 存入当前计算出的 Theta 的标准差 (sqrt(Variance))
            sig_diag_list.append(ca.sqrt(ca.fmax(Sigma_curr[0,0], 1e-8)))
            
        # 拼接结果
        sigma_seq_s = ca.vertcat(*sig_diag_list)
        
        # 创建函数
        self.f_calc_sigma_seq = ca.Function('f_calc_sigma_seq',
            [X_s, p_gp_Z, p_gp1_alpha, p_gp2_alpha, p_gp1_Kinv, p_gp2_Kinv],
            [sigma_seq_s]
        )

    def update_gp_data(self, x_k, u_k, x_k_next):
        u_vec = np.array([[u_k]])
        x_pred_lin = self.A_nom @ x_k.reshape(-1, 1) + self.B_nom @ u_vec
        x_pred_lin = x_pred_lin.flatten()
        err = x_k_next - x_pred_lin
        B_d_pinv = np.linalg.pinv(self.B_d)
        g_hat = B_d_pinv @ err
        self.gp_z_data.append(np.array([x_k[1], x_k[2]]))
        self.gp_y_data.append(g_hat)

    def fit_gp_models(self):
        if len(self.gp_z_data) < 2: return
        Z = np.array(self.gp_z_data)
        Y = np.array(self.gp_y_data)
        self.gp_sk_1.fit(Z, Y[:, 0])
        self.gp_sk_2.fit(Z, Y[:, 1])
        self.fitted = True

    # 【修改点5】新增加载离线模型方法
    def load_offline_model(self, Z_train, Y_train):
        print("[MPC] 正在加载离线 GP 模型...")
        self.gp_sk_1.fit(Z_train, Y_train[:, 0])
        self.gp_sk_2.fit(Z_train, Y_train[:, 1])
        
        # 预计算矩阵 (Alpha 和 K_inv)
        self.offline_alpha1 = self.gp_sk_1.alpha_
        L1 = self.gp_sk_1.L_
        self.offline_K_inv1 = cho_solve((L1, True), np.eye(len(L1)))
        
        self.offline_alpha2 = self.gp_sk_2.alpha_
        L2 = self.gp_sk_2.L_
        self.offline_K_inv2 = cho_solve((L2, True), np.eye(len(L2)))
        
        # 如果开启了优化，我们要从模型中把最新的超参数提取出来反馈给 CasADi
        # 如果开启了优化，我们要从模型中把最新的超参数提取出来反馈给 CasADi
        # 如果开启了优化，我们要从模型中把最新的超参数提取出来反馈给 CasADi
        if Config.OPTIMIZE_GP_HYPERPARAMS:
            print("[MPC] GP 超参数已通过数据优化更新:")
            params1 = self.gp_sk_1.kernel_.get_params()
            print(f"      Model 1 - Length Scale: {params1['k1__k2__length_scale']}, Variance: {params1['k1__k1__constant_value']:.4f}, Noise: {params1['k2__noise_level']:.4f}")
            self.GP_sf2_1 = params1['k1__k1__constant_value']
            
            self.GP_L1 = params1['k1__k2__length_scale'] # <--- 给 L1
            self.GP_NOISE = params1['k2__noise_level']
            self.Sigma_w = np.diag([self.GP_NOISE, self.GP_NOISE])

            params2 = self.gp_sk_2.kernel_.get_params()
            print(f"      Model 2 - Length Scale: {params2['k1__k2__length_scale']}, Variance: {params2['k1__k1__constant_value']:.4f}, Noise: {params2['k2__noise_level']:.4f}")
            self.GP_sf2_2 = params2['k1__k1__constant_value']
            
            self.GP_L2 = params2['k1__k2__length_scale'] # <--- 给 L2

        self.offline_Z = Z_train
        self.is_offline_mode = True 
        self.fitted = True
        print("[MPC] 离线模型加载完毕。正在基于最新超参数重构底层求解器...")
        
        # 【修复点 2】：必须重新初始化 CasADi 求解器，让计算图吃进最新的超参数！
        self._init_opti_solver()
        self._init_sigma_propagator()
        print("[MPC] 求解器重构完成！")

    def solve(self, x0, ref_traj, use_gp=True, z_score=2.0):
        """
        求解 MPC 问题并返回：(最优控制量 u, 精确 Sigma 序列, 预测状态轨迹)
        """
        # 1. 准备 GP 参数
        if self.is_offline_mode:
            # === 离线模式 ===
            Z_data = self.offline_Z
            alpha1 = self.offline_alpha1
            alpha2 = self.offline_alpha2
            K_inv1 = self.offline_K_inv1
            K_inv2 = self.offline_K_inv2
        elif use_gp:
            # === 在线模式 ===
            self.fit_gp_models()
            if self.fitted:
                Z_data = np.array(self.gp_z_data)
                from scipy.linalg import cho_solve
                alpha1 = self.gp_sk_1.alpha_; L1 = self.gp_sk_1.L_
                K_inv1 = cho_solve((L1, True), np.eye(len(L1)))
                alpha2 = self.gp_sk_2.alpha_; L2 = self.gp_sk_2.L_
                K_inv2 = cho_solve((L2, True), np.eye(len(L2)))
            else:
                Z_data = np.zeros((self.N_GP_DATA, 2))
                alpha1 = np.zeros(self.N_GP_DATA); K_inv1 = np.eye(self.N_GP_DATA)
                alpha2 = np.zeros(self.N_GP_DATA); K_inv2 = np.eye(self.N_GP_DATA)
        else:
            # === 不使用 GP ===
            Z_data = np.zeros((self.N_GP_DATA, 2))
            alpha1 = np.zeros(self.N_GP_DATA); K_inv1 = np.eye(self.N_GP_DATA)
            alpha2 = np.zeros(self.N_GP_DATA); K_inv2 = np.eye(self.N_GP_DATA)

        # 确保数据尺寸对齐
        curr_len = len(Z_data)
        pad_len = self.N_GP_DATA - curr_len
        if pad_len > 0:
            Z_data = np.pad(Z_data, ((0, pad_len), (0, 0)), 'constant')
            alpha1 = np.pad(alpha1, (0, pad_len), 'constant')
            alpha2 = np.pad(alpha2, (0, pad_len), 'constant')
            K_inv1_full = np.eye(self.N_GP_DATA); K_inv1_full[:curr_len, :curr_len] = K_inv1
            K_inv2_full = np.eye(self.N_GP_DATA); K_inv2_full[:curr_len, :curr_len] = K_inv2
            K_inv1 = K_inv1_full; K_inv2 = K_inv2_full

        # 2. 赋值给 Opti 参数
        self.opti.set_value(self.p_x0, x0)
        self.opti.set_value(self.p_ref, ref_traj.T)
        self.opti.set_value(self.p_gp_Z, Z_data.T)
        self.opti.set_value(self.p_gp1_alpha, alpha1)
        self.opti.set_value(self.p_gp2_alpha, alpha2)
        self.opti.set_value(self.p_gp1_Kinv, K_inv1)
        self.opti.set_value(self.p_gp2_Kinv, K_inv2)
        self.opti.set_value(self.p_z_score, z_score)

        # 3. Warm Start
        self.opti.set_initial(self.var_U, self.u_warm_start)
        
        try:
            sol = self.opti.solve()
            u_opt_seq = sol.value(self.var_U)
            x_opt_seq = sol.value(self.var_X)
            
            # 【关键修改】调用函数计算精确的 Sigma 序列
            sigma_seq_exact = self.f_calc_sigma_seq(
                x_opt_seq, 
                Z_data.T, 
                alpha1, alpha2, 
                K_inv1, K_inv2
            ).full().flatten()
            
            self.u_warm_start = np.hstack((u_opt_seq[1:], u_opt_seq[-1]))
            
            return u_opt_seq[0], sigma_seq_exact, x_opt_seq
            
        except Exception as e:
            print("Infeasible...")
            try:
                u_debug = self.opti.debug.value(self.var_U)
                x_debug = self.opti.debug.value(self.var_X)
                
                # 即使失败也尝试计算 Sigma
                sigma_seq_exact = self.f_calc_sigma_seq(
                    x_debug, Z_data.T, alpha1, alpha2, K_inv1, K_inv2
                ).full().flatten()
                
                self.u_warm_start = np.hstack((u_debug[1:], u_debug[-1]))
                return u_debug[0], sigma_seq_exact, x_debug
            except:
                return 0.0, np.zeros(self.N_horizon + 1), np.zeros((3, self.N_horizon + 1))

# ==============================================================================
#                            仿真辅助函数
# ==============================================================================

def get_reference_trajectory(k, Ts, N):
    # 1. 生成时间轴
    t0 = k * Ts
    times = t0 + np.arange(N) * Ts
    
    # 2. 定义关键节点：[时间点, 角度值]
    # dt 是爬坡时间，设为 1.0 秒（想快点爬完就改小，如 0.5）
    dt = 2.0 
    
    # 这里的逻辑是：(时间点, 值) -> (时间点, 值)...
    # 比如 (5, 0) 到 (5+dt, 20) 就是一个上坡
    xp = [0, 2,   2+dt, 8,    8+dt, 16,  16+dt, 25,   25+dt, 32,  32+dt, 40,   40+dt]
    fp = [0, 0,   40,   40,   0,    0,   40,    40,   0,     0,   10,    10,   0]


    # 3. 一行代码生成梯形轨迹 (线性插值)
    # 只要给定了关键点，它自动把中间连成斜线
    theta_ref = np.interp(times, xp, fp)

    # 4. 输出
    ref_traj = np.zeros((N, 3))
    ref_traj[:, 0] = np.radians(theta_ref) # 自动转弧度
    return ref_traj

def run_gp_mpc_simulation(mpc, auv, T_sim, Ts):
    N_steps = int(T_sim / Ts)
    x_true = np.zeros(3)
    
    # 历史数据容器
    hist_t, hist_x, hist_u, hist_ref = [], [], [], []
    hist_sigma_seqs = [] # 存储完整的 Sigma 预测序列
    hist_preds = []      # 存储完整的状态预测轨迹
    
    # --- 【恢复】初始化统计变量 ---
    total_quadratic_cost = 0.0
    total_terminal_cost = 0.0
    total_stage_cost = 0.0
    total_uncertainty_sum = 0.0  # 用于累加每一步的终端不确定性
    
    print(f"[GP-MPC] 仿真开始... (Steps: {N_steps}, Horizon: {mpc.N_horizon})")
    start_t = time.time()
    
    for k in range(N_steps):
        ref_traj = get_reference_trajectory(k, Ts, mpc.N_horizon)
        
        # 调用 solve
        u_val, sigma_seq_k, pred_traj_k = mpc.solve(x_true, ref_traj, use_gp=True, z_score=2.0)
        
        u_apply = np.clip(u_val, -mpc.U_MAX, mpc.U_MAX)
        
        # 记录数据
        hist_t.append(k * Ts)
        hist_x.append(x_true)
        hist_u.append(u_apply)
        hist_ref.append(ref_traj[0,0])
        hist_sigma_seqs.append(sigma_seq_k) 
        hist_preds.append(pred_traj_k)
        
        # --- 【恢复】计算统计指标 ---
        # 1. 阶段代价 (Stage Cost): y_err^T * Q * y_err + u^T * R * u 
        y_err = x_true[0] - ref_traj[0,0]
        stage_cost = y_err * mpc.Q_mpc[0,0] * y_err + u_apply * mpc.R_mpc[0,0] * u_apply
        total_stage_cost += stage_cost
        
        # 2. 终端代价 (Terminal Cost): 理论上是 x_N_err^T * P * x_N_err，这里提取实际执行的单步代价近似累加，或者纯记录 P 矩阵影响
        pred_N = pred_traj_k[:, -1]
        err_N = pred_N - ref_traj[-1, :]
        terminal_cost = err_N.T @ mpc.P_lqr @ err_N
        total_terminal_cost += terminal_cost
        
        # 总二次型代价
        total_quadratic_cost += (stage_cost + terminal_cost)
        
        # 3. 累加终端不确定性 (sigma_seq_k 的最后一个值)
        #    注意：sigma_seq_k 内部是弧度，累加时先保持弧度，打印时再转角度
        total_uncertainty_sum += sigma_seq_k[-1]
        
        x_next = auv.step(x_true, u_apply, Ts)
        x_true = x_next
        if k % 5 == 0: print(f"[GP-MPC] Step {k}/{N_steps}")

    elapsed = time.time() - start_t
    print(f"[GP-MPC] 完成! 耗时: {elapsed:.2f}s")
    
    # --- 【恢复】打印统计结果 ---
    RAD2DEG = 180.0 / np.pi
    print("="*60)
    print(f"[Linearization MPC - 统计结果]")
    print(f"  预测时域 (Horizon): {mpc.N_horizon}")
    print(f"  终端不确定性总和: {total_uncertainty_sum * RAD2DEG:.4f} [deg]")
    print(f"  阶段 Cost 总和: {total_stage_cost:.4f}")
    print(f"  终端 Cost (P矩阵)总和: {total_terminal_cost:.4f}")
    print(f"  总二次型 Cost: {total_quadratic_cost:.4f}")
    print(f"  GP 超参数:")
    print(f"    Length Scale L1 = {mpc.GP_L1}")
    print(f"    Length Scale L2 = {mpc.GP_L2}")
    print(f"    Model 1 sf^2 = {mpc.GP_sf2_1:.6f}")
    print(f"    Model 2 sf^2 = {mpc.GP_sf2_2:.6f}")
    print(f"    Noise Var = {mpc.GP_NOISE}")
    print("="*60)
    
    # 提取超参数与度量元并保存到 NPZ
    meta_info = {
        'total_quadratic_cost': total_quadratic_cost,
        'total_stage_cost': total_stage_cost,
        'total_terminal_cost': total_terminal_cost,
        'total_uncertainty_sum': total_uncertainty_sum * RAD2DEG,
        'horizon': mpc.N_horizon,
        'gp_L1': mpc.GP_L1,             # <--- 换成 L1
        'gp_L2': mpc.GP_L2,
        'gp_sf2_1': mpc.GP_sf2_1,
        'gp_sf2_2': mpc.GP_sf2_2,
        'gp_noise': mpc.GP_NOISE
    }
    
    print("正在保存数据到 Linear_mpc_data.npz ...")
    np.savez('Linear_mpc_data.npz', 
             time=np.array(hist_t),
             states=np.array(hist_x),
             inputs=np.array(hist_u),
             preds=np.array(hist_preds),           
             sigma_seqs=np.array(hist_sigma_seqs), 
             dt=Ts,
             **meta_info
    )
    print("数据保存完毕！")
    
    return np.array(hist_t), np.array(hist_x), np.array(hist_u), np.array(hist_ref), np.array(hist_sigma_seqs)

def plot_results(results_gp):
    """
    绘制结果: 修复了单位显示问题 (Radians -> Degrees)
    """
    if results_gp is None: return

    t_g, x_g, u_g, ref_g, s_g = results_gp

    RAD2DEG = 180.0 / np.pi
    
    # 【修复点】：把不确定性也转成角度制
    s_g_deg = s_g * RAD2DEG 
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    # --- Plot 1: Pitch Angle (保持不变) ---
    ax = axs[0]
    ref_deg = ref_g * RAD2DEG
    x_deg = x_g[:,0] * RAD2DEG
    
    ax.plot(t_g, ref_deg, 'k--', linewidth=2, label='Reference')
    ax.plot(t_g, x_deg, 'b-', linewidth=2, label='Linear-MPC ')
    
    # 双边约束绘制
    MARGIN_DEG = 5.0
    lower_bound = ref_deg - MARGIN_DEG
    upper_bound = ref_deg + MARGIN_DEG
    ax.plot(t_g, lower_bound, 'r--', linewidth=1.5, alpha=0.7, label='Constraint Bounds (+/- 10°)')
    ax.plot(t_g, upper_bound, 'r--', linewidth=1.5, alpha=0.7)
    
    violation_lower = np.maximum(lower_bound - x_deg, 0)
    ax.fill_between(t_g, x_deg, lower_bound, where=(x_deg < lower_bound), facecolor='red', alpha=0.5, interpolate=True)
    violation_upper = np.maximum(x_deg - upper_bound, 0)
    ax.fill_between(t_g, x_deg, upper_bound, where=(x_deg > upper_bound), facecolor='red', alpha=0.5, interpolate=True, label='Violation Area')
    
    total_violation_sum = np.sum(violation_lower) + np.sum(violation_upper)
    print("="*60)
    print(f"统计结果 (双边约束):")
    print(f"约束违规部分的总和: {total_violation_sum:.4f} [deg]")
    print("="*60)
        
    ax.set_ylabel('Pitch [deg]')
    ax.set_title('Linearization GP-MPC Control Performance with Dual Constraints')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Control Input (保持不变) ---
    ax = axs[1]
    ax.step(t_g, u_g * RAD2DEG, 'b-', where='post', label='Linear-MPC Input')
    ax.axhline(y=20, color='r', linestyle=':', alpha=0.5)
    ax.axhline(y=-20, color='r', linestyle=':', alpha=0.5, label='Input Limit')
    ax.set_ylabel('Rudder [deg]')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # --- Plot 3: Uncertainty Evolution (修改使用 s_g_deg) ---
    ax = axs[2]
    
    # 【修改点】：这里使用 s_g_deg (角度制数据)
    lines = ax.plot(t_g, s_g_deg, 'b-', linewidth=1.2, alpha=0.4)
    
    lines[-1].set_label(r'GP Uncertainty $\sigma$ (Horizon Evolution)')
    
    ax.legend(loc='upper right')
    
    # 修改 Y 轴标签，注明是度
    ax.set_ylabel(r'Uncertainty $\sigma$ [deg]') 
    ax.set_xlabel('Time [s]')
    ax.set_title('Evolution of Chance Constraint Uncertainty Term')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":   
    np.random.seed(42)
    print(f"--- 启动仿真 (Offline GP-MPC) ---")
    
    # 初始化对象
    local_auv = GroundTruthAUV()
    local_auv_gen = GroundTruthAUV() # 用于生成离线数据
    
    local_mpc = CautiousMPC_Opti() 
    
    # 【修改点9】核心：先生成离线数据，再加载
    # 传入 U_MAX 用于截断
    Z_train, Y_train = generate_offline_data(local_auv_gen, Config.N_GP_DATA, Config.DT, local_mpc.U_MAX)
    local_mpc.load_offline_model(Z_train, Y_train)
    
    # 运行单个仿真
    results = run_gp_mpc_simulation(local_mpc, local_auv, Config.T_SIM, Config.DT)
    
    # 绘图
    plot_results(results)