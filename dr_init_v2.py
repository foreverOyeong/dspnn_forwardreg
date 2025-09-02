import torch
import torch.linalg as linalg
import math
import matplotlib.pyplot as plt #✅


# Eigenvalue and Eigenvector Sorting
def sort_eigenvalues_and_vectors(matrix):
    eigenvalues, eigenvectors = torch.linalg.eig(matrix)
    real_eigenvalues = eigenvalues.real
    sorted_indices = torch.argsort(real_eigenvalues, descending=True)
    sorted_eigenvalues = real_eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices].real
    return sorted_eigenvalues, sorted_eigenvectors

# Discretization function
def discretize(y, h):
    n = y.size(0)
    if len(y.shape) > 1:
        y = y.view(-1)
    y = y + 0.00001 * torch.mean(y) * torch.randn(n, device=y.device)
    yord, _ = torch.sort(y)
    m = n // h
    divpt = yord[torch.arange(1, h) * m]
    y1 = torch.zeros_like(y)
    y1[y < divpt[0]] = 1
    y1[y >= divpt[-1]] = h
    for i in range(1, h - 1):
        y1[(y >= divpt[i - 1]) & (y < divpt[i])] = i + 1
    return y1

# Matrix Power Function
def matpower(a, alpha):
    a = (a + a.T) / 2  # Symmetrization
    eig_vals, eig_vecs = torch.linalg.eig(a)
    real_eig_vals = eig_vals.real
    real_eig_vecs = eig_vecs.real
    return real_eig_vecs @ torch.diag(real_eig_vals**alpha) @ real_eig_vecs.T

# Directional Regression
def dr(x, y, h, r, ytype):
    if len(y.shape) > 1:
        y = y.view(-1)
    p, n = x.shape[1], x.shape[0]
    signrt = matpower(torch.cov(x.T), -0.5)
    xc = x - torch.mean(x, dim=0)
    xst = xc @ signrt
    ydis = discretize(y, h) if ytype == "continuous" else y
    ylabel = torch.unique(ydis, sorted=True)
    prob = torch.tensor([torch.sum(ydis == label).item() / n for label in ylabel], device=x.device)
    vxy = torch.stack([torch.cov(xst[ydis == label].T) for label in ylabel])
    exy = torch.stack([torch.mean(xst[ydis == label], dim=0) for label in ylabel])
    mat1 = sum(p * (v + e.unsqueeze(1) @ e.unsqueeze(0)) @ (v + e.unsqueeze(1) @ e.unsqueeze(0)) for p, v, e in zip(prob, vxy, exy))
    mat2 = sum(p * e.unsqueeze(1) @ e.unsqueeze(0) for p, e in zip(prob, exy))
    out = 2 * mat1 + 2 * mat2 @ mat2 + 2 * torch.trace(mat2) * mat2 - 2 * torch.eye(p, device=x.device)
    eigen_vals, eigen_vecs = sort_eigenvalues_and_vectors(out)
    beta = signrt @ eigen_vecs[:, :r]
    return beta, out, eigen_vals

# Sliced Inverse Regression
def sir(x, y, h, r, ytype):
    if len(y.shape) > 1:
        y = y.view(-1)
    p, n = x.shape[1], x.shape[0]
    
    # 표준화
    signrt = matpower(torch.cov(x.T), -0.5)
    xc = x - torch.mean(x, dim=0)
    xst = xc @ signrt
    
    # y 처리
    ydis = discretize(y, h) if ytype == "continuous" else y
    ylabel = torch.unique(ydis, sorted=True)
    
    # slice별 조건부 평균과 확률
    prob = torch.tensor([torch.sum(ydis == label).item() / n for label in ylabel], device=x.device)
    exy = torch.stack([torch.mean(xst[ydis == label], dim=0) for label in ylabel])
    
    # 핵심 SIR 행렬
    sirmat = exy.T @ torch.diag(prob) @ exy
    
    # 고유값 분해 → r개 방향 선택
    eigen_vals, eigen_vecs = sort_eigenvalues_and_vectors(sirmat)
    beta = signrt @ eigen_vecs[:, :r]
    
    return beta, sirmat, eigen_vals

def save(x, y, h, r, ytype):
    if len(y.shape) > 1:
        y = y.view(-1)
    p, n = x.shape[1], x.shape[0]

    # 표준화
    signrt = matpower(torch.cov(x.T), -0.5)
    xc = x - torch.mean(x, dim=0)
    xst = xc @ signrt

    # y 처리
    ydis = discretize(y, h) if ytype == "continuous" else y
    ylabel = torch.unique(ydis, sorted=True)

    # slice별 조건부 확률
    prob = torch.tensor([torch.sum(ydis == label).item() / n for label in ylabel], device=x.device)

    # 각 slice 조건부 공분산 행렬
    vxy = torch.stack([torch.cov(xst[ydis == label].T) for label in ylabel])

    # SAVE 핵심 행렬
    savemat = torch.zeros(p, p, device=x.device)
    for i in range(h):
        diff = vxy[i] - torch.eye(p, device=x.device)
        savemat += prob[i] * diff @ diff

    # 고유값 분해 및 r개 방향 선택
    eigen_vals, eigen_vecs = sort_eigenvalues_and_vectors(savemat)
    beta = signrt @ eigen_vecs[:, :r]

    return beta, savemat, eigen_vals


# PHD

def phd(x, y, r):
    if len(y.shape) > 1:
        y = y.view(-1)
    p, n = x.shape[1], x.shape[0]

    # 표준화
    signrt = matpower(torch.cov(x.T), -0.5)
    xc = x - torch.mean(x, dim=0)
    z = xc @ signrt

    # 핵심 PHD 행렬 계산
    y_centered = y - torch.mean(y)
    tmp = (z * y_centered.unsqueeze(1)).T @ z / n  # t(z*(y-mean(y))) %*% z / n

    # 고유값 분해 및 r개 방향 선택
    eigen_vals, eigen_vecs = sort_eigenvalues_and_vectors(tmp)
    beta = signrt @ eigen_vecs[:, :r]

    return beta, tmp, eigen_vals


# MAVE
# Kernel function
def kernel(x, h):
    n = x.shape[0]
    xx = x @ x.T
    dxx = torch.diag(xx).view(n, 1)
    norm_mat = -2 * xx + dxx + dxx.T
    w = torch.exp((-1 / 2) * norm_mat / (h**2))
    return w

# Weighted Least Squares
def wls(x, y, w):
    n, p1 = x.shape
    p = p1 - 1
    wx = x * w.view(-1, 1)
    xtwx = (wx.T @ x) / n
    xtwy = torch.mean(x * y.view(-1, 1) * w.view(-1, 1), dim=0)
    coeff = torch.linalg.solve(xtwx, xtwy)
    return coeff[0], coeff[1:]

# Standardize columns
def standvec(x):
    return (x - x.mean(dim=0)) / x.std(dim=0)

# OPG for initial value
def opg(x, y, d):
    p = x.shape[1]
    n = x.shape[0]
    c0 = 2.34
    p0 = max(p, 3)
    h = c0 * n ** (-1 / (p0 + 6))
    sig = torch.diag(torch.var(x, dim=0))
    x = standvec(x)
    k_mat = kernel(x, h)
    b_mat = []
    for i in range(n):
        wi = k_mat[:, i]
        xi = torch.cat([torch.ones(n, 1), x - x[i, :]], dim=1)
        _, b = wls(xi, y, wi)
        b_mat.append(b.view(-1, 1))
    b_mat = torch.cat(b_mat, dim=1)
    eigen_vals, eigen_vecs = torch.linalg.eigh(b_mat @ b_mat.T)
    beta = eigen_vecs[:, -d:]  # 큰 값 기준으로 뒤에서 d개
    return torch.diag(1 / torch.sqrt(torch.diag(sig))) @ beta

# MAVE
def mave(x, y, d, nit=10):
    n, p = x.shape
    sig = torch.diag(torch.var(x, dim=0))
    c0 = 2.34
    p0 = max(p, 3)
    rn = n ** (-1 / (2 * (p0 + 6)))
    h = c0 * n ** (-1 / (p0 + 6))

    x = standvec(x)
    beta = opg(x, y, d)
    kermat = kernel(x, h)

    for _ in range(nit):
        a = []
        b = []
        for i in range(n):
            wi = kermat[:, i] / torch.mean(kermat[:, i])
            ui = torch.cat([torch.ones(n, 1), (x - x[i, :]) @ beta], dim=1)
            a_i, b_i = wls(ui, y, wi)
            a.append(a_i)
            b.append(b_i.view(-1, 1))
        a = torch.stack(a)
        b = torch.cat(b, dim=1)

        out = torch.zeros(p * d, device=x.device)
        out1 = torch.zeros(p * d, p * d, device=x.device)

        for i in range(n):
            xi = torch.kron((x - x[i, :]), b[:, i].view(1, -1))
            yi = y - a[i]
            wi = kermat[:, i] / torch.mean(kermat[:, i])
            out += torch.mean(xi * yi.view(-1, 1) * wi.view(-1, 1), dim=0)
            out1 += (xi * wi.view(-1, 1)).T @ xi / n

        beta = torch.linalg.solve(out1, out).view(p, d)
        h = max(rn * h, c0 * n ** (-1 / (d + 4)))

    beta_final = torch.diag(1 / torch.sqrt(torch.diag(sig))) @ beta

    # 핵심 행렬, 고유값 추가
    core_mat = b @ b.T
    eigen_vals, eigen_vecs = sort_eigenvalues_and_vectors(core_mat)

    return beta_final, core_mat, eigen_vals

'''
# SIR, SAVE, DR, SAVE
sdr_func = sir
sdr_kwargs = {'h': 5, 'r': 2, 'ytype': 'continuous'} # h: slice할 y그룹 개수

# PHD
sdr_func = phd
sdr_kwargs = {'r': 2} #r : 축소할 차원의 임시값, 고윳값 기준 상위 2개의 축을 반환

# MAVE
sdr_func = mave
sdr_kwargs = {'d': 2} #d : 초기 차원수 (2차원에서 시작해서 beta를 iterative하게 업데이트)
'''
# BIC Estimator (BIC-Based Dimension Estimation)
class BIC_Estimator_v2:
    def __init__(self, method='lal', h=5, ytype='continuous', sdr_func=None, sdr_kwargs=None): #✅
        self.method = method
        self.h = h
        self.ytype = ytype
        self.sdr_func = sdr_func if sdr_func is not None else dr #✅ init method 넣기 
        self.sdr_kwargs = sdr_kwargs if sdr_kwargs is not None else {} #✅

    def candmat(self, x, y):
        _, candmat, _ = self.sdr_func(x, y, **self.sdr_kwargs) #✅
        return candmat

    def maximizer(self, a, b):
        return a[torch.argsort(b)][-1]

    def fit(self, x, y):
        n, p = x.shape
        out = self.candmat(x, y)
        eval_full, _ = sort_eigenvalues_and_vectors(out)

        gn = torch.zeros(p + 1, device=x.device)
        if self.method == 'lal':
            for i in range(len(gn)):
                if i == 0:
                    gn[i] = 0.0
                else:
                    sum_eval = sum(eval_full[:i])
                    pen = 2 * eval_full[0] * (n**-0.5) * math.log(n) * i
                    gn[i] = sum_eval - pen
        elif self.method == 'zmp':
            c1 = ((eval_full[0] / 3) * (math.log(n) + n**0.5)) / (2 * n)
            for i in range(len(gn) - 1):
                c2 = i * (2 * p - i + 1)
                eval_sum = sum(torch.log(eval_full[i:] + 1) - eval_full[i:])
                gn[i] = eval_sum - c1 * c2
            gn[-1] = -1 * c1 * p * (p + 1)
        else:
            raise ValueError("method must be 'lal' or 'zmp'")

        rhat = self.maximizer(torch.arange(p + 1), gn)
        self.results = {'k': torch.arange(p + 1), 'gn': gn, 'rhat': rhat}
        return self.results

    def get_results(self):
        return self.results

    def BIC_plot(self):
        """BIC 그래프 시각화"""
        plt.figure(figsize=(8, 5))
        plt.plot(self.results['k'].cpu(), self.results['gn'].cpu(), marker='o', linestyle='-')
        plt.xlabel('Number of Components (k)')
        plt.ylabel('BIC Score')
        plt.title('BIC Score vs. Dimension')
        plt.grid()
        plt.show()
"""
# BIC_Estimator 초기화 함수
def __init__(self, method, h=5, ytype='continuous'):
    self.method = method
    self.h = h
    self.ytype = ytype

# candmat에서 mave 호출하던 형태
def candmat(self, x, y):
    _, candmat, _ = mave(x, y, h=5, r=2, ytype='continuous')
    return candmat
"""

# Ladle Estimator
class LadleEstimator_v2:
    def __init__(self, h=5, nboot=200, ytype='continuous', sdr_func=None, sdr_kwargs=None): #✅
        self.h = h
        self.nboot = nboot
        self.ytype = ytype
        self.r = 2  # default candidate dimension
        self.sdr_func = sdr_func if sdr_func is not None else dr #✅ init method 넣기 
        self.sdr_kwargs = sdr_kwargs if sdr_kwargs is not None else {} #✅ 기존 함수 맨 밑 참고

    def candmat(self, x, y):
        _, candmat, _ = self.sdr_func(x, y, **self.sdr_kwargs) #✅
        return candmat

    def phin(self, kmax, evals):
        return evals[:kmax + 1] / (1 + torch.sum(evals[:kmax + 1]))

    def prefn0(self, kmax, evec1, evec2):
        return torch.tensor([
            0.0 if k == 0 else 1.0 - torch.abs(torch.det(evec1[:, :k].T @ evec2[:, :k]))
            for k in range(kmax + 1)
        ])

    def fit(self, x, y):
        r, n, p = self.r, x.shape[0], x.shape[1]
        #kmax = p - 2 if p <= 10 else int(p / torch.log(torch.tensor(p, dtype=torch.float32, device=x.device)))
        #Ladle Estimator에서 고려할 차원의 최대값(kmax)을 적절하게 제한하기 위해 kmax 설정
        out = self.candmat(x, y)
        evals, evecs = sort_eigenvalues_and_vectors(out)
        kmax_eval = len(evals) - 1 #✅
        kmax_rule = p - 2 if p <= 10 else int(p / torch.log(torch.tensor(p, dtype=torch.float32, device=x.device)))
        kmax = min(kmax_eval, kmax_rule) #✅
        #고유값의 개수보다 큰 kmax를 방지
        


        pn = self.phin(kmax, evals).to(x.device)
        fn0 = torch.zeros(kmax + 1, device=x.device)

        for iboot in range(self.nboot):
            bootindex = torch.randint(n, size=(n,), device=x.device)
            xs, ys = x[bootindex], y[bootindex]
            eval_mat, evec_mat = sort_eigenvalues_and_vectors(self.candmat(xs, ys))
            fn0 += self.prefn0(kmax, evecs, evec_mat).to(x.device) / self.nboot

        gn = pn + fn0 / (1 + torch.sum(fn0))
        rhat = torch.argmin(gn)

        self.results = {'kset': torch.arange(kmax + 1, device=x.device), 'gn': gn, 'rhat': rhat}

    def get_results(self):
        return self.results

    def ladle_plot(self):
        """Ladle 추정 그래프 시각화"""
        plt.figure(figsize=(8, 5))
        plt.plot(self.results['kset'].cpu(), self.results['gn'].cpu(), marker='o', linestyle='-')
        plt.xlabel('Number of Components (k)')
        plt.ylabel('Ladle Score')
        plt.title('Ladle Score vs. Dimension')
        plt.grid()
        plt.show()
"""
# LadleEstimator 초기화 함수
def __init__(self, h=5, nboot=200, ytype='continuous'):
    self.h = h
    self.r = 2
    self.nboot = nboot
    self.ytype = ytype

# candmat에서 mave 호출하던 형태
def candmat(self, x, y):
    _, candmat, _ = mave(x, y, h=self.h, r=self.r, ytype=self.ytype)
    return candmat
"""