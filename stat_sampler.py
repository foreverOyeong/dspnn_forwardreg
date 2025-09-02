import torch
from torch.distributions.multivariate_normal import MultivariateNormal
import warnings
warnings.filterwarnings('ignore')

class sample_from_multivariate:
    def __init__(self, num_samples, num_variables, seed):
        self.num = num_samples
        self.var = num_variables
        self.seed = seed 
    def p_cov(self):
        cov_mat = torch.eye(self.var) #자기상관은 1인 단위행렬
        for i in range(0,cov_mat.size()[0]): #가까운 변수끼리는 상관 높고, 멀수록 낮은 공분산 만들기
            for j in range(0,cov_mat.size()[1]):
                cov_mat[i,j] = 0.5**(abs(i-j))

        return cov_mat
    def sampler(self):
        torch.manual_seed(self.seed)
        m = MultivariateNormal(torch.zeros(self.var), self.p_cov())
        return m.sample_n(n = self.num) #sample_n(): 특정 개수만큼 무작위 추출.
