import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

import math

from sklearn import preprocessing
import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns
sns.set()

import warnings
warnings.filterwarnings('ignore')

import torch.nn.functional as F

import time
import datetime

import functools

def nonzero_dim(W, THRES):
    non_zero = torch.max(torch.abs(W), dim = 1).values.cpu().numpy() # extract non-zero column by checking max value #✅ cpu()추가
    non_zero_index = np.where(non_zero >  THRES) # non_zero index
    y = [items for items in non_zero_index[0]] # transformation of non_zero_index
    return y

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform(m.weight)
        m.bias.data.fill_(0.0)


def nonzero_dim1(W, THRES):
    non_zero = torch.max(torch.abs(W), dim = 0).values.cpu().numpy() # extract non-zero column by checking max value #✅ cpu()추가
    non_zero_index = np.where(non_zero >  THRES) # non_zero index
    y = [items for items in non_zero_index[1]] # transformation of non_zero_index
    return y

def pow_cov(X, p):
    L, V = torch.linalg.eig(X) # eigen value decompostion 
    
    LL = torch.tensor(L, dtype = torch.float32)
    
    LL = torch.where(LL > 1e-5, LL, 0.0)# small or negative eigenvalue replace with zero
    
    LL = torch.tensor(LL, dtype = torch.complex64)
                
    pow_L = torch.pow(LL,p) # apply pow function, zero output nan
    diag = torch.nan_to_num(torch.tensor(torch.diag_embed(pow_L),dtype = torch.float32)) # nan replace with 0
    diag = torch.tensor(diag, dtype = torch.complex64) # change dtype with complex 
    pow_cov = V @ diag @ torch.linalg.inv(V)
    pow_cov = torch.tensor(pow_cov,  dtype=torch.float32)
    return pow_cov


def multiple_corr(W, beta, X ,mode = 'predictor'):
    est = W[nonzero_dim(W, 1e-5),:] # non_zero dimension extract in estimator
    t = beta[nonzero_dim(beta,1e-5),:] # non_zero dimension of true beta
    
    
    
    r1 = torch.matrix_rank(est).item() # rank of estimator
    r2 = torch.matrix_rank(t).item() # rank of true beta
    
    # add zero vector in smaller rank parameter
    if r1 - r2 > 0:
        add_vec = torch.zeros(r1 -r2, t.size()[1])
        t = torch.cat((t,add_vec), dim = 0) # zero vector add in true beta 
    elif r1 - r2 < 0:
        add_vec = torch.zeros(r2 -r1, est.size()[1])
        est = torch.cat((est,add_vec), dim = 0) # zero vector add in estimator        
    else:
        pass

        
    if mode == 'predictor':
        est_x = est @ torch.t(X) # mode equals predictor then compute mcorr using beta^{T} X
        true_x = t @ torch.t(X)
    else:
        est_x = est # using only beta
        true_x = t
        
    n = est_x.size()[1]
    
    
    # minus mean of each values
    
    est_x -= torch.mean(est_x, dim=1).unsqueeze(1)
    true_x -= torch.mean(true_x, dim=1).unsqueeze(1)
    
    # calculate covariance matrix 
    
    c_uu = est_x @ torch.t(est_x) / n
    c_vv = true_x @ torch.t(true_x) / n

    c_vu = true_x @ torch.t(est_x) / n
    c_uv =  est_x @ torch.t(true_x)/ n
        
    c_vv_sqrt = pow_cov(c_vv, -0.5)
    c_uu_inv =  pow_cov(c_uu, -1)
    
    whole = c_vv_sqrt @ c_vu @ c_uu_inv @ c_uv @ c_vv_sqrt
    
    # multiple correlation between true predictor and estimate predictor
    
    measure_1 = torch.trace(whole) / torch.matrix_rank(whole)
    
    return measure_1.item()

def F_norm(W, beta):
    
    est = W[nonzero_dim(W, 1e-5),:]
    t = beta[nonzero_dim(beta,1e-5),:]
    
    r1 = torch.matrix_rank(est).item()
    r2 = torch.matrix_rank(t).item()
    
    if r1 - r2 > 0:
        add_vec = torch.zeros(r1 -r2, est.size()[1])
        t = torch.cat((t,add_vec), dim = 0) # zero vector add in true beta 
    elif r1 - r2 < 0:
        add_vec = torch.zeros(r2 -r1, est.size()[1])
        est = torch.cat((est,add_vec), dim = 0) # zero vector add in estimator
    else:
        pass
        
    est_mul = est @ torch.t(est)
    t_mul = t @ torch.t(t)
    
    
    P = est_mul - t_mul
    value = torch.linalg.norm(P, ord = "fro")
    return value.item()



def CMS(model, X):
    
    """
    Generate basis matrix for simulation model
    Args:
        model (char) : denote simulation model in simulation_model.py
        X (tensor) : n * p tensor (input data)

    Returns:
        True basis matrix for our simulation model
    """
    
    num_n = X.size()[0]
    num_p = X.size()[1]
    half_features = int(num_p * 0.5)
    
    
    if model == 'model1':
        beta1 = torch.zeros(num_p, 1)
        beta1[-3] = 1.0
        beta1[-2] = 0.5
        beta1[-1] = 1.0
        true_beta = beta1 / torch.norm(beta1)
    elif model == 'model2':
        beta1 = torch.zeros(num_p, 1)
        beta1[0] = 1.0
        beta1[1] = 1.0
        beta1[2] = 1.0
        beta1[3] = 1.0
        true_beta = beta1 / torch.norm(beta1)
    elif model == 'model3':
        beta1 = torch.zeros(num_p, 1)
        beta1[0] = 1.0
        true_beta = beta1
    elif model == 'model4':
        beta1 = torch.zeros(num_p, 1)
        beta1[0] = 1.0
        beta1[2] = 1.0
        true_beta = beta1 / torch.norm(beta1)
    elif model == 'model5' or model == 'model8':
        beta1 = torch.zeros(num_p, 1)
        beta2 = torch.zeros(num_p, 1)
        
        beta1[:half_features] = 1.0
        beta2[:half_features:2] = 1.0
        beta2[1:half_features:2] = -1.0
        
        beta1 = beta1 / torch.norm(beta1)
        beta2 = beta2 / torch.norm(beta2)
        
        true_beta = torch.cat((beta1, beta2), dim=1)
    elif model == 'model6' or model == 'model7':
        beta1 = torch.zeros(num_p, 1)
        beta2 = torch.zeros(num_p, 1)
        
        beta1[0] = 1.0
        beta2[1] = 1.0
        
        true_beta = torch.cat((beta1, beta2), dim=1)
    else:
        raise ValueError
        
    return true_beta

def refine_projection_loss(M1, M2):
    
    """
    Compute Projection Loss between M1(estimate) and M2(true basis matrix) for exception handling
    
    Args:
        M1 (tensor): p * d matrix
        M2 (tensor): p * d matrix

    Returns:
        Value of projection loss
    """
    
    if len(nonzero_dim(M1.T,1e-5)) == len(nonzero_dim(M2.T,1e-5)):
        non_M1 = M1
        non_M2 = M2
        
        mid1 = torch.mm(non_M1.T, non_M1)
        mid2 = torch.mm(non_M2.T, non_M2)
        
        inv1 = torch.inverse(mid1)
        inv2 = torch.inverse(mid2)
    
        last_1 = torch.mm(inv1, non_M1.T)
        last_2 = torch.mm(inv2, non_M2.T)
    
        pro1 = torch.mm(non_M1, last_1)
        pro2 = torch.mm(non_M2, last_2)
        # ✅ 디바이스 맞추기
        pro2 = pro2.to(pro1.device)
        # loss between projection matrix P_A, P_B
        loss = torch.norm(pro1 - pro2)
        return loss.item()
    
    elif len(nonzero_dim(M1.T,1e-5)) == 0:
        
        non_M2 = M2
        mid2 = torch.mm(non_M2.T, non_M2)
        inv2 = torch.inverse(mid2)
        last2 = torch.mm(inv2, non_M2.T)
        pro2 = torch.mm(non_M2, last2)
        pro1 = torch.zeros(pro2.size()[0], pro2.size()[1])
        loss = torch.norm(pro1 - pro2)
        return loss.item()
    else:
        d0 = max(len(nonzero_dim(M1.T,1e-5)), len(nonzero_dim(M2.T,1e-5)))
        diff_dim = d0 - len(nonzero_dim(M1.T,1e-5))
        
        add_zero_mat = torch.zeros(M1.size()[0], diff_dim, device=M1.device)
        add_M1 = torch.cat([M1, add_zero_mat], axis = 1)
        
        mid1 = (add_M1.T @ add_M1)[:len(nonzero_dim(M1.T,1e-5)),:len(nonzero_dim(M1.T,1e-5))]
        inv1 = torch.inverse(mid1)
        inv_term = (add_M1.T @ add_M1)
        inv_term[:len(nonzero_dim(M1.T,1e-5)),:len(nonzero_dim(M1.T,1e-5))] = inv1
        
        final1 =torch.mm(add_M1, torch.mm(inv_term, add_M1.T))
        
        mid2 = torch.mm(M2.T, M2)
        inv2 = torch.inverse(mid2)
        final2 = torch.mm(M2, torch.mm(inv2, M2.T))
        
        final2 = final2.to(final1.device) # ✅ 여기서 final2를 final1과 같은 디바이스로 이동
        loss = torch.norm(final1 - final2)
        return loss.item()
