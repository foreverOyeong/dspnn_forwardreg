from data_generator import *
from sdr_models import *
from main import *
from common import *
from measure import *
from dr_init_v2 import *
from test_model_v2 import *

from itertools import product
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from torchvision import datasets, transforms

import copy
import time
from sklearn.model_selection import KFold

import os
import numpy as np
from typing import List, Dict
import warnings
import math
from ray.train.torch import get_device
import random
from ray import tune
import ray  
from ray import train
import optuna
def cv_train_model_v2(config,trial=None):
    # ✅ ray에서는 cuda지정 불가..

    device = get_device()
    print("🔥 CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("🔥 Using device:", device)

    
    # set basic hyperparameter
    init_method = config.get('init_method', 'sir')  # ✅ 기본값은 'sir'
    sdr_func = eval(init_method)  # ✅ function으로 넣기
    sdr_kwargs = config.get('sdr_kwargs', {  # ✅
    'h': 5, 'r': 3, 'ytype': 'continuous'  # 기본값
    })
    h_dim1 = config['h_dim1']
    h_dim2 = config['h_dim2']
    num_variables =  config.get("num_features" ,10)
    num_samples = config.get("sample_size", 100)  
    lambda_0 =  config.get("lambda_0", 0.01) 
    lambda_1 = config.get('lambda_1', 0.01)
    learning_rate =  config['lr']  
    epochs = config['epoch']  
    seed_val = config.get("seed", 1) 
    num_folds = config.get('num_cv', 5)
    
    data_path = config.get('path', None)
    or_pen = config.get('or_pen','pro')
    dim = config.get("dim", "unknown")
    
    model_type = config['model_num']
    
    # seed control
    
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # np.random.seed(seed_val)
    random.seed(seed_val)

    #device = torch.device("cpu")
    
    
    # define our dataset if data path is none then implement simulation dataset
    
    if data_path is None:
        dataset = SyntheticDataset(sample_size = num_samples, num_features = num_variables, model_num= model_type, seed = seed_val)
    else:
        path = '/home/leeje008/' + data_path
        dataset = MyDataset(path)
        
    # weight init using directinal regression using whole train-set
    
    whole_sample_size = len(dataset)
    dataloader = DataLoader(dataset, batch_size = whole_sample_size, shuffle=True)
    #위에서 만든 데이터 한 번에 불러오기
    
    # save cross validation result# 코드 제일 위에 반드시 선언되어야 합니다!
    cv_mse_list = [0.0 for _ in range(num_folds)]  # 또는 fold 수에 맞게 초기화
    cv_list = [0.0 for _ in range(num_folds)]
    
    #cv_list = [np.nan] * num_folds #cv각 fold에서 나온 beta(?) 저장할 리스트
    #cv_mse_list = [np.nan] * num_folds #각 fold의 mse 결과 저장
    dim_list = [np.nan] * num_folds #각 fold에서 선택된 차원 저장
    

    kf = KFold(n_splits=num_folds, shuffle=True) #data를 num_fold개수로 나누기
    
    # split the data set
    # 각 fold마다 학습용(train)과 검증용(validation) 인덱스를 반환
    #enumerate()를 통해 fold 부르기 K-fold cross-validation을 할 때, 현재 몇 번째 fold를 처리 중인지 나타내는 변수명
    for fold, (train_indices, val_indices) in enumerate(kf.split(dataset)):
        
        # if batch train is true then batch model load otherwise use only penalty model
        
        model = ray_SDR_net(input_dim = num_variables, h1_dim = h_dim1, h2_dim = h_dim2).to(device)
        
        criterion = nn.MSELoss()#.to(device)
        
        train_set = Subset(dataset, train_indices)
        val_set = Subset(dataset, val_indices)
        
        # full batch train
        
        num_train = len(train_set)
        num_val = len(val_set)
        
        '''
        train_loader = DataLoader(train_set, batch_size = num_train, shuffle=True)
        val_loader = DataLoader(val_set, batch_size = num_val, shuffle=False)
        '''
        train_loader = DataLoader(train_set,
                              batch_size=num_train,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=2)
        val_loader   = DataLoader(val_set,
                              batch_size=num_val,
                              shuffle=False,
                              pin_memory=True,
                              num_workers=2)
        
        for train_x, train_y in train_loader:
            X, y = train_x, train_y
            
        # if did not know about determination of dimension, then estimate by ladle estimator
    
        if dim == 'unknown':
            est = LadleEstimator_v2(sdr_func=sdr_func, sdr_kwargs=sdr_kwargs)  # ✅
            est.fit(X, y)
            
            if config['h_dim1'] <= max(est.get_results()['rhat'].item() + 2, 5):
                est_dim = config['h_dim1']
                #sir_init, _, dr_lambda = sir(X, y, h = 5, r = config['h_dim1'] , ytype = 'continuous')
                beta_init, _, init_lambda = get_beta_init(X, y, est_dim, init_method)
                weight_dict = {'layer1.weight': copy.deepcopy(beta_init.T)}
                model.apply(init_weights)
                # model.custom_weight_init(weight_dict, seed_val)
            
            else:
                config['h_dim1'] >  max(est.get_results()['rhat'].item() + 2, 5)
                est_dim =  max(est.get_results()['rhat'].item() + 2, 5)
                #dr_part, _, dr_lambda = sir(X, y, h = 5, r = est_dim , ytype = 'continuous')
                beta_part, _, init_lambda = get_beta_init(X, y, est_dim, init_method)
                diff_dim  = config['h_dim1'] - est_dim
                rest_part = torch.zeros(num_variables, diff_dim)
                init_weight = torch.cat((beta_part, rest_part), 1) # shape: [p, h_dim1]
                weight_dict = {'layer1.weight': copy.deepcopy(init_weight.T)} # shape: [h_dim1, p]
                model.apply(init_weights)
                # model.custom_weight_init(weight_dict, seed_val)
                model.state_dict()['layer2.weight'][:,est_dim:] = 0.0

            
        elif dim == 'known':
            est_dim = config['h_dim1']
            #sir_init, _, _ = sir(X, y, h = 5, r = config['h_dim1'] , ytype = 'continuous')
            beta_init, _, _ = get_beta_init(X, y, est_dim, init_method)
            # weight_dict = {'layer1.weight': copy.deepcopy(init_wegiht.T)}
            model.apply(init_weights)
            # model.custom_weight_init(weight_dict, seed_val)
        else:
            raise Valuerror
            
        v_x = torch.cov(X.T).to(device)
                    
        # define optimizer             
        optimizer = optim.SGD(model.parameters(), lr = learning_rate)
        
        train_mse_list = []
        val_mse_list = []
        
        train_custom_list = []
        val_custom_list = []
        
        best_loss = float('inf')
        best_params = None
        
        
        for epoch in range(epochs):
            
                            
            for inputs, labels in train_loader:
                inputs, labels =  inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            ortho_regularization = torch.tensor(0., requires_grad=True)
            lam0_penalty = torch.tensor(lambda_0, requires_grad=True)
            '''
            ortho_regularization = torch.tensor(0., device=device, requires_grad=True)
            lam0_penalty = torch.tensor(lambda_0, device=device, requires_grad=True)
'''
            
            for name, param in model.named_parameters():
                if 'layer1' in name and "weight" in name:
                    weight = param.view(param.size(0), -1)
                    weight = weight[:est_dim,:]
                    if or_pen == 'pro':
                        ortho_regularization = ortho_regularization + torch.norm(torch.mm(weight, weight.t()) - torch.eye(weight.size(0),device=device))**2
                        loss += lam0_penalty * ortho_regularization
                    elif or_pen == 'orthogonal':
                        ortho_regularization = ortho_regularization + torch.norm(torch.mm(torch.mm(weight, v_x), weight.t()) -torch.eye(weight.size(0),device=device))**2
                        loss += lam0_penalty * ortho_regularization
                    else:
                        raise ValueError
                        
            # gradient update using smooth term of our loss function    
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            for name, param in model.named_parameters():
                if 'layer1' in name and "weight" in name:
                    u_first_param = copy.deepcopy(param.data)
                    
            if or_pen == 'pro':
                updated_penalty = pro_penalty(u_first_param, lambda_0)
            elif or_pen == 'orthogonal':
                updated_penalty = ortho_penalty(u_first_param, v_x ,lambda_0)
            else:
                raise ValueError
                                
            if dim == 'unknown':
                model.state_dict()['layer2.weight'] = adj_GroupLasso_update_p(model.state_dict()['layer2.weight'], lambda_1, 
                                                                              optimizer.param_groups[0]['lr'], init_lambda)
                penalty_2 = p_adj_pen(lambda_1, model.state_dict()['layer2.weight'], init_lambda)
                
                with torch.no_grad():
                    u_train_loss = 0.0
                    u_valid_loss = 0.0
                    
                    for inputs, labels in train_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        
                        u_loss = criterion(outputs, labels)
                        u_train_loss += u_loss
                        
                    train_mse_list.append(u_train_loss.item())
                    
                    for val_inputs, val_outputs in val_loader:
                        val_inputs, val_outputs = val_inputs.to(device), val_outputs.to(device)
                        val_pred = model(val_inputs)
                        u_val_loss = criterion(val_pred, val_outputs)
                        u_valid_loss += u_val_loss
                        
                    val_mse_list.append(u_valid_loss.item())
                    
                custom_loss = u_train_loss + updated_penalty +  penalty_2
                cus_val_loss = u_valid_loss + updated_penalty +  penalty_2
                
                train_custom_list.append(custom_loss.item())
                val_custom_list.append(cus_val_loss.item())
                
                current_params = copy.deepcopy(model.state_dict())
                param_diff = l2_loss(current_params, best_params)
                lr_term = optimizer.param_groups[0]['lr'] * 0.5
                param_diff = param_diff * lr_term
                
                # define line search
                
                if train_custom_list[epoch] < best_loss - param_diff:
                    best_loss = train_custom_list[epoch]
                    best_params = copy.deepcopy(current_params)
                else:
                    model.load_state_dict(best_params)
                    optimizer.param_groups[0]['lr'] *= 0.9
                    
                print(f"[fold {fold}] Early stopping at epoch {epoch}, lr={optimizer.param_groups[0]['lr']}")
                if optimizer.param_groups[0]['lr'] < 1e-20:
                     break
                
            elif dim == 'known':
                with torch.no_grad():
                    u_train_loss = 0.0
                    u_valid_loss = 0.0
                    
                    for inputs, labels in train_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        
                        u_loss = criterion(outputs, labels)
                        u_train_loss += u_loss
                        
                    train_mse_list.append(u_train_loss.item())
                    
                    for val_inputs, val_outputs in val_loader:
                        val_inputs, val_outputs = val_inputs.to(device), val_outputs.to(device)
                        val_pred = model(val_inputs)
                        u_val_loss = criterion(val_pred, val_outputs)
                        u_valid_loss += u_val_loss
                    
                    val_mse_list.append(u_valid_loss.item())
                    
                custom_loss = u_train_loss + updated_penalty 
                cus_val_loss = u_valid_loss + updated_penalty
                
                train_custom_list.append(custom_loss.item())
                val_custom_list.append(cus_val_loss.item())
                
            else:
                raise ValueError
        #trial.report(cus_val_loss, step=epoch)
        #if trial.should_prune():
        #    raise optuna.exceptions.TrialPruned()                             
        print(f"[fold {fold}] val_mse_list: {val_mse_list}")
        print(f"[fold {fold}] val_custom_list: {val_custom_list}")

        # fold 내부에서 val_mse_list, val_custom_list가 채워졌다고 가정
        cv_mse_list[fold] = val_mse_list[-1]
        cv_list[fold] = val_custom_list[-1]

        print("cv_mse_list:", cv_mse_list)
        print("cv_list:", cv_list)
        cv_val_mse = sum(cv_mse_list) / len(cv_mse_list)
        cv_custom_loss =  sum(cv_list) / len(cv_list)
    #return {
    #    "cv_val_mse": cv_val_mse,
    #    "cv_custom_loss": cv_custom_loss
    #}    
    tune.report({
        "cv_val_mse":cv_val_mse,
        "cv_custom_loss":  cv_custom_loss
        })
        