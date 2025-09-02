from data_generator import *
from sdr_models import *
from main import *
from common_v2 import *
from measure import *
from dr_init_v2 import *


import argparse
from itertools import product
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from torchvision import datasets, transforms
from sklearn.preprocessing import StandardScaler

import copy
import time
from sklearn.model_selection import KFold

import numpy as np
from typing import List, Dict
import warnings
import math
import random

#from ray import tune

# ✅ cuda:1써야 해서 추가함
#device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

def get_beta_init(X, y, est_dim, init_method):
    if init_method == 'sir':
        return sir(X, y, h=5, r=est_dim, ytype='continuous')
    elif init_method == 'save':
        return save(X, y, h=5, r=est_dim, ytype='continuous')
    elif init_method == 'dr':
        return dr(X, y, h=5, r=est_dim, ytype='continuous')
    elif init_method == 'phd':
        return phd(X, y, r=est_dim)
    elif init_method == 'mave':
        return mave(X, y, d=est_dim, nit=10)
    else:
        raise ValueError(f"Invalid init_method: {init_method}")

def train_model_v2(config, state = 'test'):

    # ✅ GPU 설정 (기본적으로 CPU, GPU 가능하면 CUDA 사용)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # define hyperparamter related to neural network

    init_method = config.get('init_method', 'sir')  # ✅ 기본값은 'sir'
    sdr_func = eval(init_method)  # ✅ function으로 넣기
    sdr_kwargs = config.get('sdr_kwargs', {  # ✅
    'h': 5, 'r': 3, 'ytype': 'continuous'  # 기본값
    })
    h_dim1 = config['h_dim1'] # 첫 번째, 두번째 layer 크기
    h_dim2 = config['h_dim2']
    num_variables =  config["num_features"] # 입력변수 개수 p개
    num_samples = config["sample_size"]  # 데이터 샘플 개수 n
    lambda_0 =  config["lambda_0"] #regularization 계수
    lambda_1 = config.get('lambda_1', 0.01)
    learning_rate =  config['lr']  # 학습률
    epochs = config['epoch']  #epoch 수
    seed_val = config.get('seed', -1)
    data_seed = config.get('data_seed', -1) 
    
    data_path = config.get('path', None)
    batch = config.get('use_batch', False)
    or_pen = config.get('or_pen','pro')
    dim = config.get("dim", "unknown")
    
    model_type = config['model_num']
    
    # control seed value
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val) # if use multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed_val)
    
    # ✅  cpu 해제
    #device = torch.device("cpu")
    
    #dspnn 모델 구조 정의 : 2 hidden layer
    model = ray_SDR_net(input_dim = num_variables, h1_dim = h_dim1, h2_dim = h_dim2).to(device)
    # define our loss 평균제곱오차
    criterion = nn.MSELoss()#.to(device)  # ✅ 손실 함수도 GPU로 이동
    
    # define our dataset if data path is none then implement simulation datase
    if data_path is None: #data_path가 없을 때 synthetic data 사용
        if state == 'train': # 모델학습, 검증용 : 8:2로 쪼갬
            dataset = SyntheticDataset(sample_size = num_samples, num_features = num_variables, model_num= model_type, seed = data_seed)
            train_size = int(0.8 * len(dataset)) 
            val_size = len(dataset) - train_size
            train_indices = [x for x in range(0, train_size)] #인덱스 만들어서
            
            train_dataset = Subset(dataset, train_indices) #학습 데이터셋 빼내기
            val_dataset = Subset(dataset,  list(set(range(len(dataset))) - set(train_indices)))
            
        elif state == 'test': # 실험 평가용 , train:test / 8:2 비율로 서로 다르게 만듬(seed)
            train_dataset = SyntheticDataset(sample_size = num_samples, num_features = num_variables, model_num= model_type, seed = data_seed)
            add_sample =  int(0.2 * num_samples)
            val_dataset = SyntheticDataset(sample_size = add_sample, num_features = num_variables, model_num= model_type, seed = data_seed + 100000)
            train_size = len(train_dataset)
            val_size = len(val_dataset)

    else: #data_path 가 주어졌을 때 : csv 데이터 사용
        dataset = MyDataset(data_path)
        
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_indices = [x for x in range(0, train_size)]

        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset,  list(set(range(len(dataset))) - set(train_indices)))
        
    train_loader = DataLoader(train_dataset, batch_size = train_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size = val_size, shuffle=False)
    
    
    for train_x, train_y in train_loader: # train_loader에서 데이터를 불러와 X, y 변수에 저장
        X, y = train_x, train_y
        
    # dr init and calculate covariance
    v_x = copy.deepcopy(torch.cov(X.T)) # X 데이터의 **공분산 행렬 (p×p)**을 복사해서 v_x에 저장 (deepcopy이므로 v_x바꿔도 torch.cov()안바뀜)
    
    # if true dimension is unknown, then first using ladle estimator
    
    if dim == 'unknown':
        est = LadleEstimator_v2(sdr_func=sdr_func, sdr_kwargs=sdr_kwargs)  # ✅
        est.fit(X, y)
        print("EST dim:", est.get_results()['rhat'].item())
        
        ## 조건에 따라 초기화 방식 선택
        # h_dim1이 추정된 dim+2또는 5 중 큰값보다 작은 경우 → 그냥 그대로 사용
        if config['h_dim1'] <=  max(est.get_results()['rhat'].item() + 2, 5):
            est_dim = config['h_dim1']
            print("EST_dim cond1:", est_dim)
            #sir_init, _, init_lambda = sir(X, y, h = 5, r = est_dim , ytype = 'continuous') #첫번째 반환값은 sir_init저장, 두번째는 버림, 마지막은 init_lambda에
            
            beta_init, _, init_lambda = get_beta_init(X, y, est_dim, init_method) #🧠 이제 여기서 mave가 안된다 왜냐면 init_lambda 때문에
            
            weight_dict = {'layer1.weight': copy.deepcopy(beta_init.T)}
            model.apply(init_weights) #apply로 호출하면, measure에서 온 init_weights 함수가 model의 각 레이어에 적용(init_weights : xaiver 처리 하는 과정임)
            # model.custom_weight_init(weight_dict, seed_val) 
            
        # h_dim2이 큰 경우 -> m
        else:
            #config['h_dim1'] >  max(est.get_results()['rhat'].item() + 2, 5) 
            est_dim =  max(est.get_results()['rhat'].item() + 2, 5)
            print("EST_dim cond2:", est_dim)
            #beta_part, _, init_lambda = sir(X, y, h = 5, r = est_dim , ytype = 'continuous')
            beta_part, _, init_lambda = get_beta_init(X, y, est_dim, init_method)
            
            diff_dim  = config['h_dim1'] - est_dim
            rest_part = torch.zeros(num_variables, diff_dim)
            init_weight = torch.cat((beta_part, rest_part), 1)
            weight_dict = {'layer1.weight': copy.deepcopy(init_weight.T)}
            model.apply(init_weights)
            # model.custom_weight_init(weight_dict, seed_val) 
            model.state_dict()['layer2.weight'][:,est_dim:] = 0.0
        
    elif dim == 'known':
        est_dim = config['h_dim1']
        # sir_init, _, _ = sir(X, y, h = 5, r = h_dim1 , ytype = 'continuous')
        beta_part, _, _ = get_beta_init(X, y, est_dim, init_method)

        # weight_dict = {'layer1.weight': copy.deepcopy(dr_init.T)}
        model.apply(init_weights)
        # model.custom_weight_init(weight_dict, seed_val) 
        
    else:
        raise Valuerror
            
    optimizer = optim.SGD(model.parameters(), lr = learning_rate)  
    
    train_mse_list = []
    val_mse_list = []
    
    train_custom_list = []
    val_custom_list = []
                
    best_loss = float('inf')
    best_params = None

    for epoch in range(epochs):
        
         #loss function ; l(g,gam; X,Y) =(Y-g(gamTX))^2
        for inputs, labels in train_loader:
                        
            inputs, labels =  inputs.to(device), labels.to(device) #input은 x값이고, labels는 y값임
            outputs = model(inputs)
            loss = criterion(outputs, labels)  #패널티 없이 mse 실제 결과와 추정 결과 비교하기
        
        # orthogonal penalty (PNN) loss에 추가
        ortho_regularization = torch.tensor(0., requires_grad=True)
        lam0_penalty = torch.tensor(lambda_0, requires_grad=True) 
        for name, param in model.named_parameters(): 
            if 'layer1' in name and "weight" in name:
                weight = param.view(param.size(0), -1) #weight 행렬을 2D 형태로 reshape하고,
                weight = weight[:est_dim,:] #est_dim (추정된 중심 차원 수)까지만 추출
                if or_pen == 'pro':
                    ortho_regularization = ortho_regularization + torch.norm(torch.mm(weight, weight.t()) - torch.eye(weight.size(0),device=device))**2
                    loss += lam0_penalty * ortho_regularization #beta끼리만 직교하는지 보는거
                elif or_pen == 'orthogonal':
                    ortho_regularization = ortho_regularization + torch.norm(torch.mm(torch.mm(weight, v_x), weight.t()) - torch.eye(est_dim,device=device))**2 #공분산 부분을 넣어주는 것(논문은 얘임)
                    loss += lam0_penalty * ortho_regularization
                else:
                    raise ValueError
                    
        # gradient update using smooth term of our loss function         
        #계산된 total loss (예측 + penalty)를 바탕으로 gradient 계산 + 업데이트
        optimizer.zero_grad() #역전파 할 때 
        loss.backward()
        optimizer.step()
                
        for name, param in model.named_parameters():
            if 'layer1' in name and "weight" in name:
                u_first_param = copy.deepcopy(param.data)

        #추후에 쓰기위한 penalty 계산해놓기 (위와 동일)
        if or_pen == 'pro':
            updated_penalty = pro_penalty(u_first_param, lambda_0)
        elif or_pen == 'orthogonal':
            updated_penalty = ortho_penalty(u_first_param, v_x ,lambda_0)
        else:
            raise ValueError
            
        if dim == 'unknown':
            model.state_dict()['layer2.weight'] = adj_GroupLasso_update_p(model.state_dict()['layer2.weight'], lambda_1, optimizer.param_groups[0]['lr'], init_lambda)
            penalty_2 = p_adj_pen(lambda_1, model.state_dict()['layer2.weight'], init_lambda)
            layer2_weight = model.state_dict()['layer2.weight']
            #dead_dims = (layer2_weight.norm(p=2, dim=0) < 1e-6).sum().item()
            #live_dims = (layer2_weight.norm(p=2, dim=0) >= 1e-6).sum().item()
            #print(f"[DEBUG] Dead dims: {dead_dims}, Live dims: {live_dims}")

            #학습 / 검증용 MSE 다시 계산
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
            
            #custom_loss = 예측 오차 + 정사성 penalty + (optional) group lasso penalty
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
                
            if optimizer.param_groups[0]['lr'] < 1e-20: #learning rate가 너무 작아지면 학습 종료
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
            current_params = copy.deepcopy(model.state_dict())
            
            if val_custom_list[epoch] < best_loss:
                best_loos = val_custom_list[epoch]
                best_params = copy.deepcopy(current_params)
            else:
                model.load_state_dict(best_params)
                optimizer.param_groups[0]['lr'] *= 0.9
                print('decay')
                
            if optimizer.param_groups[0]['lr'] < 1e-20:
                break
            
        else:
            raise ValueError
            
    if dim == 'unknown':
        return train_mse_list, val_mse_list, train_custom_list, val_custom_list, model, est_dim
    else :
        return train_mse_list, val_mse_list, train_custom_list, val_custom_list, model, None