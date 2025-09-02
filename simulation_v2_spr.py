# load packages

from data_generator import *
from sdr_models import *
from main import *
from common import *
from measure import *
from test_model_v2_simul import *
from measure import *

import os
import time
import warnings
import torch
from torch.utils.data import DataLoader, random_split, Dataset, Subset

import numpy as np
import pandas as pd
import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
import rpy2.robjects.packages as rpackages
import rpy2.robjects as ro
from sklearn.model_selection import KFold
from datetime import datetime

torch.set_printoptions(sci_mode=False)
warnings.filterwarnings("ignore")

# pnn이랑 dspnn을 섞은 버전

def run_simulation_v2_spr(num_simulations, best_config=None, best_config1=None, start_num=0):
    assert best_config or best_config1, "At least one of best_config or best_config1 must be provided."

    # Setup: which models to run
    run_dspnn = best_config is not None
    run_pnn = best_config1 is not None
    
    init_method = best_config.get('init_method', 'dr') if run_dspnn else best_config1.get('init_method', 'dr')
    sdr_func = eval(init_method)
    sdr_kwargs = best_config.get('sdr_kwargs', {'h': 5, 'r': 2, 'ytype': 'continuous'}) if run_dspnn else best_config1.get('sdr_kwargs', {'h': 5, 'r': 2, 'ytype': 'continuous'})

    
    '''
    init_method = best_config.get('init_method', 'sir')  # ✅ 기본값은 'sir'
    sdr_func = eval(init_method)  # ✅ function으로 넣기
    sdr_kwargs = best_config.get('sdr_kwargs', { 'h': 5, 'r': 3, 'ytype': 'continuous' })
'''
    
    # define columns name
    col_name = ['Mean_mse', 'Test_mse', 'test_mse_dspnn','test_mse_pnn', "test_LLR",
                "DSPNN_projection_loss","PNN_projection_loss",
                "SIR_projection_loss","SAVE_projection_loss", "DR_projection_loss",
               "MAVE_projection_loss", "rMAVE_projection_loss", 'init_dim', #'init_dim' : 'rhat', 'est_DSPNN' : 'est_dim'
               "est_DSPNN", "Ladle", "BIC_lal", "BIC_zmp"]
    
    #generate dataframe to save simulation results
    df = pd.DataFrame(index=range(num_simulations), columns=col_name)
    
    
    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d_%H%M")  # '2025-05-05_1143' 형식
    
    for i in range(start_num, num_simulations):
        # 현재 날짜/시간 가져오기
        
        os.makedirs("Simulation_results0505", exist_ok=True)
        os.makedirs("Simulation_model_parameters0505/DSPNN/", exist_ok=True)
        os.makedirs("Simulation_model_parameters0505/PNN/", exist_ok=True)

        dspnn_path = 'Simulation_model_parameters0505/DSPNN/'
        pnn_path = 'Simulation_model_parameters0505/PNN/'
        if best_config1 is not None:
            # PNN 모델 저장
            output_filename = (
                f"pnn_simulation_results_{best_config1['model_num']}_{best_config1['init_method']}_"
                f"(n={best_config1['sample_size']}_p={best_config1['num_features']})_v2_{timestamp}.spr.csv"
            )
        else:
            # DSPNN 모델 저장
            output_filename = (
                f"dspnn_simulation_results_{best_config['model_num']}_{best_config['init_method']}_"
                f"(n={best_config['sample_size']}_p={best_config['num_features']})_v2_{timestamp}.spr.csv"
            )

        if start_num != 0:
            df = pd.read_csv(
                f"Simulation_results0505/simulation_results_{best_config['model_num']}_{best_config['init_method']}_"
                f"(n={best_config['sample_size']}_p={best_config['num_features']})_v2.spr.csv"
            )
        
        
        print('-' * 100)
        print(f"{i + 1}-th Simulation")
        

        '''
        best_config['data_seed'] = i
        best_config1['data_seed'] = i'''
        
        #✅ 새로 추가된 부분
        sample_size = best_config['sample_size'] if run_dspnn else best_config1['sample_size']
        num_features = best_config['num_features'] if run_dspnn else best_config1['num_features']
        model_num = best_config['model_num'] if run_dspnn else best_config1['model_num']
        
        if run_dspnn:
            best_config['data_seed'] = i
        if run_pnn:
            best_config1['data_seed'] = i
        '''
        train_set = SyntheticDataset(sample_size = best_config['sample_size'], num_features = best_config['num_features'], 
                                 model_num = best_config['model_num'] , seed = best_config['data_seed'])
        
        test_set = SyntheticDataset(sample_size = int(0.2 * best_config['sample_size']), num_features = best_config['num_features'],
                                    model_num= best_config['model_num'], seed = best_config['data_seed'] + 100000)
        # full batch train
        train_size = len(train_set)
        train_loader = DataLoader(train_set, batch_size = train_size , shuffle=True) #DataLoader : 데이터셋을 배치 단위로 나눠서 모델에 공급해주는 도구
        test_loader = DataLoader(test_set, batch_size = int(0.2 * train_size) , shuffle=False)
        '''

        train_set = SyntheticDataset(sample_size=sample_size, num_features=num_features, model_num=model_num, seed=i)
        test_set = SyntheticDataset(sample_size=int(0.2 * sample_size), num_features=num_features, model_num=model_num, seed=i + 100000)

        train_loader = DataLoader(train_set, batch_size=len(train_set), shuffle=True)
        test_loader = DataLoader(test_set, batch_size=len(test_set), shuffle=False)
        
        #데이터를 한 배치씩 꺼내서 X, y, test_X, test_y에 저장 (마지막 배치만 저장됨. 어차피 전체데이터가 한 배치임)
        for t_x, t_y in train_loader:
            X, y = t_x, t_y
        for v_x, v_y in test_loader:
            test_X, test_y = v_x, v_y
        '''
        # calculate baseline mse(mean model)
        y_mean = torch.mean(y)
        val_y_mean = torch.mean(test_y)
        
        mse_mean = torch.mean((y - y_mean) ** 2)
        val_mse_mean = torch.mean((test_y - val_y_mean)**2)
        
        test_size = int(0.2 * best_config['sample_size'])
        
        
        # fitting DSPNN, r_hat is init value of using Ladle estimator
        
        train_mse_list , val_mse_list, train_custom_list, val_custom_list, model, r_hat = train_model_v2(best_config, state = 'test')
        
        df.iloc[i, 12] = r_hat #init_dim
        
        # fitting PNN
        
        train_mse_list1 , val_mse_list1, train_custom_list1, val_custom_list1, model1 = train_model_v2(best_config1, state = 'test')
        
        df.iloc[i,:4] = mse_mean.item(), val_mse_mean.item(), val_mse_list[-1], val_mse_list1[-1]
        
        # fitting existing SDR models
        
        sir = sdr(X, y, dim = best_config1['h_dim1'], mode = 'sir')
        save = sdr(X, y, dim = best_config1['h_dim1'], mode = 'save')
        dr = sdr(X, y, dim = best_config1['h_dim1'], mode = 'dr')
        mave = sdr(X, y, dim = best_config1['h_dim1'], mode = 'mave')
        rmave = sdr(X, y, dim = best_config1['h_dim1'], mode = 'rmave')
        
        # Estimator of working dimension using DSPNN
        
        est_dim = len(nonzero_dim(model.state_dict()['layer2.weight'].T, 1e-5))
        
        df.iloc[i, 13] = est_dim #est_DSPNN

        dspnn_est = model.state_dict()['layer1.weight'].T[:,:est_dim] #딥러닝 모델의 첫 번째 레이어가 학습한 weight 중에서"DSPNN이 group lasso를 통해 살려낸 방향, cms의 기저 beta 추정값.
        pnn_est = model1.state_dict()['layer1.weight'].T
        
        # true central mean subspace
        
        true_est = CMS(best_config['model_num'], X)
        
        # calculate projection loss based on each SDR models
        
        df.iloc[i,5:7] = refine_projection_loss(dspnn_est, true_est), refine_projection_loss(pnn_est, true_est)
        
        df.iloc[i,7:10] = refine_projection_loss(sir, true_est), refine_projection_loss(save, true_est), refine_projection_loss(dr, true_est)
        df.iloc[i,10:12] = refine_projection_loss(mave, true_est), refine_projection_loss(rmave, true_est)
        '''
        # print(true_est)
        
        y_mean, val_y_mean = torch.mean(y), torch.mean(test_y)
        mse_mean = torch.mean((y - y_mean) ** 2)
        val_mse_mean = torch.mean((test_y - val_y_mean) ** 2)
        df.iloc[i, 0:2] = mse_mean.item(), val_mse_mean.item()

        if run_dspnn:
            train_mse_list, val_mse_list, train_custom_list, val_custom_list, model, r_hat = train_model_v2(best_config, state='test')
            df.iloc[i, 2] = val_mse_list[-1]
            df.iloc[i, 12] = r_hat
            est_dim = len(nonzero_dim(model.state_dict()['layer2.weight'].T, 1e-5))
            df.iloc[i, 13] = est_dim
            dspnn_est = model.state_dict()['layer1.weight'].T[:, :est_dim]

        if run_pnn:
            train_mse_list1, val_mse_list1, train_custom_list1, val_custom_list1, model1, _ = train_model_v2(best_config1, state='test')
            df.iloc[i, 3] = val_mse_list1[-1]
            pnn_est = model1.state_dict()['layer1.weight'].T

        true_est = CMS(model_num, X)
        
        if run_dspnn:
            df.iloc[i, 5] = refine_projection_loss(dspnn_est, true_est)
        if run_pnn:
            df.iloc[i, 6] = refine_projection_loss(pnn_est, true_est)
        
            sir = sdr(X, y, dim=best_config1['h_dim1'], mode='sir')
            save = sdr(X, y, dim=best_config1['h_dim1'], mode='save')
            dr = sdr(X, y, dim=best_config1['h_dim1'], mode='dr')
            mave = sdr(X, y, dim=best_config1['h_dim1'], mode='mave')
            rmave = sdr(X, y, dim=best_config1['h_dim1'], mode='rmave')

            df.iloc[i,7:10] = refine_projection_loss(sir, true_est), refine_projection_loss(save, true_est), refine_projection_loss(dr, true_est)
            df.iloc[i,10:12] = refine_projection_loss(mave, true_est), refine_projection_loss(rmave, true_est)
            # fit local linear regression
        
            pandas2ri.activate()

            #num_predictors = best_config1['h_dim1']

            dr_x = X @ dr
            dr_test = test_X @ dr
            '''
            predictor_df = pd.DataFrame(dr_x.numpy(), columns=[f'x{i}' for i in range(1, num_predictors + 1)])
            predictor_df['y'] = y.numpy()

            loess = robjects.r['loess']
            predictor_df_r = ro.conversion.py2rpy(predictor_df)
            formula = robjects.Formula('y ~ ' + ' + '.join(predictor_df.columns[:-1]))
            loess_model = loess(formula, data=predictor_df_r, span = 0.5, degree = 1)

            new_data = pd.DataFrame(dr_test.numpy(), columns=[f'x{i}' for i in range(1, num_predictors + 1)])
            new_data_r = ro.conversion.py2rpy(new_data)

            y_pred_r = robjects.r.predict(loess_model, new_data_r)
            y_pred = torch.tensor(np.array(y_pred_r), dtype=torch.float32)

            nan_mse = np.nanmean((test_y.numpy().reshape(-1,) - y_pred.numpy())**2)
            df.iloc[i,4] = nan_mse'''
            predictor_df = pd.DataFrame(dr_x.numpy(), columns=[f'x{i}' for i in range(1, best_config1['h_dim1'] + 1)])
            predictor_df['y'] = y.numpy()
            loess = robjects.r['loess']
            predictor_df_r = ro.conversion.py2rpy(predictor_df)
            formula = robjects.Formula('y ~ ' + ' + '.join(predictor_df.columns[:-1]))
            loess_model = loess(formula, data=predictor_df_r, span=0.5, degree=1)

            new_data = pd.DataFrame(dr_test.numpy(), columns=[f'x{i}' for i in range(1, best_config1['h_dim1'] + 1)])
            new_data_r = ro.conversion.py2rpy(new_data)
            y_pred_r = robjects.r.predict(loess_model, new_data_r)
            y_pred = torch.tensor(np.array(y_pred_r), dtype=torch.float32)

            nan_mse = np.nanmean((test_y.numpy().reshape(-1,) - y_pred.numpy())**2)
            df.iloc[i, 4] = nan_mse
        
        
        
        
        
        
        
        #----------------------------------

        
        # To compare ohter order determination method (ladle/ BIC)
         
        ladle = LadleEstimator_v2(sdr_func=sdr_func, sdr_kwargs=sdr_kwargs) # ✅
        bic_lal = BIC_Estimator_v2(sdr_func=sdr_func, sdr_kwargs=sdr_kwargs,method = 'lal') # ✅
        bic_zmp = BIC_Estimator_v2(sdr_func=sdr_func, sdr_kwargs=sdr_kwargs,method = 'zmp') # ✅
        ladle.fit(X, y)
        bic_lal.fit(X, y)
        bic_zmp.fit(X, y)
        '''        
        df.iloc[i,-3] = ladle.get_results()['rhat'].item()
        df.iloc[i,-2:] = bic_lal.get_results()['rhat'].item(), bic_zmp.get_results()['rhat'].item()'''
        df.iloc[i, -3] = ladle.get_results()['rhat'].item()
        df.iloc[i, -2:] = bic_lal.get_results()['rhat'].item(), bic_zmp.get_results()['rhat'].item()       
        
        
        
        
        '''
        dspnn_path += str(best_config['model_num']) +'_'+ str(best_config['init_method']) + '/n='+ str(best_config['sample_size'])+ '_p=20/model'+ str(i) + 'parameters_v2.2.2.pth'
        pnn_path += str(best_config1['model_num']) +'_'+ str(best_config['init_method']) + '/n='+ str(best_config1['sample_size'])+ '_p=20/model'+ str(i) + 'parameters_v2.2.2.pth
        #✅  경로 생성
        os.makedirs(os.path.dirname(dspnn_path), exist_ok=True)
        os.makedirs(os.path.dirname(pnn_path), exist_ok=True)

        torch.save(model.state_dict(), dspnn_path)
        torch.save(model1.state_dict(), pnn_path)
        df.to_csv('Simulation_results/simulation_results_'+ str(best_config['model_num']) +'_'+ str(best_config['init_method']) +'_(n='+ str(best_config['sample_size'])+ '_p=20)_v2.2.2.csv', index = False)'''
        
         # Save model parameters and results
        if run_dspnn:
            dspnn_path = f"Simulation_model_parameters0505/DSPNN/{output_filename}.spr.pth"
            os.makedirs(os.path.dirname(dspnn_path), exist_ok=True)
            torch.save(model.state_dict(), dspnn_path)

        if run_pnn:
            pnn_path = f"Simulation_model_parameters0505/PNN/{output_filename}.spr.pth"
            os.makedirs(os.path.dirname(pnn_path), exist_ok=True)
            torch.save(model1.state_dict(), pnn_path)

        

        df.to_csv(f"Simulation_results0505/{output_filename}", index=False)
        
        
    return df