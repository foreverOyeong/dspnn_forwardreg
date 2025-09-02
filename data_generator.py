import torch
from torch.utils.data import Dataset
from simulation_model import *
from stat_sampler import *
import pandas as pd

# generate Simulation dataset using number of variable, number of samples and model equation (need to be self defined)
class SyntheticDataset(Dataset):
    def __init__(self, sample_size, num_features, model_num , seed = None):
        # sample_size : 샘플 몇개 만들지, num_features : 변수 몇개 만들지, model_num : 어떤 모델으로 y값 만들지, seed : 랜덤
        super().__init__() #
        self.sample_size = sample_size
        self.num_features = num_features
        self.model_num = model_num
        self.seed = seed
        
        if seed is not None:
            torch.manual_seed(seed)
        
        mul_sample = sample_from_multivariate(num_samples = self.sample_size, num_variables = self.num_features, seed = self.seed)
        # x들을 다변량 정규분포에서 뽑아옴. from stat_sampler
        
        # Generate random input values.
        self.X = mul_sample.sampler() # sample_from_multivariate 에서 sample 뽑아내는 함수 부르기
        
        # Generate output values based on the model function
        with torch.no_grad(): #자동 미분 비활성화 with torch.no_grad()가 적용된 Tensor를 사용하면 계산 시 연산 속도가 빨라진다. 하지만 backpropagation을 할 수 없기에 학습은 불가
            if model_num == 'model1':
                self.y = model1(self.X) 
            elif model_num == 'model2':
                self.y = model2(self.X) 
            elif model_num == 'model3':
                self.y = model3(self.X) 
            elif model_num == 'model4':
                self.y = model4(self.X) 
            elif model_num == 'model5':
                self.y = model5(self.X) 
            elif model_num == 'model6':
                self.y = model6(self.X) 
            elif model_num == 'model7':
                self.y = model7(self.X) 
            elif model_num == 'model8':
                self.y = model8(self.X) 
            elif model_num == 'model9':
                self.y = model9(self.X)
            elif model_num == 'model10':
                self.y = model10(self.X)
            else:
                raise ValueError("Not acceptable") #✅ 원래 print였는데 TypeError가 나서..
    
    def __len__(self): #데이터 개수 반환
        return self.sample_size
    
    def __getitem__(self, index): #특정 인덱스 데이터 반환
        return self.X[index], self.y[index]
    
    
# Load data set using assume csv

class MyDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data.iloc[idx]
        x = torch.tensor(sample[:-1].values, dtype=torch.float32)
        y = torch.tensor(sample[-1], dtype=torch.float32).unsqueeze(0)
        return x, y