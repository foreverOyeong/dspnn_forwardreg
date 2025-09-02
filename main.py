import torch
import torch.nn as nn
from common import *

class ray_SDR_net(nn.Module):
    def __init__(self, input_dim, h1_dim, h2_dim):
        
        """
        Args:
          input_dim (int): The number of nodes in input layer
          h1_dim (int): The number of nodes in first layer
          h2_dim (int): The number of nodes in first layer 
        
        Returns:
          This is class for defining neural net structure so there is no return. 
        """
        
        super(ray_SDR_net, self).__init__() 
        self.input_dim = input_dim
        self.hidden_dim1 = h1_dim
        self.hidden_dim2 = h2_dim
        
        # in this case solve regression problem
        
        self.layer1 = nn.Linear(self.input_dim, self.hidden_dim1)
        self.layer2 = nn.Linear(self.hidden_dim1, self.hidden_dim2)
        self.layer3 = nn.Linear(self.hidden_dim2, int(self.hidden_dim2/2))
        self.layer4 = nn.Linear(int(self.hidden_dim2/2), 1)

    def forward(self, X):
        
        out_h1 = torch.tanh(self.layer1(X))
        out_h2 = torch.relu(self.layer2(out_h1))
        out_h3 = torch.tanh(self.layer3(out_h2))
        final_out = self.layer4(out_h3)
        
        return final_out
    
    def custom_weight_init(self, weight_dict = None, seed = None):
        """
        Initialize neural net specified parameters
        
        Args:
          weight_dict (Dict): if key of dict matchs the name of parameter, then Initialization using custom value 
          for exmple, {'layer1.weight': A} then, Initialize first layer parameter using A (shuld be same shape)
          
          seed (int): seed value to control randomness in xaiver 
    
        """

        if seed is not None:
            torch.manual_seed(seed)
            
        for name, param in self.named_parameters():
            # using custom weight init
            if 'weight' in name:
                if name in weight_dict: #사용자 정의 값 (weight_dict)이 있으면 그 값으로 초기화
                    param.data = weight_dict[name].data
            elif 'bias' in name:
                torch.nn.init.zeros_(param) #bias는 0으로 초기화
            else :
                # 그 외 weight 초기화 : Use random initialization method using xaiver
                torch.nn.init.xavier_normal_(param)