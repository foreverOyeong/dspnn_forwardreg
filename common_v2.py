import torch
from measure import *
import torch.nn as nn


def l2_loss(odict1, odict2):
    """
    Compute the L2 loss between two OrderedDicts.

    Args:
        odict1 (OrderedDict): The first OrderedDict.
        odict2 (OrderedDict): The second OrderedDict.

    Returns:
        The L2 loss between the two OrderedDicts as a PyTorch tensor.
    """
    
    # check if one of the values is None, and return the other object if true (for first iterations)
    if None in [odict1, odict2]:
        return 0.0
    
    assert len(odict1) == len(odict2), "The two OrderedDicts must have the same length."
    assert list(odict1.keys()) == list(odict2.keys()), "The two OrderedDicts must have the same keys."

    
    squared_sum = 0.0
    # compute difference of parameter using key values 
    for key in odict1.keys():
        mat1 = odict1[key]
        mat2 = odict2[key]
        assert mat1.shape == mat2.shape, f"The matrices for key {key} must have the same shape."
        mat_diff = mat1 - mat2
        squared_diff = torch.sum(mat_diff**2)
        squared_sum += squared_diff
        
    return squared_sum.item()

# group Lasso update using softtheresholding operator
# in this case group lasso update using rows
def GroupLasso_update(X, lam1, lr):
    target = X
        
    m = torch.nn.Threshold(0.0, 0.0)
        
    for i in range(target.size()[0]):
        l2_norm = torch.norm(target[i,:], p =2)
        input_val = 1 -(lr * lam1) / l2_norm
        output_val = m(input_val)
        target[i,:] = output_val * target[i,:]
        
    return target

# group Lasso update using softtheresholding operator
# in this case group lasso update using columns

def GroupLasso_update_p(X, lam1, lr):
    target = X.copy()
        
    device = X.device
    m = torch.nn.Threshold(0.0, 0.0).to(device)
        
    for i in range(target.size()[1]):
        l2_norm = torch.norm(target[:,i], p =2)
        input_val = 1 -(lr * lam1) / l2_norm
        input_val_tensor = torch.tensor(input_val, device=device)
        output_val = m(input_val_tensor)
        target[:,i] = output_val * target[:,i]
        
    return target

def adj_GroupLasso_update_p(X, lam1, lr, init_val):
    target = X.clone()  # 안전하게 복사해서 사용
        
    m = torch.nn.Threshold(0.0, 0.0)
    device = target.device  # 현재 device 가져오기

    for i in range(target.size()[1]):
        dr_lambda = init_val[i].to(device)**2
        l2_norm = torch.norm(target[:,i], p =2)
        
        input_val = l2_norm -(lr * lam1) / dr_lambda
        input_val_tensor = torch.tensor(input_val, device=device)  # GPU에 올려서 tensor로 변환

        output_val = m(input_val_tensor)
        if l2_norm.item() == 0:
            target[:,i] = output_val * target[:,i]
        else:
            target[:,i] = output_val * (target[:,i] / l2_norm)
        
    return target

# calculate 
def p_adj_pen(lam1, parameter, init_val):
    device = parameter.device
    norm = torch.tensor(
        [(1 / init_val[i].to(device)**2) * torch.norm(parameter[:, i]) for i in range(parameter.size(1))],
        device=device
    )
    pen_value = lam1 * norm
    return torch.sum(pen_value)

def ortho_penalty(w1, sig ,lam0):
    norm = 0.0
    mul1 = torch.mm(w1, sig)
    mul2 = torch.mm(mul1, w1.T)
    differ = mul2 - torch.eye(w1.shape[0], device=w1.device)
    f_norm = torch.norm(differ, p='fro')**2
    norm += lam0 * f_norm
    return norm

def pro_penalty(w1, lam0):
    device = w1.device
    norm = 0.0
    mul = torch.mm(w1, w1.T)
    differ = mul - torch.eye(w1.shape[0], device=device)
    f_norm = torch.norm(differ, p='fro')**2
    norm += lam0 * f_norm
    return norm

def none_or_path(value):
    if value is None:
        return None
    return str(value)


def sort_by_indices(tensor, indices):
    # 인덱스를 기준으로 정렬
    sorted_tensor = torch.index_select(tensor, 0, indices.sort()[1])

    return sorted_tensor


def adj_pen(lam1, parameter):
    device = parameter.device
    norm = torch.tensor(
        [torch.norm(parameter[i, :]) for i in range(parameter.size(0))],
        device=device
    )
    pen_value = lam1 * norm
    return torch.sum(pen_value)



class EarlyStopping:
    def __init__(self, patience=5, delta=0, path='checkpoint.pt'):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(val_loss, model)

    def save_checkpoint(self, val_loss, model):
        torch.save(model.state_dict(), self.path)

    def load_checkpoint(self, model):
        model.load_state_dict(torch.load(self.path))
        
        
def indicator(x):
    return torch.where(x > 0, torch.tensor(1., device=x.device), torch.tensor(0., device=x.device))
