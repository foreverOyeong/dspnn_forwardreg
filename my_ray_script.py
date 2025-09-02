#pip install -U "ray[default]"

# GPU 사용 가능 여부 확인
#print("GPU 사용 가능 여부:", torch.cuda.is_available())
#print("사용 중인 장치:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

import os
os.environ["R_HOME"] = "C:\Program Files\R\R-4.4.1"  
import torch
# load custom library
from data_generator import *
from sdr_models import *
from main import *
from common import *
from measure import *
from cv_model_v2 import *
from test_model_v2 import *

import json
import time

import sklearn
import ray

import time
import warnings
import numpy as np
from ray import tune, air
from ray.tune import Tuner
from ray.tune.search.basic_variant import BasicVariantGenerator

import ray
import time
import warnings
import numpy as np
from ray import tune, air
from ray.tune.search.basic_variant import BasicVariantGenerator
from ray.tune import Tuner

# 시작
start_time = time.time()

ray.shutdown()
ray.init(
    num_cpus=1,
    num_gpus=0,
    object_store_memory=100 * 1024 * 1024,
    ignore_reinit_error=True,
    include_dashboard=False
)

warnings.filterwarnings("ignore", category=UserWarning)

num_var = 20

search_space = {
    "h_dim1": int(num_var / np.log(num_var)) + 2,
    "h_dim2": num_var,
    "sample_size": 1000,
    "num_features": num_var,
    "lambda_0": tune.grid_search([1e-4]),
    "lambda_1": tune.grid_search([1e-2]),
    "lr": tune.grid_search([1e-3]),
    "epoch": tune.grid_search([1000]),
    "seed": -1,
    "model_num": "model1",
    "num_cv": 5,
    "or_pen": tune.grid_search(["orthogonal"]),
    "dim": "unknown",
    "init_method": "sir",
    'sdr_kwargs': {
        'h': 5,
        'r': 2,
        'ytype': 'continuous'
    }
}

tuner = Tuner(
    trainable=cv_train_model_v2,  # 이건 사용자 정의 함수여야 함
    param_space=search_space,
    tune_config=tune.TuneConfig(
        metric="cv_custom_loss",
        mode="min",
        search_alg=BasicVariantGenerator(),
    ),
    run_config=air.RunConfig(
        name="bn_transform",
        stop={"training_iteration": 1},
        verbose=1,
        failure_config=air.FailureConfig(fail_fast=False),
    )
)

results = tuner.fit()

best_config = results.get_best_result(metric="cv_custom_loss", mode="min").config
ray.shutdown()

end_time = time.time()
print("Execution time:", (end_time - start_time) / 60, "minutes")
print("-" * 200)
print("Best config:", best_config)
