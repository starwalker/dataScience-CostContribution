import pickle
import xgboost as xgb
import gc
import pandas as pd
import numpy as np
from TextMiningMachine.splitting import TrainTestDateSplitter
from TextMiningMachine.xgboost_optimizer import XgboostOptimizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

gc.collect()

## total_cost line item on har for cost ( mabe Total Charges - Total Cost)
## contribution margin total amount of made, may not be fully populated, probably the best measure
## Total Direct Cost ignore for now, meaning unknown at this time ( something about things linked to actual patient care)

# set target col
target_col = 'ContributionMargin'
# load raw data
data = pd.read_pickle('data/raw_data_MSDRG.p')
data = data[np.isfinite(data[target_col])]
data = data.reset_index()
# load transform
with open('models/text_cat_transformer.p', 'rb') as f:
    trans = pickle.load(f)

# transform data into features
features = trans.transform(data)
import random
from scipy import sparse
random.seed(2018)
features = sparse.csr_matrix(features)
holdout_prop = .1
holdout_inds = random.sample(range(features.shape[0]),int(features.shape[0]*holdout_prop))
train_inds =[i for i in range(features.shape[0]) if i not in holdout_inds]
features_train = features[train_inds,:]


# split the data
X_train, X_test, y_train, y_test = train_test_split(features_train, data.loc[train_inds,target_col], test_size=.2, random_state=42)
X_holdout = features[holdout_inds,:]
y_holdout = data.loc[holdout_inds,target_col]


# format the training and test sets
train = xgb.DMatrix(X_train, label=y_train, feature_names=trans.feature_names_clean)
test = xgb.DMatrix(X_test, label=y_test, feature_names=trans.feature_names_clean)
holdout = xgb.DMatrix(X_holdout, label=y_holdout, feature_names=trans.feature_names_clean)
#w Build XGboost models
x = XgboostOptimizer()

## Perform a iterative random grid search, where each iteration samples
## values for the parameters between the LHS and RHS specified
# rand_range = {'eta': (.05,.3),
# 			  'min_child_weight':(1,35),
#               'max_depth': (1,12),
#               'gamma': (0, 5)}
x.set_random_param_range({'min_child_weight':(5,250)})
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 250,
                 'max_over_fit':.2,
                 'max_minutes_total':30,
                 'num_rand_samples': 150,
                 'early_stopping_rounds': 4})

#call random search algorithm
x.fit_random_search(dtrain = train, evals=[(train, 'Train'), (test, "Test")])
best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best



x.set_initial_xgb_params(best_params)


x.update_params({'num_boost_rounds': 250,
                 'build_past': 4,
                 'max_over_fit': .2,
                 'eta': np.arange(0.01, .4, .01),
                 'min_child_weight': range(10, 200, 10),
                 'max_minutes': 60,
                 'lambda': np.arange(1, 0, -.01),
                 'alpha': np.arange(0, 1, .01),
                 'early_stopping_rounds': 4
                 })

x.fit_seq_search(train, evals=[(train, 'Train'), (test, "Test")])
print('base : ', x.base_score)
print('best : ', x.best_score)
print('r2 of test set: ', r2_score(y_test, x.best_model.predict(test)))
print('r2 of holdout set: ',r2_score(y_holdout,x.best_model.predict(holdout)))
print('num models built : ', x.n_models_tried)
# extract the best model
model = x.best_model



# save the optimal params
file = 'models/optimal_contrib_params.p'
pickle.dump(x.xgb_params_best, open(file, 'wb'))


# save the best model
model_file_name = 'models/cont_mar_xgb.model'
model.save_model(model_file_name)



