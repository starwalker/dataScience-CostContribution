import pickle
import xgboost as xgb
import gc
import pandas as pd
import numpy as np
from TextMiningMachine.splitting import TrainTestDateSplitter
from TextMiningMachine.xgboost_optimizer import XgboostOptimizer
from TextMiningMachine.io import get_data, write_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from scipy import sparse

gc.collect()
# load raw data
raw_data = pd.read_pickle('data/raw_data.p')


#Charges Model

# set target col
target_col = 'TotalCharges'
data = raw_data[np.isfinite(raw_data[target_col])]
data=data.reset_index()

# load transform
with open('models/text_cat_transformer_charges.p', 'rb') as f:
    trans = pickle.load(f)

# transform data into features
features = trans.transform(data)

# split the data
X_train, X_test, y_train, y_test = train_test_split(features, data[target_col], test_size=.2, random_state=42)

# format the training and test sets
train = xgb.DMatrix(X_train, label=y_train, feature_names=trans.feature_names_clean)
test = xgb.DMatrix(X_test, label=y_test, feature_names=trans.feature_names_clean)

#w Build XGboost models
x = XgboostOptimizer()

# update features related to random search algorithm
x.update_params({'num_boost_rounds': 250,
                 'max_over_fit':.03,
                 'max_minutes_total':30,
                 'num_rand_samples': 60,
                 'early_stopping_rounds': 4})

#call random search algorithm
x.fit_random_search(dtrain = train, evals=[(train, 'Train'), (test, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best


print('base : ', x.base_score)
print('best : ', x.best_score)
print('r2 of test set: ', r2_score(y_test, x.best_model.predict(test)))
#print('r2 of holdout set: ',r2_score(y_holdout,x.best_model.predict(holdout)))
print('num models built : ', x.n_models_tried)
# extract the best model
model = x.best_model



importances = model.get_score(importance_type='gain')
importance_frame = pd.DataFrame({'Importance': list(importances.values()), 'Feature': list(importances.keys())})
importance_frame.sort_values(by = 'Importance', inplace=True)
importance_frame = importance_frame.tail(100)


recurr_feat_names = importance_frame['Feature'].values
recurr_feat_inds = [trans.feature_names_clean.index(feat) for feat in importance_frame['Feature']]

#X_holdout_recurr = sparse.csc_matrix(X_holdout)
X_test_recurr = sparse.csc_matrix(X_test)
X_train_recurr = sparse.csc_matrix(X_train)

#X_holdout_recurr = X_holdout_recurr[:,recurr_feat_inds]
X_test_recurr = X_test_recurr[:,recurr_feat_inds]
X_train_recurr = X_train_recurr[:,recurr_feat_inds]


# format the training and test sets
train_recurr = xgb.DMatrix(X_train_recurr, label=y_train, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])
test_recurr = xgb.DMatrix(X_test_recurr, label=y_test, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])
#holdout_recurr = xgb.DMatrix(X_holdout_recurr, label=y_holdout, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])

x= XgboostOptimizer()
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 250,
                 'max_over_fit':.035,
                 'max_minutes_total':60,
                 'num_rand_samples': 75,
                 'early_stopping_rounds': 4})

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(5,200)})

#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best
x.set_initial_xgb_params(best_params)


x.update_params({'num_boost_rounds': 250,
                 'build_past': 2,
                 'max_over_fit': .035,
                 'eta': np.arange(0.01, .4, .01),
                 'min_child_weight': range(10, 1000, 20),
                 'max_depth': range(3, 20, 1),
                 'max_minutes': 30,
                 'lambda': np.arange(1, 0, -.01),
                 'alpha': np.arange(0, 1, .01)
                 })

x.fit_seq_search(train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])
print('base : ', x.base_score)
print('best : ', x.best_score)
print('r2 of test set: ', r2_score(y_test, x.best_model.predict(test_recurr)))
#print('r2 of holdout set: ',r2_score(y_holdout,x.best_model.predict(holdout_recurr)))
print('num models built : ', x.n_models_tried)

model = x.best_model

# save the optimal params
file = 'models/optimal_charges_params.p'
pickle.dump(x.xgb_params_best, open(file, 'wb'))

# save the best model
file = 'models/charges_model.p'
pickle.dump(model, open(file, 'wb'))



data=None
features=None
gc.collect()



#### CMI Model

# set target col
target_col = 'CMI'
data = raw_data[np.isfinite(raw_data[target_col])]
data = data.reset_index()
data[target_col] = np.log(data[target_col])

# load transform
with open('models/text_cat_transformer_NoMSDRG.p', 'rb') as f:
    trans = pickle.load(f)

# transform data into features
features = trans.transform(data)
from scipy import sparse

# split the data
X_train, X_test, y_train, y_test = train_test_split(features, data[target_col], test_size=.25, random_state=42)

# format the training and test sets
train = xgb.DMatrix(X_train, label=y_train, feature_names=trans.feature_names_clean)
test = xgb.DMatrix(X_test, label=y_test, feature_names=trans.feature_names_clean)

# Build XGboost models
x = XgboostOptimizer()

## Perform a iterative random grid search, where each iteration samples
## values for the parameters between the LHS and RHS specified

# update features related to random search algorithm
x.update_params({'num_boost_rounds': 300,
                 'objective':'reg:linear',
                 #'maximize':False,
                 'max_over_fit':.06,
                 'max_minutes_total':30,
                 'num_rand_samples': 60,
                 'early_stopping_rounds': 2})

x.fit_random_search(dtrain = train, evals=[(train, 'Train'), (test, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best
# extract the best model
model = x.best_model


importances = model.get_score(importance_type='gain')
importance_frame = pd.DataFrame({'Importance': list(importances.values()), 'Feature': list(importances.keys())})
importance_frame.sort_values(by = 'Importance', inplace=True)
importance_frame = importance_frame.tail(100)


recurr_feat_names = importance_frame['Feature'].values
recurr_feat_inds = [trans.feature_names_clean.index(feat) for feat in importance_frame['Feature']]

#X_holdout_recurr = sparse.csc_matrix(X_holdout)
X_test_recurr = sparse.csc_matrix(X_test)
X_train_recurr = sparse.csc_matrix(X_train)

#X_holdout_recurr = X_holdout_recurr[:,recurr_feat_inds]
X_test_recurr = X_test_recurr[:,recurr_feat_inds]
X_train_recurr = X_train_recurr[:,recurr_feat_inds]


# format the training and test sets
train_recurr = xgb.DMatrix(X_train_recurr, label=y_train, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])
test_recurr = xgb.DMatrix(X_test_recurr, label=y_test, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])
#holdout_recurr = xgb.DMatrix(X_holdout_recurr, label=y_holdout, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])

x= XgboostOptimizer()
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 300,
                 'objective':'reg:linear',
                 'max_over_fit':.06,
                 'max_minutes_total':60,
                 'num_rand_samples': 75,
                 'early_stopping_rounds': 2})


#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best
x.set_initial_xgb_params(best_params)


x.update_params({'num_boost_rounds': 300,
                 'build_past': 2,
                 'max_over_fit': .06,
                 'eta': np.arange(0.01, .4, .01),
                 'min_child_weight': range(10, 1000, 20),
                 'max_depth': range(3, 20, 1),
                 'max_minutes': 30,
                 'lambda': np.arange(1, 0, -.01),
                 'alpha': np.arange(0, 1, .01)
                 })

x.fit_seq_search(train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])
print('base : ', x.base_score)
print('best : ', x.best_score)
print('r2 of test set: ', r2_score(y_test, x.best_model.predict(test_recurr)))
#print('r2 of holdout set: ',r2_score(y_holdout,x.best_model.predict(holdout_recurr)))
print('num models built : ', x.n_models_tried)

model = x.best_model

# save the optimal params
file = 'models/optimal_CMI_params.p'
pickle.dump(x.xgb_params_best, open(file, 'wb'))

# save the best model
file = 'models/LogCMI_model.p'
pickle.dump(model, open(file, 'wb'))



data=None
features=None
gc.collect()


### LOG LOS Model

# set target col
target_col = 'LOSIndex'

# load transform
with open('models/text_cat_transformer_withMSDRG.p', 'rb') as f:
    trans = pickle.load(f)


# load raw data

data = raw_data[np.isfinite(raw_data['UHCLOSExpected'])]
data[target_col] = np.log(data['UHCLOSActual']/data['UHCLOSExpected'])
data = data.reset_index()
# transform data into features
features = trans.transform(data)
# split the data
X_train, X_test, y_train, y_test = train_test_split(features, data[target_col], test_size=.25, random_state=42)


# format the training and test sets
train = xgb.DMatrix(X_train, label=y_train, feature_names=trans.feature_names_clean)
test = xgb.DMatrix(X_test, label=y_test, feature_names=trans.feature_names_clean)

#w Build XGboost models
x = XgboostOptimizer()

## Perform a iterative random grid search, where each iteration samples
## values for the parameters between the LHS and RHS specified

# update features related to random search algorithm
x.update_params({'num_boost_rounds': 300,
                 'max_over_fit':.06,
                 'max_minutes_total':40,
                 'num_rand_samples': 70,
                 'early_stopping_rounds': 3})


x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(10,250)})
#call random search algorithm
x.fit_random_search(dtrain = train, evals=[(train, 'Train'), (test, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best

# extract the best model
model = x.best_model

importances = model.get_score(importance_type='gain')
importance_frame = pd.DataFrame({'Importance': list(importances.values()), 'Feature': list(importances.keys())})
importance_frame.sort_values(by = 'Importance', inplace=True)
importance_frame = importance_frame.tail(100)


recurr_feat_names = importance_frame['Feature'].values
recurr_feat_inds = [trans.feature_names_clean.index(feat) for feat in importance_frame['Feature']]

X_test_recurr = sparse.csc_matrix(X_test)
X_train_recurr = sparse.csc_matrix(X_train)

X_test_recurr = X_test_recurr[:,recurr_feat_inds]
X_train_recurr = X_train_recurr[:,recurr_feat_inds]


# format the training and test sets
train_recurr = xgb.DMatrix(X_train_recurr, label=y_train, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])
test_recurr = xgb.DMatrix(X_test_recurr, label=y_test, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])



x= XgboostOptimizer()
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 500,
                 'max_over_fit':.07,
                 'max_minutes_total':60,
                 'num_rand_samples': 75,
                 'early_stopping_rounds':3 })

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(10,500)})

#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best
x.set_initial_xgb_params(best_params)


x.update_params({'num_boost_rounds': 500,
                 'build_past': 2,
                 'max_over_fit': .07,
                 'eta': np.arange(0.01, .4, .01),
                 'min_child_weight': range(10, 500, 20),
                 'max_minutes': 30,
                 'lambda': np.arange(1, 0, -.01),
                 'alpha': np.arange(0, 1, .01)
                 })

x.fit_seq_search(train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])
print('base : ', x.base_score)
print('best : ', x.best_score)
print('r2 of test set: ', r2_score(y_test, x.best_model.predict(test_recurr)))
print('num models built : ', x.n_models_tried)

model = x.best_model

# save the optimal params
file = 'models/optimal_LogLos_params.p'
pickle.dump(x.xgb_params_best, open(file, 'wb'))

# save the best model
file = 'models/LogLos_model.p'
pickle.dump(model, open(file, 'wb'))




data=None
features=None
gc.collect()




# set target col
target_col = 'ReadmissionFlag'

# load raw data
data = raw_data[np.isfinite(raw_data[target_col])]
data = data.reset_index()

# load transform
with open('models/text_cat_transformer_withMSDRG.p', 'rb') as f:
    trans = pickle.load(f)

# transform data into features
features = trans.transform(data)
import random
from scipy import sparse
random.seed(2018)


# split the data
X_train, X_test, y_train, y_test = train_test_split(features, data[target_col], test_size=.25, random_state=42)


# format the training and test sets
train = xgb.DMatrix(X_train, label=y_train, feature_names=trans.feature_names_clean)
test = xgb.DMatrix(X_test, label=y_test, feature_names=trans.feature_names_clean)

#w Build XGboost models
x = XgboostOptimizer()

## Perform a iterative random grid search, where each iteration samples
## values for the parameters between the LHS and RHS specified

# update features related to random search algorithm
x.update_params({'num_boost_rounds': 500,
                 'max_over_fit':.06,
                 'max_minutes_total':30,
                 'num_rand_samples': 30,
                 'early_stopping_rounds': 3,
                 'objective': 'binary:logistic',
                 'eval_metric': 'auc'})

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(10,250)})

#call random search algorithm
x.fit_random_search(dtrain = train, evals=[(train, 'Train'), (test, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best

model = x.best_model


importances = model.get_score(importance_type='gain')
importance_frame = pd.DataFrame({'Importance': list(importances.values()), 'Feature': list(importances.keys())})
importance_frame.sort_values(by = 'Importance', inplace=True)
importance_frame = importance_frame.tail(100)


recurr_feat_names = importance_frame['Feature'].values
recurr_feat_inds = [trans.feature_names_clean.index(feat) for feat in importance_frame['Feature']]

X_test_recurr = sparse.csc_matrix(X_test)
X_train_recurr = sparse.csc_matrix(X_train)

X_test_recurr = X_test_recurr[:,recurr_feat_inds]
X_train_recurr = X_train_recurr[:,recurr_feat_inds]


# format the training and test sets
train_recurr = xgb.DMatrix(X_train_recurr, label=y_train, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])
test_recurr = xgb.DMatrix(X_test_recurr, label=y_test, feature_names=[trans.feature_names_clean[i] for i in recurr_feat_inds])


x= XgboostOptimizer()
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 500,
                 'max_over_fit':.06,
                 'max_minutes_total':60,
                 'num_rand_samples': 75,
                 'early_stopping_rounds': 3,
                 'eval_metric':['logloss','auc'],
                 'objective':'binary:logistic'})

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(5,400)})

#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best
x.set_initial_xgb_params(best_params)


x.update_params({'num_boost_rounds': 500,
                 'build_past': 2,
                 'max_over_fit': .06,
                 'eta': np.arange(0.01, .4, .01),
                 'min_child_weight': range(10, 400, 20),
                 'max_minutes': 30,
                 'lambda': np.arange(1, 0, -.01),
                 'alpha': np.arange(0, 1, .01)
                 })

x.fit_seq_search(train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])
print('base : ', x.base_score)
print('best : ', x.best_score)
print('num models built : ', x.n_models_tried)

model = x.best_model

# save the optimal params
file = 'models/optimal_readmission_params.p'
pickle.dump(x.xgb_params_best, open(file, 'wb'))

# save the best model
file = 'models/readmission_model.p'
pickle.dump(model, open(file, 'wb'))