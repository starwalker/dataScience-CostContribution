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
#from scipy.stats import boxcox

gc.collect()

# set target col
target_col = 'CMI'


# load raw data
data = pd.read_pickle('data/raw_data.p')
data = data[np.isfinite(data[target_col])]
data = data.reset_index()
#bc_data = boxcox(data[target_col],alpha=.98)
#data[target_col] = bc_data[0]
# visualize the target data
#import matplotlib.pyplot as plt
#import numpy as np
#plt.hist(data[target_col])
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
x.update_params({'num_boost_rounds': 500,
                 'objective':'reg:linear',
                 #'maximize':False,
                 'max_over_fit':.05,
                 'max_minutes_total':200,
                 'num_rand_samples': 20,
                 'early_stopping_rounds': 2})
#x.set_random_param_range({'tweedie_variance_power':(1,2)})
#x.overfit_metric='tweedie-nloglik'
#call random search algorithm
x.fit_random_search(dtrain = train, evals=[(train, 'Train'), (test, "Test")])

best_rand_score = x.best_score
#Extract the best parameters from the random search and set best params
# as starting values for the sequential search method
best_params = x.xgb_params_best


x.update_params({'num_boost_rounds': 500,
                 'objective':'reg:linear',
                 'max_over_fit':.06,
                 'build_past': 1,
                 'eta': np.arange(0.01, .4, .01),
                 'min_child_weight': range(0, 1000, 25),
                 'max_depth': range(4, 15, 1),
                 'max_minutes': 200,
                 'lambda': np.arange(1, 0, -.01),
                 'alpha': np.arange(0, 1, .01)
                 })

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
importance_frame = importance_frame.tail(1000)
#importance_frame.plot(x ='Feature', y='Importance' ,kind='barh',legend=False )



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
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 500,
                 'objective':'reg:linear',
                 #'maximize':False,
                 'max_over_fit':.05,
                 'max_minutes_total':200,
                 'num_rand_samples': 20,
                 'early_stopping_rounds': 2})

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(10,200)})

#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])

best_rand_score = x.best_score
model = x.best_model


importances = model.get_score(importance_type='gain')
importance_frame = pd.DataFrame({'Importance': list(importances.values()), 'Feature': list(importances.keys())})
importance_frame.sort_values(by = 'Importance', inplace=True)
importance_frame = importance_frame.tail(250)
#importance_frame.plot(x ='Feature', y='Importance' ,kind='barh',legend=False )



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
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 500,
                 'objective':'reg:linear',
                 #'maximize':False,
                 'max_over_fit':.05,
                 'max_minutes_total':200,
                 'num_rand_samples': 20,
                 'early_stopping_rounds': 2})

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(10,200)})

#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])
model = x.best_model


importances = model.get_score(importance_type='gain')
importance_frame = pd.DataFrame({'Importance': list(importances.values()), 'Feature': list(importances.keys())})
importance_frame.sort_values(by = 'Importance', inplace=True)
importance_frame = importance_frame.tail(100)
#importance_frame.plot(x ='Feature', y='Importance' ,kind='barh',legend=False )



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
# update features related to random search algorithm
x.update_params({'num_boost_rounds': 500,
                 'objective':'reg:linear',
                 #'maximize':False,
                 'max_over_fit':.05,
                 'max_minutes_total':200,
                 'num_rand_samples': 20,
                 'early_stopping_rounds': 2})

x.set_random_param_range({'max_depth':(1,10),
                          'min_child_weight':(10,200)})

#call random search algorithm
x.fit_random_search(dtrain = train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])


best_rand_score = x.best_score
x.fit_seq_search(train_recurr, evals=[(train_recurr, 'Train'), (test_recurr, "Test")])
print('base : ', x.base_score)
print('best : ', x.best_score)
print('r2 of test set: ', r2_score(y_test, x.best_model.predict(test_recurr)))
print('num models built : ', x.n_models_tried)

model = x.best_model

# save the optimal params
file = 'models/optimal_CMI_params.p'
pickle.dump(x.xgb_params_best, open(file, 'wb'))

# save the best model
file = 'models/LogCMI_model.p'
pickle.dump(model, open(file, 'wb'))




## random calculations to understand model
test_preds = model.predict(test)
test_true = test.get_label()

low_inds_DRG = [data.loc[ind,'MSDRGName'] for ind in range(data.shape[0]) if data.loc[ind,target_col]<-1.5]
high_inds_DRG = [data.loc[ind,'MSDRGName'] for ind in range(data.shape[0]) if data.loc[ind,target_col]>2.5]
np.unique(low_inds_DRG)
np.unique(high_inds_DRG)

