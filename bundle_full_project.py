if __name__ == '__main__':
    import pickle
    import gc
    import pandas as pd
    import datetime
    import sklearn
    gc.collect()
    from TextMiningMachine.bundle import XGBModelBundle

    date_col = 'DischargeDate'
    # load raw data
    data = pd.read_pickle('data/raw_data.p')

    # load transform
    with open( 'models/text_cat_transformer_charges.p', 'rb') as f:
        trans_charges = pickle.load(f)
    features_charges = trans_charges.transform(data)
    trans_charges.feature_names = trans_charges.feature_names_clean

    # load transform
    with open( 'models/text_cat_transformer_NoMSDRG.p', 'rb') as f:
        trans_NoMSDRG = pickle.load(f)
    features_NoMSDRG = trans_NoMSDRG.transform(data)
    trans_NoMSDRG.feature_names = trans_NoMSDRG.feature_names_clean

    # load transform
    with open( 'models/text_cat_transformer_withMSDRG.p', 'rb') as f:
        trans_withMSDRG = pickle.load(f)
    features_withMSDRG = trans_withMSDRG.transform(data)
    trans_withMSDRG.feature_names = trans_withMSDRG.feature_names_clean




    # .
    # . This section contains the bundling procedure for the full set of ModelBundles
    # .

    # set target and date col
    target_col = 'LogAPRDRGWeight'
    # set target col
    # cut by date
    # model
    with open('models/'+target_col+'_model.p', 'rb') as f:
        model = pickle.load(f)
    mb = XGBModelBundle(target_col)
    mb.update({'trans':trans_NoMSDRG,
               'model':model,
               'date_col':date_col})
    data_transformations = ["data = data.iloc[[i for i in range(data.shape[0]) if np.isfinite(data.loc[i, 'APRDRGWeight']) and data.loc[i, 'APRDRGWeight'] >= 0],:]",
                            "data = data.reset_index(drop=True)",
                            "data[target_col] = np.log(data['APRDRGWeight'])"]
    mb.data_transformations = data_transformations
    preds = mb.generate_predictions(features_NoMSDRG)
    mb.fit_deciles(list(preds))
    model_file_name = 'models/'+target_col+'.p'
    mb.save(model_file_name)




    # set target col
    target_col = 'LogCMI'
    mb = XGBModelBundle(target_col)
    with open('models/'+target_col+'_model.p', 'rb') as f:
        model = pickle.load(f)
    mb.update({'trans':trans_NoMSDRG,
               'model':model,
               'date_col':date_col})
    data_transformations = ["data = data[np.isfinite(data['CMI'])]",
                            "data[target_col] = np.log(data['CMI'])"]
    mb.data_transformations = data_transformations
    preds = mb.generate_predictions(features_NoMSDRG)
    mb.fit_deciles(list(preds))
    model_file_name = 'models/'+target_col+'.p'
    mb.save(model_file_name)



    # set target
    target_col = 'LogLOSIndex'
    mb = XGBModelBundle(target_col)
    with open('models/'+target_col+'_model.p', 'rb') as f:
        model = pickle.load(f)
    mb.update({'trans':trans_withMSDRG,
               'model':model,
               'date_col':date_col})
    data_transformations = ["data[target_col] = np.log(data['UHCLOSActual'] / data['UHCLOSExpected'])"]
    mb.data_transformations = data_transformations
    preds = mb.generate_predictions(features_withMSDRG)
    mb.fit_deciles(list(preds))
    model_file_name = 'models/'+target_col+'.p'
    mb.save(model_file_name)


    # set target
    target_col = 'ReadmissionFlag'
    mb = XGBModelBundle(target_col)
    with open('models/'+target_col+'_model.p', 'rb') as f:
        model = pickle.load(f)
    mb.update({'trans':trans_withMSDRG,
               'model':model,
               'date_col':date_col})
    preds = mb.generate_predictions(features_withMSDRG)
    mb.fit_deciles(list(preds))
    model_file_name = 'models/'+target_col+'.p'
    mb.save(model_file_name)


    # set target and date col
    target_col = 'TotalCharges'
    mb = XGBModelBundle(target_col)
    with open('models/'+target_col+'_model.p', 'rb') as f:
        model = pickle.load(f)
    mb.update({'trans':trans_charges,
               'model':model})
    preds = mb.generate_predictions(features_charges)
    mb.fit_deciles(list(preds))
    model_file_name = 'models/'+target_col+'.p'
    mb.save(model_file_name)




# .
# . This section contains the bundling procedure for the full ModelGroupBundle
# .

    from TextMiningMachine.bundle import XGBModelGroupBundle

    model_group_name = 'MUHA_Cost_Contribution'
    mgb = XGBModelGroupBundle(model_group_name=model_group_name)
    model_filepath_list = ['models/LogAPRDRGWeight.p','models/LogCMI.p','models/LogLOSIndex.p',
                         'models/ReadmissionFlag.p','models/TotalCharges.p']
    mgb.set_models_from_filepath(model_filepath_list)
    ### write_table_key will be generated from the pull table in the future when tom adds in the functionality
    mgb.write_table_key = 'HospitalAccountID'
    mgb.set_valid_prediction_days(30)

    mgb.save(model_group_name+'_bundle.p')



    import os
    import pickle
    mgb = pickle.load(open(os.getcwd() + '\\MUHA_Cost_Contribution_bundle.p', 'rb'))
    models_to_build = 'all'
    ## Here is the call to generate all of the model markdowns. Refer to the function itself to see other paramaeter options
    import os
    mgb.generate_model_markdowns(project_path=os.getcwd(),model_list=models_to_build)




    import random
    import numpy as np
    cutoff = .5
    y_train = np.array([random.randint(0, 1) for i in range(1000)])
    y_test = np.array([random.randint(0,1) for i in range(200)])
    preds_train = np.array([random.uniform(0, 1) for i in range(1000)])
    preds_test_test = np.array([random.uniform(0, 1) for i in range(200)])



