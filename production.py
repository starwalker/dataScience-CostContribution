if __name__ == '__main__':
    from TextMiningMachine.io import get_data, write_data, drop_table
    from TextMiningMachine.feature_contribution import contrib_context
    from TextMiningMachine.utils import generate_column_from_search
    from scipy import sparse
    import pandas as pd
    import pickle
    import xgboost as xgb
    import numpy as np
    import time
    import datetime
    import os
    import gc

    # system_path = 'C:\\Users\\bidev221\\PycharmProjects\\outpatient_monthly_risk\\'
    system_path = 'C:/PyProjects/MUHA_Cost_Contribution/'
    dsn = 'statmods'
    key = 'HospitalAccountID'
    source_sql = '[dbo].[HospitalAccountPipeline]'
    transform_path = 'models/text_cat_transformer_'
    date_col = 'DischargeDate'
    completed_obs_col = 'UHC_MSDRGWeight'  # colname that determines if the observations are complete enough to predict
    target_cols = ['LogAPRDRGWeight', 'LogCMI', 'TotalCharges', 'LOSIndex', 'ReadmissionFlag']
    model_list = ['LogAPRDRGWeight_model.p', 'LogCMI_model.p', 'charges_model.p', 'LogLos_model.p', 'readmission_model.p']
    # trans_name_extensions is used to call upon the correct transformer for each of the models
    trans_name_extension = ['NoMSDRG.p', 'NoMSDRG.p', 'charges.p', 'withMSDRG.p', 'withMSDRG.p']
    is_logged = [True, True, False, True, False]
    rewrite_full = False
    num_top_feats = 5


    # Query Data (takes about 2 hrs )
    data = get_data(dsn, source_sql)
    # load raw data
    #data = pd.read_pickle('data/raw_data.p')
    keep_inds = [i for i in range(data.shape[0]) if
                 data.loc[i, 'MSDRG'] != 'UNKNOWN' and np.isfinite(data.loc[i, 'APRDRGWeight']) and data.loc[i, 'APRDRGWeight'] >= 0]
    data = data.iloc[keep_inds, :]
    data = data.reset_index()
    write_table_preds = 'MUHA_All_Predictions'

    output_column_names = ['HospitalAccountID', 'PatientMRN', date_col]

    #model_rewrite_list is a list of booleans specifying which models need shaps fully rewritten

    for model_num in range(len(model_list)):
        model_name = model_list[model_num]
        target_col = target_cols[model_num]
        write_table = 'MUHA_'+target_col+'_SHAP'
        filename = system_path+'models/' + model_name
        try:
            server_model_update_time= get_data(dsn,"SELECT TOP 1 model_build_time FROM [StatisticalModels].[dbo].["+write_table+"]")
            server_model_update_time = int(datetime.datetime.strptime(server_model_update_time.iloc[0,0], "%a %b %d %H:%M:%S %Y").timestamp())
            try:
                local_model_update_time = int(os.path.getmtime(filename))
                if local_model_update_time != server_model_update_time:
                    print(model_name,' has been updated on local machine')
                    need_keys = list(set(data[key]))
                    rewrite_full = True
                else:
                    continue
            except:
                print('The file ' + filename + ' is missing, please make sure the model is here or either change the model name')
                break

        except:
            server_model_update_time=1
            print('[StatisticalModels].[dbo].['+write_table+'] is unavailable, writing the full dataset')
            rewrite_full = True

    if not rewrite_full:
        try:
            keys_in_db = get_data('statmods', 'SELECT ' + key + ' FROM [StatisticalModels].[dbo].[' + write_table + ']')
            # subset the data to only the new keys
            keys_in_db = set(keys_in_db[key].values)
            need_keys = list(set(data[key]) - set(keys_in_db[key].values))
        except:
            print('No previous predictions found in :', write_table, ' writing full table.')
            need_keys = list(set(data[key]))
    else:
        print('Rewriting full predictions/shap tables')
        need_keys = list(set(data[key]))


    if len(need_keys) > 0:
        # create dataframe(to_predict) that contains only rows that need to predict on and add in the necessary columns
        to_predict = data.loc[data[key].isin(need_keys), :]

        ## feature engineering section
        to_predict['LOSIndex'] = np.log(to_predict['UHCLOSActual'] / to_predict['UHCLOSExpected'])
        to_predict['LogCMI'] = np.log(to_predict['CMI'])
        to_predict['LogAPRDRGWeight'] = np.log(to_predict['APRDRGWeight'])
        to_predict['ACOPatientFlag'] = [1 if to_predict.loc[i, 'ACOPatientPopulation'] == 'ACO Medicare Current Roster' else 0 for i
                                  in range(to_predict.shape[0])]
        to_predict['NewbornFlag'] = generate_column_from_search(
            columns=to_predict[['PatientClass', 'PrimaryDiagnosis', 'PrimaryProcedure',
                          'ServiceCodePlusDescriptionList', 'ServiceCodeCategoryList']],
            phrases=['normal newborn', 'false labor'])
        to_predict['PregnancyFlag'] = generate_column_from_search(
            columns=to_predict[['PatientClass', 'PrimaryDiagnosis', 'PrimaryProcedure',
                          'ServiceCodePlusDescriptionList', 'ServiceCodeCategoryList']],
            phrases=['newborn', 'labor', 'pregnant', 'pregnancy', 'delivery'])
        to_predict['TransplantFlag'] = generate_column_from_search(
            columns=to_predict[['PatientClass', 'PrimaryDiagnosis', 'PrimaryProcedure',
                          'ServiceCodePlusDescriptionList', 'ServiceCodeCategoryList']],
            phrases='transplant')
        preds_output = to_predict[['HospitalAccountID', 'PatientMRN', date_col]].values
        # only run predictions if a model has been updated or if there are new patients to be scored
        for model_num in range(len(model_list)):
            model_name = model_list[model_num]
            target_col = target_cols[model_num]
            write_table_shap = 'MUHA_' + target_col + '_SHAP'
            filename = system_path + 'models/' + model_name
            # load transform
            with open(system_path + transform_path + trans_name_extension[model_num], 'rb') as f:
                trans = pickle.load(f)

            with open(filename, 'rb') as f:
                model = pickle.load(f)
            # subset the dataframe to be only the columns that need to be predicted on and transform it
            features = trans.transform(to_predict)
            # extract the 100 features(in order) that were used to generate the model and subset
            feature_inds = []
            for mod_feat in model.feature_names:
                feature_inds.extend(np.where([1 if trans.feature_names_clean[i] == mod_feat else 0 for i in
                                              range(len(trans.feature_names_clean))])[0])
            features = sparse.csc_matrix(features)
            features = features[:, feature_inds]

            preds = model.predict(xgb.DMatrix(features, feature_names=model.feature_names))
            shaps = model.predict(xgb.DMatrix(features, feature_names=model.feature_names), pred_contribs=True)
            shap_list = contrib_context(shaps, feature_names=model.feature_names, n=num_top_feats, features=features)

            if is_logged[model_num]:
                preds_output = np.concatenate(
                    (preds_output, np.exp(to_predict[target_col].values[:, None]), np.exp(preds[:, None])), axis=1)
            else:
                preds_output = np.concatenate((preds_output, to_predict[target_col].values[:, None], preds[:, None]),
                                              axis=1)
            output_column_names.extend([target_col, target_col + '_Preds'])


            shap_output = to_predict[['HospitalAccountID', 'PatientMRN', date_col]].values
            #exponentiate if the column has been log transformed
            if is_logged[model_num]:
                shap_output = np.concatenate((shap_output,np.exp(to_predict[target_col].values[:,None]), np.exp(preds[:, None])), axis=1)
            else:
                shap_output = np.concatenate((shap_output, to_predict[target_col].values[:, None], preds[:, None]), axis=1)

            shap_output = np.concatenate((shap_output, np.array(shap_list), shaps), axis=1)
            shap_output = pd.DataFrame(shap_output)
            shap_output.columns = ['HospitalAccountID', 'PatientMRN', date_col, target_col, target_col + '_Preds']\
                                  +['TopFeature'+str(i+1) for i in range(num_top_feats)] + model.feature_names + ['bias']
            shap_output['model_build_time'] = time.ctime(local_model_update_time)
            shap_output[date_col] = [str(d) for d in to_predict[date_col]]
            shap_output.columns = [shap_output.columns[i].replace('.', '_') for i in range(len(shap_output.columns))]

            if rewrite_full:
                print('rewrite_full was required. Droping table and rewriting with all predictions')
            # Write the predictions to the output table
            write_data('statmods', write_table_shap, shap_output, drop=rewrite_full)
            gc.collect()


        preds_output = pd.DataFrame(preds_output)
        preds_output.columns = output_column_names
        preds_output[date_col] = [str(d) for d in to_predict[date_col]]
        preds_output.columns = [preds_output.columns[i].replace('.', '_') for i in range(len(preds_output.columns))]
        # Write the predictions to the output table
        write_data('statmods', write_table_preds, preds_output, drop=rewrite_full)  # (1-rewrite_full))
        gc.collect()
