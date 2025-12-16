if __name__ == '__main__':

    from TextMiningMachine.io import get_data
    from TextMiningMachine.feature_extraction import DataSetBuilder
    from TextMiningMachine.utils import generate_column_from_search
    import pandas as pd
    import pickle
    import xgboost as xgb
    from nltk.corpus import stopwords
    import numpy as np


    # Query Data (takes about 2 hrs )
    sql = '[dbo].[HospitalAccountPipeline]'
    data = get_data('statmods', sql)

    import time
    tic = time.time()
    data['ACOPatientFlag'] = [1 if data.loc[i,'ACOPatientPopulation'] =='ACO Medicare Current Roster' else 0 for i in range(data.shape[0])]
    # two newborn msdrg vals ['MS780 - FALSE LABOR', 'MS795 - NORMAL NEWBORN']
    data['NewbornFlag'] = generate_column_from_search(columns=data[['PatientClass','PrimaryDiagnosis','PrimaryProcedure',
                                                            'ServiceCodePlusDescriptionList','ServiceCodeCategoryList']],
                                                      phrases=['normal newborn','false labor'])
    data['PregnancyFlag']= generate_column_from_search(columns=data[['PatientClass','PrimaryDiagnosis','PrimaryProcedure',
                                                            'ServiceCodePlusDescriptionList','ServiceCodeCategoryList']],
                                                      phrases=['newborn','labor','pregnant','pregnancy','delivery'])
    data['TransplantFlag'] = generate_column_from_search(columns=data[['PatientClass','PrimaryDiagnosis','PrimaryProcedure',
                                                            'ServiceCodePlusDescriptionList','ServiceCodeCategoryList']],
                                                      phrases='transplant')
    print('Time it took to generate the flag columns: ' + str(time.time()-tic))

    # save the raw_data
    file = 'data/raw_data.p'
    pickle.dump(data, open(file, 'wb'))


    #data.to_csv('data/raw_data.csv')
    ################################

    # load the pickled data
    #data = pd.read_pickle('data/raw_data.p')

    # set up the parameters
    col_dict = {'cat_cols': ['PatientMarketingRegion','PatientSex','AccountBaseClass','PatientClass','AdmissionType','ICCEName',
                             'PayorFinancialClass','AdmittingDepartmentSpecialty','DischargingDepartmentSpecialty',
                             'Sg2CAREFamily'],
                'text_cols': ['ORProcedureList','DiagnosisList','PBDepartmentSpecialty','ServiceCodeCategoryList','PerformingProviderSpecialtyList',
                              'ServiceCodePlusDescriptionList'],
                'zero_imputer_cols':['AdmittingICUFlag','DischargingICUFlag','LOS','CalculatedLOSMinutes','PossibleTimelyDischargeFlag','TimelyDischargeBy1PMFlag',
                                     'Surgeries','NORACaseCount','PreopVisitCount','AddOnCaseCount','CanceledCaseCount','MinutesAdjacentCaseRoomTurnOver',
                                     'MinutesAnesthesiaStartToAnesthesiaStop','MinutesCaseScheduled','MinutesProcedureStartToComplete','PatientAgeAtService',
                                     'MinutesInRoomToProcedureStart','TimeInObservation','AdmitToDepartLag','ArrivalToAttendLag','DischargeToDepartLag',
                                     'ArrivalToRoomLag','AdmitToBedRequestLag','BedRequestToAssignedLag','TriageStartToEndLag','UnderObservation',
                                     'BehavioralHealth','CTOrdered','MRIOrdered','WorkRVUs','PBServiceCount','ACOPatientFlag',
                                     'CompletedCaseCount','PerioperativeCaseCount','SurgicalCaseCount','TotalRVUs','NewbornFlag','TransplantFlag','PregnancyFlag']}


    # Learn the preProcessing
    stops = stopwords.words('english')+['stage', 'unspecified', 'hold', 'call', 'defined', 'secondary', 'welcome',
                                        'mention', 'hospital','delivery' ]
    trans = DataSetBuilder(col_dict=col_dict)
    trans.params['cat_cols']['min_freq'] = .003
    trans.update_params({'text_cols': {'max_features': 800, 'min_freq': 0.001, 'ngram_range': (2, 3), 'stop_words': stops},
                         'cat_cols': {'min_freq': .003}})
    trans.fit(data)

    # save the transform
    file = 'models/text_cat_transformer_NoMSDRG.p'
    pickle.dump(trans, open(file, 'wb'))




    # save the training data
    features = xgb.DMatrix(trans.transform(data), feature_names=trans.feature_names)
    xgb.DMatrix.save_binary(features, 'data/xgb.features.data')

    import time
    from TextMiningMachine.feature_extraction import CategoryEncoder,CatEncoder

    cat_encoder = CategoryEncoder()
    cat_encoder.min_freq = .003
    tic = time.time()
    cat_encoder.fit(data[col_dict.get('cat_cols')])
    print('time for parallel: ' + str(time.time() - tic))
    features = cat_encoder.transform(data[col_dict.get('cat_cols')])
    print('time for parallel: ' + str(time.time() - tic))

    cat_encoder = CatEncoder()
    cat_encoder.par = True
    cat_encoder.min_freq = .003
    tic = time.time()
    cat_encoder.fit(data[col_dict.get('cat_cols')])
    print('time for parallel: ' + str(time.time() - tic))
    features = cat_encoder.transform(data[col_dict.get('cat_cols')])
    print('time for normal: ' + str(time.time() - tic))



