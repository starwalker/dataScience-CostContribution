from TextMiningMachine.io import get_data
from TextMiningMachine.feature_extraction import DataSetBuilder
import pandas as pd
import pickle
import xgboost as xgb
from nltk.corpus import stopwords

# Query Data (takes about 2 hrs )
sql = '[dbo].[HospitalAccountPipeline]'
data = get_data('statmods', sql)


keep_inds = [i for i in range(data.shape[0]) if data.loc[i,'MSDRG']!='UNKNOWN']
data= data.iloc[keep_inds,:]
data = data.reset_index()
data['ACOPatientFlag'] = [1 if data.loc[i,'ACOPatientPopulation'] =='ACO Medicare Current Roster' else 0 for i in range(data.shape[0])]


# save the raw_data
file = 'data/raw_data.p'
pickle.dump(data, open(file, 'wb'))

################################

# load the pickled data
data = pd.read_pickle('data/raw_data.p')


# set up the parameters for MSDRG Charges
col_dict = {'cat_cols': ['PatientMarketingRegion','PatientSex','AccountBaseClass','PatientClass','AdmissionType','ICCEName',
                         'PayorFinancialClass','AdmittingDepartmentSpecialty','DischargingDepartmentSpecialty','PrimaryDiagnosisGroup',
                         'MSDRG','DRGCaseType','Sg2CAREFamily'],
            'text_cols': ['ORProcedureList','DiagnosisList','PBDepartmentSpecialty','ServiceCodeCategoryList'],
            'zero_imputer_cols':['AdmittingICUFlag','DischargingICUFlag','LOS','CalculatedLOSMinutes','PossibleTimelyDischargeFlag','TimelyDischargeBy1PMFlag',
                                 'Surgeries','NORACaseCount','PreopVisitCount','AddOnCaseCount','CanceledCaseCount','MinutesAdjacentCaseRoomTurnOver',
                                 'MinutesAnesthesiaStartToAnesthesiaStop','MinutesCaseScheduled','MinutesProcedureStartToComplete','PatientAgeAtService',
                                 'MinutesInRoomToProcedureStart','TimeInObservation','AdmitToDepartLag','ArrivalToAttendLag','DischargeToDepartLag',
                                 'ArrivalToRoomLag','AdmitToBedRequestLag','BedRequestToAssignedLag','TriageStartToEndLag','UnderObservation',
                                 'BehavioralHealth','CTOrdered','MRIOrdered','WorkRVUs','PBServiceCount','ACOPatientFlag','NormalNewbornFlag',
                                 'CompletedCaseCount','PerioperativeCaseCount','SurgicalCaseCount','TotalRVUs']}


# Learn the preProcessing
stops = stopwords.words('english')+['stage', 'unspecified', 'hold', 'call', 'defined', 'secondary', 'welcome',
                                    'mention', 'hospital','delivery']
trans = DataSetBuilder(col_dict=col_dict)
trans.params['cat_cols']['min_freq'] = .003
trans.update_params({'text_cols': {'max_features': 800, 'min_freq': 0.01, 'ngram_range': (2, 3), 'stop_words': stops},
                     'cat_cols': {'min_freq': .003}})
trans.fit(data)

# save the transform
file = 'models/text_cat_transformer_withMSDRG.p'
pickle.dump(trans, open(file, 'wb'))


# load the  transform
with open('models/text_cat_transformer_withMSDRG.p', 'rb') as f:
    trans = pickle.load(f)

# save the training data
features = xgb.DMatrix(trans.transform(data), feature_names=trans.feature_names)
xgb.DMatrix.save_binary(features, 'data/xgb.features.data')
