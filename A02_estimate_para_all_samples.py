'''
Step 1: use both train and test data to generate beta -> assume this is actual user's choices
'''


import pandas as pd
import biogeme.database as db
import biogeme.biogeme as bio
from biogeme import models
from biogeme.expressions import Beta, Variable
import numpy as np
import pickle as pkl


def get_pred(results_df, actual_choice):
    arg_max_idx = np.argmax(results_df.values,axis = 1) + 1
    acc = sum(arg_max_idx == actual_choice) / len(actual_choice)
    return acc



df = pd.read_csv("swiss_data/swissmetro_all_samples.csv")
model_spec = pkl.load(open('swiss_data/Model_specification.pkl','rb'))
#
database = db.Database('swissmetro', df)
var_dict = {}

for mode in model_spec:
    for var in model_spec[mode]:
        if var not in var_dict:
            var_dict[var] = Variable(var)

TRAIN_AV = Variable('TRAIN_AV')
SM_AV = Variable('SM_AV')
CAR_AV = Variable('CAR_AV')
CHOICE = Variable('CHOICE')

ASC_CAR = Beta('ASC_CAR', 0, None, None, 0)
ASC_TRAIN = Beta('ASC_TRAIN', 0, None, None, 1)
ASC_SM = Beta('ASC_SM', 0, None, None, 0)

beta_socio_dict = {}
mode_list = ['TRAIN','SM','CAR']
base_mode = 'TRAIN'
for key in model_spec['SocialDemo']:
    beta_socio_dict[key] = {}
    for mode in mode_list:
        if mode != base_mode:
            beta_name ='B_' + key + '_' + mode
            beta_socio_dict[key][mode] = Beta(beta_name, 0, None, None, 0)

beta_mode_dict = {}
for mode in mode_list:
    beta_mode_dict[mode] = {}
    for ele in model_spec[mode]:
        beta_name = 'B_' + ele + '_' + mode
        beta_mode_dict[mode][ele] = Beta(beta_name, 0, None, None, 0)



V1 = ASC_TRAIN
for key in beta_mode_dict['TRAIN']:
    V1 += beta_mode_dict['TRAIN'][key]*var_dict[key]

V2 = ASC_SM
for key in beta_mode_dict['SM']:
    V2 += beta_mode_dict['SM'][key]*var_dict[key]
for key in beta_socio_dict:
    V2 += beta_socio_dict[key]['SM']*var_dict[key]

V3 = ASC_CAR
for key in beta_mode_dict['CAR']:
    V3 += beta_mode_dict['CAR'][key]*var_dict[key]
for key in beta_socio_dict:
    V3 += beta_socio_dict[key]['CAR']*var_dict[key]


V = {1: V1,
     2: V2,
     3: V3}



av = {1: TRAIN_AV,
      2: SM_AV,
      3: CAR_AV}



##########
logprob = models.loglogit(V, av, CHOICE)

biogeme = bio.BIOGEME(database, logprob, save_iterations=False)
biogeme.model_name = 'logit_result/logit_swiss'

results = biogeme.estimate()

res_df = pd.DataFrame({
    'beta_names': results.raw_estimation_results.beta_names,
    'beta_values': results.raw_estimation_results.beta_values,
})

# pandasResults = results.
res_df.to_csv('swiss_data/logit_result_swiss.csv',index=False)



