import pandas as pd
import numpy as np
import pickle
import random



num_seed = 5

data = pd.read_csv('swiss_data/swissmetro.dat', sep='\t')
print('Num users:', len(set(data['ID'])))
print('Num responses:', len(data))
# Removing some observations
# data = data.loc[(data['PURPOSE']==1)|(data['PURPOSE'] ==3)]
gen_col = []
data = data.loc[data['CHOICE']!=0]
data = data.loc[data['TICKET'].isin([1,2,3,4])]
#exclude = ((PURPOSE != 1) * (PURPOSE != 3) + (CHOICE == 0)) > 0
#
used_purpose = [1,2,3]

for key in used_purpose:
    name = 'PURPOSE_' + str(key)
    gen_col.append(name)
    data[name] = 0
    data.loc[data['PURPOSE'] == key,name] = 1

data = data.loc[data['SP'] == 1]

used_group = [2]
for key in used_group:
    name = 'GROUP_' + str(key)
    gen_col.append(name)
    data[name] = 0
    data.loc[data['GROUP'] == key,name] = 1

used_luggage = [1]
for key in used_luggage:
    name = 'LUGGAGE_' + str(key)
    gen_col.append(name)
    data[name] = 0
    data.loc[data['LUGGAGE'] == key,name] = 1

used_age = [1,2,3,4,5]
for key in used_age:
    name = 'AGE_' + str(key)
    gen_col.append(name)
    data[name] = 0
    data.loc[data['AGE'] == key,name] = 1


#data = data.loc[data['GA'] == 0]
AV_COL = ['TRAIN_AV','CAR_AV','SM_AV']
for key in AV_COL:
    data =data.loc[(data[key] == 1)]

used_who = [1,2,3]
for key in used_purpose:
    name = 'WHO_' + str(key)
    gen_col.append(name)
    data[name] = 0
    data.loc[data['WHO'] == key,name] = 1

used_income = [1,2,3]
for key in used_purpose:
    name = 'INCOME_' + str(key)
    gen_col.append(name)
    data[name] = 0
    data.loc[data['INCOME'] == key,name] = 1

# scale
scale_col_1 = ['TRAIN_CO', 'TRAIN_HE','SM_CO', 'SM_HE', 'CAR_CO']

scale_col_2 = ['TRAIN_TT', 'SM_TT', 'CAR_TT']
# for key in scale_col_1 + scale_col_2:
#     # Step 1:
#     data[key] = data[key] / np.sqrt(np.sum(data[key].values**2))
for key in scale_col_1 + scale_col_2:
    # Step 1: divide by 100
    data[key] = data[key] / 100.0


# # Step 2: Min-Max normalization
# min_val = data[key].min()
# max_val = data[key].max()
#
# if max_val > min_val:  # avoid division by zero
#     data[key] = (data[key] - min_val) / (max_val - min_val)
# else:
#     data[key] = 0.0




# SocialDemo = gen_col + ['FIRST','GA']
SocialDemo = ['GROUP_2','FIRST']
Model_spec2 = {}
Model_spec2['SocialDemo'] = SocialDemo
Model_spec2['TRAIN'] = ['TRAIN_TT','TRAIN_CO','TRAIN_HE']
Model_spec2['SM'] = ['SM_TT','SM_CO'] #'
Model_spec2['CAR'] = ['CAR_TT','CAR_CO']

file = open('swiss_data/Model_specification.pkl', "wb")
pickle.dump(Model_spec2, file)

print('num_users', len(set(data['ID'])))
print('num_responses', len(data))


data.to_csv(f'swiss_data/swissmetro_all_samples.csv',index=False)

# data['data_id'] = np.arange(1,len(data)+1,1)
# for seed in range(num_seed):
#     user_id_list = {}
#     all_choice = set(data['CHOICE'])
#     for i in all_choice:
#         user_id_list[i] = list(set(data.loc[data['CHOICE'] == i, 'data_id']))
#
#     for i in all_choice:
#         random.seed((seed + 10) * ((i+1) *100))
#         random.shuffle(user_id_list[i])
#     train_user_num = int(n_samples / len(all_choice))
#
#     user_id_list_train = user_id_list[1][:train_user_num] + user_id_list[2][:train_user_num] + user_id_list[3][:train_user_num+1]
#     user_id_list_test = user_id_list[1][train_user_num:2*train_user_num] + user_id_list[2][train_user_num:2*train_user_num] + user_id_list[3][train_user_num+1:2*(train_user_num+1)]
#     data_train = data.loc[data['data_id'].isin(user_id_list_train), :].copy()
#     data_test =  data.loc[data['data_id'].isin(user_id_list_test), :].copy()
#
#
#
#
#     print('current seed', seed)
#     print('num train',len(data_train))
#     print('num test',len(data_test))
#     print('ID first train', data_train['ID'].iloc[0], 'ID first test', data_test['ID'].iloc[0])
#     print('\n')
#
#     data_train.to_csv(f'swiss_data/swissmetro_train_all_sample_seed_{seed}.csv',index=False)
#     data_test.to_csv(f'swiss_data/swissmetro_test_all_sample_seed_{seed}.csv',index=False)
#     # data_test_with_error.to_csv(f'swiss_data/swissmetro_test_all_sample_with_error_seed_{seed}.csv',index=False)

