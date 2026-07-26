import pandas as pd
import numpy as np
import pickle as pkl
import os




# ===============================
# 2. Generate Sparse Beta Dict
# ===============================

def generate_sparse_beta(full_beta_dict, active_params):
    sparse_beta = {}

    for param in full_beta_dict.keys():
        if param in active_params:
            sparse_beta[param] = full_beta_dict[param]
        else:
            sparse_beta[param] = 0.0

    return sparse_beta


# ===============================
# 3. Utility Construction (MNL)
# ===============================

def compute_utilities(df, beta, model_spec):
    """
    Dynamically computes utilities based on model_spec dictionary.
    Convention:
    - Alternative-specific features: B_FeatureName_AlternativeName
    - Social Demo: B_FeatureName_ModeName
    - Constants: ASC_ModeName
    """
    # Modes list from spec (e.g., ['TRAIN', 'SM', 'CAR'])
    modes = [k for k in model_spec.keys() if k != 'SocialDemo']
    social_vars = model_spec.get('SocialDemo', [])

    utilities = {}

    for mode in modes:
        # Initialize utility with ASC (except for reference mode TRAIN)
        v = beta.get(f"ASC_{mode}", 0)

        # 1. Add alternative-specific features
        for feature in model_spec[mode]:
            beta_name = f"B_{feature}_{mode}"
            v += beta.get(beta_name, 0) * df[feature]

        # 2. Add Social Demographic Features (if not the reference mode)
        # Assuming TRAIN is the reference mode (no ASC, no SocialDemo)
        if mode != 'TRAIN':
            for s_var in social_vars:
                beta_name = f"B_{s_var}_{mode}"
                v += beta.get(beta_name, 0) * df[s_var]

        utilities[mode] = v

    return utilities['TRAIN'], utilities['SM'], utilities['CAR']




# ===============================
# 4. Choice Simulation
# ===============================

def simulate_choice(df, beta, model_spec, rand_seed):

    V_train, V_sm, V_car = compute_utilities(df, beta, model_spec)

    V = np.vstack([V_train, V_sm, V_car]).T

    # Numerical stability
    V_max = np.max(V, axis=1, keepdims=True)
    expV = np.exp(V - V_max)
    P = expV / np.sum(expV, axis=1, keepdims=True)

    # Draw choice
    np.random.seed(rand_seed)
    choices = np.array([
        np.random.choice([1, 2, 3], p=P[i])
        for i in range(len(P))
    ])

    return choices


# ===============================
# 5. Main Execution
# ===============================

if __name__ == '__main__':

    np.random.seed(2025)

    # ===============================
    # 1. Deterministic Sparsity Path
    # ===============================

    SUPPORT_PATH = {
        3: [
            "B_TRAIN_TT_TRAIN",
            "B_SM_TT_SM",
            "B_CAR_CO_CAR"
        ],

        5: [
            "B_TRAIN_TT_TRAIN",
            "B_SM_TT_SM",
            "B_CAR_CO_CAR",
            "B_FIRST_CAR",
            "B_GROUP_2_CAR"
        ],

        7: [
            "B_TRAIN_TT_TRAIN",
            "B_SM_TT_SM",
            "B_CAR_CO_CAR",
            "B_FIRST_CAR",
            "B_GROUP_2_CAR",
            "B_CAR_TT_CAR",
            "ASC_CAR"
        ],

        9: [
            "B_TRAIN_TT_TRAIN",
            "B_SM_TT_SM",
            "B_CAR_CO_CAR",
            "B_FIRST_CAR",
            "B_GROUP_2_CAR",
            "B_CAR_TT_CAR",
            "ASC_CAR",
            "ASC_SM",
            "B_GROUP_2_SM"
        ],

        11: [
            "B_TRAIN_TT_TRAIN",
            "B_SM_TT_SM",
            "B_CAR_CO_CAR",
            "B_FIRST_CAR",
            "B_GROUP_2_CAR",
            "B_CAR_TT_CAR",
            "ASC_CAR",
            "ASC_SM",
            "B_GROUP_2_SM",
            "B_TRAIN_HE_TRAIN",
            "B_FIRST_SM"
        ],

        # 13: [
        #     "B_TRAIN_TT_TRAIN",
        #     "B_SM_TT_SM",
        #     "B_CAR_CO_CAR",
        #     "B_GA_CAR",
        #     "B_GROUP_2_CAR",
        #     "B_CAR_TT_CAR",
        #     "ASC_CAR",
        #     "ASC_SM",
        #     "B_GROUP_2_SM"
        #     "B_TRAIN_HE_TRAIN",
        #     "B_GA_SM",
        #     "B_TRAIN_CO_TRAIN",
        #     "B_SM_CO_SM"
        # ]
    }

    # Load data
    df = pd.read_csv("swiss_data/swissmetro_all_samples.csv")
    print('Num users:', len(set(df['ID'])))
    print('Num responses:', len(df))
    model_spec = pkl.load(open('swiss_data/Model_specification.pkl', 'rb'))

    print("Model Spec:", model_spec)
    print("Data preview:")
    print(df.head())

    # Load full beta estimates
    beta_df = pd.read_csv("swiss_data/logit_result_swiss.csv")
    full_beta_dict = dict(zip(beta_df["beta_names"], beta_df["beta_values"]))

    print("\nFull Beta Dictionary:")
    print(full_beta_dict)

    # Output folder
    output_folder = "swiss_data"
    os.makedirs(output_folder, exist_ok=True)

    SAMPLE_SIZE_MULTIPLIER = 3

    # Generate datasets for each sparsity level
    for sparsity, active_params in SUPPORT_PATH.items():

        print(f"\nGenerating sparsity level: {sparsity}")
        print("Active parameters:", active_params)

        sparse_beta = generate_sparse_beta(full_beta_dict, active_params)

        df_all = []
        for i in range(SAMPLE_SIZE_MULTIPLIER):
            df_syn_temp = df.copy()
            df_syn_temp["CHOICE"] = simulate_choice(df_syn_temp, sparse_beta, model_spec, rand_seed=(i+42))
            df_all.append(df_syn_temp)

        save_path = os.path.join(
            output_folder,
            f"swissmetro_synthetic_sample_sparse_support_{sparsity}.csv"
        )

        df_syn = pd.concat(df_all)
        df_syn.to_csv(save_path, index=False)

        print(f"Saved to {save_path}")

        beta_save_df = pd.DataFrame({
            "beta_names": list(sparse_beta.keys()),
            "beta_values": list(sparse_beta.values())
        })
        beta_save_path = os.path.join(output_folder, f"beta_sparse_support_{sparsity}.csv")
        beta_save_df.to_csv(beta_save_path, index=False)
        print(f"Corresponding beta saved: {beta_save_path}")

    print("\nAll sparse synthetic datasets generated successfully.")
