import numpy as np
import pandas as pd

from C00_cv_utils import TRUE_M_LIST, SPLIT_DIR, ensure_cv_dirs, load_synthetic_data


def allocate_counts_by_choice(choice_counts, target_total):
    total_count = int(choice_counts.sum())
    raw_counts = choice_counts / total_count * target_total
    allocated = np.floor(raw_counts).astype(int)
    remainder = int(target_total - allocated.sum())

    if remainder > 0:
        fractional = raw_counts - allocated
        top_indices = np.argsort(-fractional)[:remainder]
        allocated[top_indices] += 1

    return allocated


def build_stratified_split(df, random_seed, train_size=1000, validation_size=200, test_size=1000):
    rng = np.random.default_rng(random_seed)
    split_assignments = pd.Series(index=df.index, dtype=object)
    choice_values = np.array(sorted(df["CHOICE"].unique()))
    choice_counts = df["CHOICE"].value_counts().sort_index().reindex(choice_values).to_numpy()

    train_counts = allocate_counts_by_choice(choice_counts, train_size)
    validation_counts = allocate_counts_by_choice(choice_counts, validation_size)
    test_counts = allocate_counts_by_choice(choice_counts, test_size)

    for idx, choice_value in enumerate(choice_values):
        choice_index = df.index[df["CHOICE"] == choice_value].to_numpy()
        shuffled_index = rng.permutation(choice_index)
        n_train = int(train_counts[idx])
        n_val = int(validation_counts[idx])
        n_test = int(test_counts[idx])

        needed = n_train + n_val + n_test
        if needed > len(shuffled_index):
            raise ValueError(
                f"Not enough observations for choice={choice_value}: need {needed}, have {len(shuffled_index)}."
            )

        train_idx = shuffled_index[:n_train]
        val_idx = shuffled_index[n_train:n_train + n_val]
        test_idx = shuffled_index[n_train + n_val:n_train + n_val + n_test]

        split_assignments.loc[train_idx] = "train"
        split_assignments.loc[val_idx] = "validation"
        split_assignments.loc[test_idx] = "test"

    return split_assignments


if __name__ == "__main__":
    ensure_cv_dirs()
    for true_m in TRUE_M_LIST:
        df = load_synthetic_data(true_m).reset_index(drop=True)

        for split_id in range(5):
            split_assignments = build_stratified_split(
                df,
                random_seed=2026 + 100 * true_m + split_id,
                train_size=1000,
                validation_size=200,
                test_size=1000,
            )
            split_df = df.copy()
            split_df["split_role"] = split_assignments
            split_df.to_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_split_{split_id}_assignment.csv", index=False)

            train_df = split_df.loc[split_df["split_role"] == "train"].copy()
            val_df = split_df.loc[split_df["split_role"] == "validation"].copy()
            test_df = split_df.loc[split_df["split_role"] == "test"].copy()

            train_df.to_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_train_split_{split_id}.csv", index=False)
            val_df.to_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_validation_split_{split_id}.csv", index=False)
            test_df.to_csv(f"{SPLIT_DIR}/synthetic_M_{true_m}_test_split_{split_id}.csv", index=False)

            print(
                f"True M={true_m}, split={split_id}: "
                f"train={len(train_df)}, validation={len(val_df)}, test={len(test_df)}"
            )

    print(f"Saved synthetic train/validation/test splits to {SPLIT_DIR}")
