import sys, numpy as np, pandas as pd
d = sys.argv[1]
pm = np.load(f"{d}/penalty_matrix.npy"); print("penalty matrix", pm.shape)
for f in ["train.csv","leaderboard_test_features.csv","leaderboard_test_target.csv","hidden_test.csv"]:
    df = pd.read_csv(f"{d}/{f}", sep=";")
    print(f"\n== {f}: rows={len(df):,} cols={df.shape[1]} wells={df['WELL'].nunique() if 'WELL' in df else '-'}")
    print(list(df.columns))
    for c in ["FORCE_2020_LITHOFACIES_LITHOLOGY"]:
        if c in df: print(df[c].value_counts().to_dict())
