import pandas as pd
from regime_combo_s21_s24 import part_b

joined = pd.read_csv("regime_combo_s21_s24_joined.csv", parse_dates=["entry_date"])
part_a = pd.read_csv("regime_combo_s21_s24_part_a.csv")
part_b(joined, part_a)
print("완료.")
