import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

df = pd.read_csv("credit-dirty.csv")
print(f"原始資料列數: {len(df)}")

# 1. ID：轉為數值、移除空值列，並去除重複 ID（保留第一筆）
df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
before_id_null = len(df)
df = df.dropna(subset=["ID"]).copy()
print(f"排除 ID 缺值: {before_id_null - len(df)} 筆（原因：缺少識別 ID）")

df["ID"] = df["ID"].astype("int64")
before_id_dup = len(df)
df = df.drop_duplicates(subset=["ID"], keep="first").copy()
print(f"排除重複 ID: {before_id_dup - len(df)} 筆（原因：ID 重複，保留第一筆）")

# 2. AGE：轉為數值，非數值或小於 18 / 大於 100 設為 NaN
age_num = pd.to_numeric(df["AGE"], errors="coerce")
invalid_age_mask = age_num.notna() & ((age_num < 18) | (age_num > 100))
print(f"AGE 異常值轉為缺值: {int(invalid_age_mask.sum())} 筆（原因：AGE 為負數/未成年或超出合理範圍）")
df["AGE"] = age_num.where(~invalid_age_mask, np.nan)

# 3. MARITAL_STATUS：清理空白與 "??"，統一轉為標準類別或 NaN
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].astype("string").str.strip().str.lower()
weird_marital_mask = df["MARITAL_STATUS"].isin(["??", "?", "unknown", "nan", ""])
print(f"MARITAL_STATUS 非標準標記轉為缺值: {int(weird_marital_mask.sum())} 筆（原因：含 '??' 等非合法婚姻類別）")
df.loc[weird_marital_mask, "MARITAL_STATUS"] = pd.NA

# 4. PAY_0："late" 轉為數值代碼，其餘轉整數
late_mask = df["PAY_0"].astype("string").str.strip().str.lower() == "late"
print(f"PAY_0 'late' 轉換: {int(late_mask.sum())} 筆（原因：將文字 'late' 統一為數值代碼）")
pay_map = {"-2": -2, "-1": -1, "0": 0, "1": 1, "2": 2, "late": 1}
df["PAY_0"] = (
    df["PAY_0"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(pay_map)
    .astype("int64")
)

# 5. BILL_AMT1：轉為數值，若小於 0 設為 NaN（保留缺值不整欄刪除）
bill_num = pd.to_numeric(df["BILL_AMT1"], errors="coerce")
neg_bill_mask = bill_num.notna() & (bill_num < 0)
print(f"BILL_AMT1 負數轉為缺值: {int(neg_bill_mask.sum())} 筆（原因：帳單金額不應為負數）")
df["BILL_AMT1"] = bill_num.where(~neg_bill_mask, np.nan)

# 6. default：確保為整數 0/1
df["default"] = pd.to_numeric(df["default"], errors="coerce").astype("int64")

# 7. signup_at：無法解析的日期轉為空值，其餘統一轉為 ISO 時間字串
parsed_dt = pd.to_datetime(df["signup_at"], format="mixed", utc=True, errors="coerce")
bad_dt_mask = parsed_dt.isna()
print(f"signup_at 無效日期轉為空值: {int(bad_dt_mask.sum())} 筆（原因：無法解析的日期字串，如 'not-a-date'）")
df["signup_at"] = parsed_dt.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

# 8. LEAK_FUTURE_DEFAULT：保留欄位（不整欄刪掉），確保為整數 0/1
df["LEAK_FUTURE_DEFAULT"] = pd.to_numeric(df["LEAK_FUTURE_DEFAULT"], errors="coerce").astype("int64")

print(f"清理後剩餘列數: {len(df)}，保留欄位: {list(df.columns)}")
df.to_csv("credit-clean.csv", index=False)
