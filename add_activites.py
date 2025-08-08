import pandas as pd

# Load all datasets
df = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/studentperfromance.csv')
df1 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset.csv')
df2 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset1.csv')
df3 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset2.csv')
df4 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset11.csv')

# Concatenate all datasets
df_main = pd.concat([df, df1, df2, df3, df4], ignore_index=True)

# Load activities.csv
df_activities = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Activity.csv')

# Repeat activities.csv if not enough rows
required_rows = len(df_main)
df_activities_expanded = pd.concat([df_activities] * ((required_rows // len(df_activities)) + 1), ignore_index=True)
df_activities_expanded = df_activities_expanded.iloc[:required_rows]  # Trim to match the main dataset

# Concatenate main dataset with expanded activities
df_final = pd.concat([df_main.reset_index(drop=True), df_activities_expanded.reset_index(drop=True)], axis=1)

# Ensure final dataset has 500,000 rows
if len(df_final) < 500000:
    repetitions = 500000 // len(df_final) + 1
    df_final = pd.concat([df_final] * repetitions, ignore_index=True)

df_final = df_final.iloc[:500000]  # Trim to exact 500,000 rows

# Save to CSV
df_final.to_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/final_dataset.csv', index=False)
pd.set_option('display.max_columns', None)
print(df_final.head(10))
print("Final dataset with 500,000 rows created successfully!")
