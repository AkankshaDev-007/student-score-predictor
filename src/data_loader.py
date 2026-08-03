import pandas as pd

# Load the dataset
data = pd.read_csv("data/student-score.csv")

# Show the first 5 rows
print(data.head())

# Show information about the dataset
print("\nDataset Information:")
print(data.info())

# Show basic statistics
print("\nStatistics:")
print(data.describe())