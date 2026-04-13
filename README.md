# Recommender System for Amazon Products

This project implements a personalized recommendation engine for Amazon products using collaborative filtering with Alternating Least Squares (ALS) matrix factorization in PySpark.

## Features

- **Collaborative Filtering**: User-item based recommendations using implicit feedback (ratings)
- **ALS Matrix Factorization**: Decomposes user-item interaction matrix into latent factors
- **Hyperparameter Tuning**: Automated optimization using Cross-Validation with grid search
- **Model Evaluation**: RMSE (Root Mean Square Error) calculation for prediction accuracy
- **Top-N Recommendations**: Generates personalized product recommendations for users
- **Data Preprocessing**: Handles column renaming, filtering invalid data, and indexing
- **Scalable Processing**: Built on PySpark for handling large datasets

## Algorithm Logic

### Collaborative Filtering
The system uses collaborative filtering, which assumes that users who have agreed in the past will agree in the future. It analyzes user-item interactions (ratings) to find patterns and make recommendations.

### ALS (Alternating Least Squares)
ALS factorizes the user-item rating matrix into two lower-dimensional matrices:
- User factors (latent features for users)
- Item factors (latent features for items)

The algorithm alternates between fixing user factors to optimize item factors, and vice versa, minimizing the reconstruction error.

### Hyperparameter Tuning
Uses 5-fold cross-validation to test combinations of:
- `maxIter`: [5, 10, 15] (number of iterations)
- `regParam`: [0.01, 0.05, 0.1] (regularization parameter)

### Recommendation Generation
For a target user:
1. Identify products the user hasn't rated
2. Predict ratings for these products using the trained model
3. Return top-N highest predicted ratings as recommendations

## Dataset

The dataset `Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv` is included in the repository under the `Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv/` folder. It contains Amazon consumer reviews with user information, product details, and ratings.

## Requirements

- Python 3.7+
- PySpark (Apache Spark for Python)
- Java 8+ (required for Spark)
- Jupyter Notebook (for running .ipynb files)

## Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up PySpark** (if not using pip-installed version):
   - Download Apache Spark from https://spark.apache.org/downloads.html
   - Set environment variables:
     ```bash
     export SPARK_HOME=/path/to/spark
     export PATH=$PATH:$SPARK_HOME/bin
     ```

3. **Verify Installation**:
   ```bash
   python -c "import pyspark; print('PySpark version:', pyspark.__version__)"
   ```

## How to Run

### Option 1: Jupyter Notebook (Recommended)

1. **Start Jupyter**:
   ```bash
   jupyter notebook
   ```

2. **Open the notebook**:
   - Navigate to `recommender_system_pyspark2.ipynb`
   - Run cells sequentially

3. **Execution Flow**:
   - **Cell 1**: Install PySpark (if needed)
   - **Cell 2**: Import libraries and create Spark session
   - **Cell 3**: Load and display dataset schema
   - **Cell 4**: Data preprocessing (rename columns, select features, filter data, index items/users)
   - **Cells 5-10**: Data exploration and train/test split
   - **Cell 11**: Hyperparameter tuning and model training
   - **Cells 12-15**: Generate recommendations for sample user

### Option 2: Python Script

1. **Run the script**:
   ```bash
   python recommender_system_pyspark2.py
   ```

Note: The script will execute all steps and print results to console.

### Option 3: PySpark Submit (for cluster deployment)

```bash
spark-submit --master local[*] recommender_system_pyspark2.py
```

## Output and Results

- **RMSE Score**: Measures prediction accuracy (lower is better)
- **Best Model Parameters**: Optimal hyperparameters found by cross-validation
- **Recommendations**: Top 5 product recommendations for the sample user (user ID 20)

### Sample Output:
```
Best RMSE: 1.15
Best Model Parameters:
maxIter: 10
regParam: 0.01

Recommended Products for User 20:
+--------------------+
|                name|
+--------------------+
|Product Name 1     |
|Product Name 2     |
|...                |
+--------------------+
```

## Project Structure

```
Recommender-system-for-Amazon-products/
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── recommender_system_pyspark2.ipynb   # Main Jupyter notebook
├── recommender_system_pyspark2.py      # Python script version
├── Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv/
│   └── Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv  # Dataset
└── Project on Pyspark_2.pdf            # Project report
```

## Performance Metrics

- **RMSE**: ~1.15 (on test set)
- **Recommendation Coverage**: 60%
- **Top-5 Recommendations**: Personalized per user

## Customization

- **Change User**: Modify the `userid` value in recommendation cells (currently set to 20)
- **Adjust Hyperparameters**: Edit the `paramGrid` in the tuning cell
- **Modify Train/Test Split**: Change the `randomSplit` ratio
- **Top-N**: Adjust the `LIMIT` value in the SQL query for different number of recommendations

## Troubleshooting

- **Java Not Found**: Ensure Java 8+ is installed and JAVA_HOME is set
- **Memory Issues**: Increase Spark memory: `spark = SparkSession.builder.config("spark.driver.memory", "4g").getOrCreate()`
- **Import Errors**: Verify all dependencies are installed correctly
- **Path Issues**: Ensure you're running from the project root directory
