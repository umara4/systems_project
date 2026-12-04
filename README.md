# systems_project
The final project for AI Systems and Toolchains at CMU

Research Question: How reliably can sepsis be detected in a -12 to +3 hour window, relative to onset? And, how does a model trained on Hospital A data generalize to Hospital B and vice versa?

uv sync --> to align the virtual environment with the project dependencies                                                      

## Data loading:
We downloaded the data as a .psv file from: https://physionet.org/content/challenge-2019/1.0.0/ 
We ran psv_to_parquet.py to convert the raw data to parquet files
data/parquet_raw/training_setA.parquet (this is Hospital A raw data)
data/parquet_raw/training_setB.parquet (this is Hospital B raw data)


## (Start Here) Generate split data files:
Both files generate train, validation, and test parquet files. 

uv run src/challenge/split_data.py --> output: data/parquet_split/ : train_A.parquet, validation_A.parquet, test_B.parquet


uv run src/challenge/split_data_reverse.py --> output: data/parquet_split_reverse/ : train_B.parquet, validation_B.parquet, test_A.parquet

## Workflow for building and evaluating the modles:
Run the following set of commands once per direction (A_to_B and B_to_A):

uv run src/challenge/preprocessing_split_data.py --direction A_to_B 
--> output: data/clean/A_to_B/ : train_A.parquet, validation_A.parquet, test_B.parquet


uv run src/challenge/train_models.py --direction A_to_B --> output: outputs/[direction]/: models.joblib, val_results.csv, grid_[model].csv


uv run src/challenge/evaluate_test.py --direction A_to_B --> output: outputs/[direction]/: test_results.csv, test_proba.joblib


uv run src/challenge/make_figures.py --direction A_to_B --> output: outputs/[direction]/figures/ (as PNGs)

preprocessing_split_data.py: prints dataset summary statistics
train_models.py: prints hyperparameter tuning grid for each model and validation score summary
evaluate_test.py: prints test scores and metrics for all models 

## Additional files

For PCA Analysis 
uv run src/challenge/pca_analysis.py --> output: reports/pca - outputs include pca_summary.txt as well as csv and png




