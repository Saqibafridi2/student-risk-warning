# Early-Warning System for Student Academic Risk
Repository: https://github.com/Saqibafridi2/student-risk-warning
PFAI Final Minor Assignment (Fall 2026) - predicts whether a student is likely to pass or fail
a course from academic and engagement data, using a Decision Tree and Logistic Regression.

## Structure
- `src/generate_dataset.py` - creates the synthetic dataset (fixed random seed)
- `data/student_performance.csv` - dataset (400 anonymous records, no names/IDs)
- `early_warning_system.ipynb` - full workflow: preparation, models, evaluation, recommendations
- `requirements.txt` - Python dependencies

## Run
```
pip install -r requirements.txt
python src/generate_dataset.py      # optional: regenerates the CSV
jupyter nbconvert --to notebook --execute --inplace early_warning_system.ipynb
```
