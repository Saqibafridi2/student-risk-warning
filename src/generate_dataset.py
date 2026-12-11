"""Generate a realistic SYNTHETIC dataset of student performance.

No real students are involved and there are no names/IDs. Each student gets a latent
"ability" and "diligence" score; the observable features are noisy functions of these,
and the pass/fail outcome depends on them plus random noise (so no model can be perfect).
A few values are deliberately blanked out to simulate missing data.
"""
import numpy as np
import pandas as pd

SEED = 42
N = 400

rng = np.random.default_rng(SEED)

ability = rng.normal(0, 1, N)      # latent academic ability
diligence = rng.normal(0, 1, N)    # latent engagement / effort

previous_gpa = np.clip(2.9 + 0.5 * ability + rng.normal(0, 0.25, N), 1.0, 4.0)
attendance_pct = np.clip(80 + 9 * diligence + rng.normal(0, 6, N), 35, 100)
study_hours = np.clip(10 + 4 * diligence + 1.5 * ability + rng.normal(0, 2.5, N), 0, 30)
quiz_avg = np.clip(62 + 11 * ability + 5 * diligence + rng.normal(0, 8, N), 0, 100)
assignment_avg = np.clip(68 + 8 * ability + 8 * diligence + rng.normal(0, 7, N), 0, 100)

# Pass/fail: logistic function of the signals + noise -> roughly 70-75% pass rate
score = (0.05 * (quiz_avg - 60) + 0.04 * (assignment_avg - 65)
         + 0.03 * (attendance_pct - 75) + 0.8 * (previous_gpa - 2.8)
         + 0.05 * (study_hours - 10) + 0.9)
prob_pass = 1 / (1 + np.exp(-score))
passed = (rng.random(N) < prob_pass).astype(int)

df = pd.DataFrame({
    "attendance_pct": attendance_pct.round(1),
    "quiz_avg": quiz_avg.round(1),
    "assignment_avg": assignment_avg.round(1),
    "study_hours_per_week": study_hours.round(1),
    "previous_gpa": previous_gpa.round(2),
    "passed": passed,
})

# Simulate missing data (~4-6% in some columns)
for col, frac in [("attendance_pct", 0.05), ("quiz_avg", 0.04),
                  ("study_hours_per_week", 0.06), ("previous_gpa", 0.05)]:
    idx = rng.choice(N, int(frac * N), replace=False)
    df.loc[idx, col] = np.nan

df.to_csv("data/student_performance.csv", index=False)
print(df.shape, "pass rate:", round(df["passed"].mean(), 3))
