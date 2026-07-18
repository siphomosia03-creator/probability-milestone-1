```python
import pandas as pd

# ============================================
# LOAD DATA
# ============================================

try:
    df = pd.read_csv("data/finflow_users.csv")
except FileNotFoundError:
    print("Error: Dataset not found. Please place finflow_users.csv inside the data folder.")
    raise

# ============================================
# PART 1: SAMPLE SPACES & BASIC PROBABILITY
# ============================================

sample_space_premium = set(df["premium_user"].unique())

p_premium = (df["premium_user"] == 1).mean()

p_high_engagement = (df["score_views"] >= 5).mean()

p_aggressive = (df["risk_profile"] == "aggressive").mean()

p_joint = (
    ((df["score_views"] >= 5) &
     (df["premium_user"] == 1))
).mean()

# ============================================
# PART 2: CONDITIONAL PROBABILITY & BAYES
# ============================================

engaged_users = df[df["score_views"] >= 3]
premium_users = df[df["premium_user"] == 1]

p_premium_given_engaged = (
    engaged_users["premium_user"] == 1
).mean()

p_engaged_given_premium = (
    premium_users["score_views"] >= 3
).mean()

p_engaged = (df["score_views"] >= 3).mean()

bayes_check = (
    p_engaged_given_premium * p_premium
) / p_engaged

# Odds ratio
baseline_odds = p_premium / (1 - p_premium)
engaged_odds = (
    p_premium_given_engaged /
    (1 - p_premium_given_engaged)
)

odds_ratio = engaged_odds / baseline_odds

# ============================================
# PART 3: RANDOM VARIABLE CLASSIFICATION
# ============================================

classifications = {
    "days_active": {
        "type": "discrete",
        "support": "non-negative integers {0,1,2,...}",
        "distribution": "Poisson",
        "justification":
        "Represents counts of active days during a period."
    },

    "score_views": {
        "type": "discrete",
        "support": "non-negative integers {0,1,2,...}",
        "distribution": "Poisson",
        "justification":
        "Count of independent score view events over time."
    },

    "session_minutes": {
        "type": "continuous",
        "support": "positive real numbers (x ≥ 0)",
        "distribution": "Normal",
        "justification":
        "Time spent in sessions can take fractional values and varies continuously."
    },

    "risk_profile": {
        "type": "categorical",
        "support": "{conservative, moderate, aggressive}",
        "distribution": "Categorical",
        "justification":
        "Represents membership in distinct non-numeric categories."
    },

    "premium_user": {
        "type": "binary",
        "support": "{0,1}",
        "distribution": "Bernoulli",
        "justification":
        "User either converts to premium or does not."
    }
}

# ============================================
# VALIDATION CHECKS
# ============================================

assert 0 <= p_premium <= 1
assert 0 <= p_high_engagement <= 1
assert 0 <= p_aggressive <= 1
assert 0 <= p_joint <= 1
assert abs(
    p_premium_given_engaged - bayes_check
) < 0.01
assert odds_ratio > 0
assert all(
    classifications[var]["type"]
    for var in classifications
)

# ============================================
# BUSINESS INTERPRETATION
# ============================================

print("=" * 70)
print("PART 1: BASIC PROBABILITIES")
print("=" * 70)

print(f"Sample Space (premium_user): {sample_space_premium}")

print(f"\nP(premium user): {p_premium:.1%}")
print(
    "  → Interpretation: Approximately "
    f"{p_premium:.1%} of users convert to premium."
)

print(f"\nP(high engagement): {p_high_engagement:.1%}")
print(
    "  → Interpretation: Around "
    f"{p_high_engagement:.1%} of users view scores five or more times."
)

print(f"\nP(aggressive risk profile): {p_aggressive:.1%}")
print(
    "  → Interpretation: About "
    f"{p_aggressive:.1%} of users prefer aggressive investment strategies."
)

print(f"\nJoint probability: {p_joint:.1%}")
print(
    "  → Interpretation: This percentage of users are both highly engaged and premium subscribers."
)

print("\n" + "=" * 70)
print("PART 2: CONDITIONAL PROBABILITY & BAYES")
print("=" * 70)

print(
    f"P(premium | engaged): "
    f"{p_premium_given_engaged:.1%}"
)

print(
    f"P(engaged | premium): "
    f"{p_engaged_given_premium:.1%}"
)

print(
    f"\nBayes verification: "
    f"{bayes_check:.3f} ≈ "
    f"{p_premium_given_engaged:.3f} ✓"
)

print(f"\nOdds Ratio: {odds_ratio:.2f}x")
print(
    "  → Interpretation: Users with at least "
    "three score views are significantly more "
    "likely to become premium users. Product "
    "teams should encourage score interactions "
    "through notifications and personalised recommendations."
)

print("\n" + "=" * 70)
print("PART 3: VARIABLE CLASSIFICATION")
print("=" * 70)

print(
    f"{'Variable':<20}"
    f"{'Type':<15}"
    f"{'Distribution':<15}"
    f"{'Support'}"
)

print("-" * 70)

for var, props in classifications.items():
    print(
        f"{var:<20}"
        f"{props['type']:<15}"
        f"{props['distribution']:<15}"
        f"{props['support']}"
    )

print("=" * 70)

print(
    "\n❓ Why is score_views discrete but "
    "session_minutes continuous?"
)

print(
    "   → Answer: score_views is discrete "
    "because it counts whole events and cannot "
    "take fractional values (e.g., 2.5 views is impossible). "
    "session_minutes is continuous because time can be "
    "measured with arbitrary precision, such as "
    "12.3 or 12.37 minutes."
)
```
