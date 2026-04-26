"""
predict.py
==========
Task 7 — Reusable evaluation function for new students.
Load saved model + scaler and expose evaluate_student().
"""

import joblib
import numpy as np


# Load once at module import
_ann    = joblib.load('model.joblib')
_scaler = joblib.load('scaler.joblib')


def evaluate_student(attendance: float,
                     assignment: float,
                     quiz: float,
                     mid: float,
                     study_hours: float) -> dict:
    """
    Predict pass/fail result for a new student.

    Parameters
    ----------
    attendance   : float — % attendance (0–100)
    assignment   : float — assignment score (0–100)
    quiz         : float — quiz score (0–100)
    mid          : float — mid-term score (0–100)
    study_hours  : float — weekly study hours (1–15)

    Returns
    -------
    dict with keys:
        result        : int   — 0 (Fail) or 1 (Pass)
        label         : str   — 'Pass' or 'Fail'
        probability   : float — confidence for predicted class
        interpretation: str   — human-readable explanation
    """
    # Build feature vector
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])

    # Apply SAME scaling used during training
    features_scaled = _scaler.transform(features)

    # Predict class and probability
    predicted_class = int(_ann.predict(features_scaled)[0])
    probabilities   = _ann.predict_proba(features_scaled)[0]
    confidence      = float(probabilities[predicted_class])

    label = "Pass" if predicted_class == 1 else "Fail"

    # Build interpretation message
    weak_areas = []
    if attendance < 60:
        weak_areas.append(f"low attendance ({attendance:.0f}%)")
    if assignment < 50:
        weak_areas.append(f"weak assignments ({assignment:.0f}/100)")
    if quiz < 50:
        weak_areas.append(f"low quiz score ({quiz:.0f}/100)")
    if mid < 50:
        weak_areas.append(f"low mid-term score ({mid:.0f}/100)")
    if study_hours < 5:
        weak_areas.append(f"insufficient study hours ({study_hours:.0f}/week)")

    if predicted_class == 1:
        interp = f"✅ Student is predicted to PASS with {confidence*100:.1f}% confidence."
        if weak_areas:
            interp += f"\n⚠️  Note: Some weak areas detected — {', '.join(weak_areas)}."
    else:
        interp = f"❌ Student is predicted to FAIL with {confidence*100:.1f}% confidence."
        if weak_areas:
            interp += f"\n⚠️  Key issues: {', '.join(weak_areas)}."
        else:
            interp += "\n💡 Consider improving overall performance across all subjects."

    return {
        "result":         predicted_class,
        "label":          label,
        "probability":    round(confidence, 4),
        "interpretation": interp,
    }


# ── Quick CLI demo when run directly ─────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  STUDENT PERFORMANCE EVALUATOR — Command-Line Demo")
    print("=" * 55)

    test_students = [
        {"name": "Student A (likely pass)", "attendance": 90, "assignment": 85, "quiz": 80, "mid": 75, "study_hours": 10},
        {"name": "Student B (borderline)",  "attendance": 60, "assignment": 55, "quiz": 50, "mid": 48, "study_hours": 5},
        {"name": "Student C (likely fail)", "attendance": 40, "assignment": 30, "quiz": 25, "mid": 30, "study_hours": 2},
    ]

    for s in test_students:
        print(f"\n🎓 {s['name']}")
        print(f"   Inputs → attendance={s['attendance']}, assignment={s['assignment']}, "
              f"quiz={s['quiz']}, mid={s['mid']}, study_hours={s['study_hours']}")
        result = evaluate_student(
            s['attendance'], s['assignment'], s['quiz'], s['mid'], s['study_hours']
        )
        print(f"   Prediction : {result['label']}  (confidence: {result['probability']*100:.1f}%)")
        print(f"   {result['interpretation']}")

    # Interactive mode
    print("\n" + "=" * 55)
    print("  INTERACTIVE PREDICTION")
    print("=" * 55)
    try:
        att = float(input("Attendance   (0-100) : "))
        asg = float(input("Assignment   (0-100) : "))
        qz  = float(input("Quiz         (0-100) : "))
        md  = float(input("Mid-term     (0-100) : "))
        sh  = float(input("Study hours/week     : "))

        res = evaluate_student(att, asg, qz, md, sh)
        print(f"\n{'='*40}")
        print(f"  RESULT : {res['label']}")
        print(f"  {res['interpretation']}")
        print(f"{'='*40}")
    except (ValueError, EOFError):
        print("\n(Skipped interactive input)")
