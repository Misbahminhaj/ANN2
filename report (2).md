# ANN-Based Student Performance Evaluator
## Final Report — Task 11

---

## 1. What is an ANN in Your Own Words?

An Artificial Neural Network (ANN) is a machine learning model that
learns patterns from data by mimicking the way biological neurons
work. At its core, it is a chain of mathematical functions.

You feed it numbers as input. Each number passes through several
layers of "neurons". Each neuron multiplies its inputs by learned
weights, sums them up, and passes the result through an activation
function. After seeing thousands of examples (student records in our
case), the network adjusts its internal weights using an algorithm
called backpropagation so that it makes fewer mistakes over time.

The end result is a model that has "memorised patterns" from data and
can generalise them to new, unseen examples.

---

## 2. What Function Did the Model Learn?

The ANN learned to approximate:

    f(attendance, assignment, quiz, mid, study_hours) → P(Pass)

Specifically, it learned that higher attendance, better quiz/mid
scores, more study hours, and stronger assignments jointly indicate
a higher probability of passing. The network does NOT store explicit
rules like "if attendance > 75 then pass". Instead, it encodes these
relationships as ~6,000 floating-point weight values spread across
two hidden layers (64 and 32 neurons).

---

## 3. How Does Your System Evaluate a New Student?

1. The new student's 5 feature values are collected (attendance,
   assignment, quiz, mid, study_hours).

2. These raw values are scaled using the SAVED StandardScaler (same
   transformation applied during training) to get z-scores.

3. The scaled vector is passed forward through the ANN:
   Input → 64 ReLU neurons → 32 ReLU neurons → Softmax output.

4. The output is a probability vector [P(Fail), P(Pass)].

5. The class with higher probability is returned as the prediction,
   along with a confidence score and weak-area analysis.

---

## 4. Why is Scaling Important?

ANN training relies on gradient descent — an iterative process of
computing partial derivatives and adjusting weights. When features
have vastly different magnitudes (e.g., study_hours: 1–15 vs.
attendance: 30–100), the loss surface becomes elongated and skewed.
This causes the gradient to oscillate in large steps for
high-magnitude features and tiny steps for small-magnitude ones,
slowing convergence dramatically or causing it to miss the optimal
weights entirely.

StandardScaler transforms every feature to have:
  - Mean = 0
  - Standard Deviation = 1

This creates a balanced, spherical loss surface where gradient
descent converges smoothly and quickly.

---

## 5. What Are the Limitations of This Model?

| Limitation | Explanation |
|------------|-------------|
| Synthetic Data | Trained on 600 artificially generated records. Real-world student behaviour is more complex and noisy. |
| Binary Output | Only predicts Pass/Fail. Nuanced performance (e.g., 55% vs 95%) is not captured. |
| Feature Gaps | Ignores important real-world factors: student motivation, socioeconomic background, teacher quality, family support. |
| Small Dataset | 480 training examples may cause overfitting in more complex architectures. |
| No Temporal Patterns | Treats each student as a static snapshot; does not model improvement trends over time. |
| Black-Box | ANN weights are not interpretable — we cannot easily explain WHY a student is predicted to fail. |
| Distribution Shift | If future students have different score distributions than the training set, accuracy will degrade. |

---

## Model Performance Summary

- **Architecture**: 5 → 64 → 32 → 1 (ReLU, Adam optimiser)
- **Training Samples**: 480 (80%)
- **Test Samples**: 120 (20%)
- **Test Accuracy**: **82.5%**
- **Precision (Pass)**: 86%
- **Recall (Pass)**: 80%
- **F1-Score**: 0.83

The confusion matrix shows the model correctly classifies 99 out of
120 test students, making 8 false positive errors (predicted Pass,
was Fail) and 13 false negative errors (predicted Fail, was Pass).
