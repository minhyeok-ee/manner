#ifndef MANNER_MODEL_H
#define MANNER_MODEL_H

// The feature extractor supplies the same 126 raw float32 features as training.
// StandardScaler is already folded into the generated tree thresholds.
static constexpr unsigned MANNER_FEATURE_COUNT = 126;
static constexpr double MANNER_URINE_THRESHOLD = -0.19633971325388572;
static constexpr double MANNER_FART_THRESHOLD = 3.178053830347945;

// Scores are decision_function logits. A raw hit is score >= its threshold.
// Invalid inputs return false and set each provided score to negative infinity.
bool mannerModelScores(const float features[MANNER_FEATURE_COUNT],
                       double *urineLogit, double *fartLogit);

#endif
