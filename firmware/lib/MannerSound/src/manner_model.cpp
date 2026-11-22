#include "manner_model.h"
#include "hgb.h"

#include <cmath>
#include <limits>

bool mannerModelScores(const float features[MANNER_FEATURE_COUNT],
                       double *urineLogit, double *fartLogit)
{
    if (urineLogit) *urineLogit = -std::numeric_limits<double>::infinity();
    if (fartLogit) *fartLogit = -std::numeric_limits<double>::infinity();
    if (!features || !urineLogit || !fartLogit) return false;

    for (unsigned i = 0; i < MANNER_FEATURE_COUNT; ++i) {
        if (!std::isfinite(features[i])) return false;
    }

    *urineLogit = hgb_decision(&HGB_URINE, features);
    *fartLogit = hgb_decision(&HGB_FART, features);
    return true;
}
