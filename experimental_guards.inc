#include "dart.hpp"

enum class ExperimentalSafetyTrigger { Majority, AnyLoss, ConfidentForecast };

static bool experimentalSafetySearch(int predictedLosses, float actionSoftmax,
                                     ExperimentalSafetyTrigger trigger) {
    if (predictedLosses >= 2) return true;
    if (predictedLosses == 0) return false;
    return trigger == ExperimentalSafetyTrigger::AnyLoss ||
           (trigger == ExperimentalSafetyTrigger::ConfidentForecast && actionSoftmax >= .75f);
}

static bool experimentalDistantDashMelee(const dart::Obs& observation,
                                        const dart::GameInfo& information,
                                        dart::i64 predictedEnemyX, dart::i64 predictedEnemyY,
                                        bool meleeLegal, float stationaryBlindCollision) {
    const auto& self = observation.me();
    const auto& enemy = observation.p[1-observation.seat];
    if (self.st != dart::S_DASH || !meleeLegal || !enemy.vis ||
        observation.d[1-observation.seat].st != dart::D_HAND || stationaryBlindCollision > 0)
        return false;
    const auto& config = information.cfg;
    const auto dx = predictedEnemyX-self.x, dy = predictedEnemyY-self.y;
    const auto travel = enemy.st == dart::S_DASH ? config.dash_v : config.run_v;
    const auto reach = config.slash_reach+config.body_r+2*travel;
    return dx*dx+dy*dy > reach*reach;
}
