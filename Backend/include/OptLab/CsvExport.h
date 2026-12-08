#pragma once

#include "OptLab/OptimizationMethods.h"

#include <string>

namespace opt
{
    std::string buildIterationCsv(const OptimizationResult& result);
    std::string buildComparisonCsv(const ComparisonTable& table);
}
