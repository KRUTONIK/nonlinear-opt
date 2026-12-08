#pragma once

#include "OptLab/ObjectiveFunctions.h"

#include <memory>
#include <string>
#include <vector>

namespace opt
{
    struct VariantFunctionPreset
    {
        std::shared_ptr<ObjectiveFunction> function;
        Vector start;
    };

    std::vector<VariantFunctionPreset> createVariant14Presets();
    std::shared_ptr<ObjectiveFunction> createVariant14Polynomial();
    std::string buildVariant14Description();
}
