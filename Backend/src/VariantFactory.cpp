#include "OptLab/VariantFactory.h"

namespace opt
{
    std::vector<VariantFunctionPreset> createVariant14Presets()
    {
        return {
            { createBuiltinFunction(BuiltinFunctionKind::ThreeHumpCamel), { 1.0, -3.0 } },
            { createBuiltinFunction(BuiltinFunctionKind::Beale), { 0.5, 0.5 } },
            { createBuiltinFunction(BuiltinFunctionKind::Himmelblau), { 2.0, -2.0 } },
            { createBuiltinFunction(BuiltinFunctionKind::Rosenbrock), { -3.0, -4.0 } },
            { std::make_shared<Polynomial10D>(Polynomial10D::createVariant14Default()), { 2.1, -2.6, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 } }
        };
    }

    std::shared_ptr<ObjectiveFunction> createVariant14Polynomial()
    {
        return std::make_shared<Polynomial10D>(Polynomial10D::createVariant14Default());
    }

    std::string buildVariant14Description()
    {
        return
            "Вариант 14:\n"
            "  Трёхгорбый верблюд, x0 = (1, -3)\n"
            "  Beale, x0 = (0.5, 0.5)\n"
            "  Himmelblau, x0 = (2, -2)\n"
            "  Rosenbrock, x0 = (-3, -4)\n"
            "  Полином 10D, x0 = (2.1, -2.6, -0.4, 0, ..., 0)\n";
    }
}
