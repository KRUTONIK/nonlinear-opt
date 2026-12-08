#pragma once

#include "OptLab/ObjectiveFunctions.h"

#include <limits>
#include <string>
#include <vector>

namespace opt
{
    enum class MethodKind
    {
        ConjugateGradientFR,
        ConjugateGradientPR,
        ModifiedNewton,
        BFGS
    };

    struct SolverOptions
    {
        double epsilon = 1e-3;
        double initialStep = 1.0;
        double armijoC1 = 1e-4;
        double backtrackingFactor = 0.5;
        int maxLineSearchSteps = 30;
        int maxIterations = 500;
        int restartFrequency = 0;
        double hessianRegularizationStart = 1e-6;
        int maxRegularizationSteps = 10;
    };

    struct IterationRecord
    {
        int iteration = 0;
        Vector x;
        double fx = 0.0;
        double gradNorm = 0.0;
        double lambda = std::numeric_limits<double>::quiet_NaN();
        double beta = std::numeric_limits<double>::quiet_NaN();
        std::string note;
    };

    struct RunStatistics
    {
        int functionEvaluations = 0;
        int gradientEvaluations = 0;
        int hessianEvaluations = 0;
        double elapsedMilliseconds = 0.0;
    };

    struct OptimizationResult
    {
        MethodKind method = MethodKind::ConjugateGradientFR;
        std::string methodName;
        Vector startPoint;
        Vector finalPoint;
        double finalValue = 0.0;
        double finalGradientNorm = 0.0;
        bool converged = false;
        bool lineSearchFailed = false;
        bool numericalIssue = false;
        std::string message;
        RunStatistics statistics;
        std::vector<IterationRecord> history;
    };

    struct ComparisonRow
    {
        std::string methodName;
        int iterations = 0;
        int functionEvaluations = 0;
        int gradientEvaluations = 0;
        int hessianEvaluations = 0;
        double finalValue = 0.0;
        double finalGradientNorm = 0.0;
        double elapsedMilliseconds = 0.0;
        Vector finalPoint;
        double distanceToReference = std::numeric_limits<double>::quiet_NaN();
        bool converged = false;
    };

    struct ComparisonTable
    {
        std::string functionName;
        std::vector<ComparisonRow> rows;
        Vector referencePoint;
    };

    class Optimizer
    {
    public:
        static OptimizationResult run(MethodKind method, const ObjectiveFunction& function, const Vector& start, const SolverOptions& options);
        static ComparisonTable runAllMethods(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options);
        static std::string methodName(MethodKind method);
    };
}
