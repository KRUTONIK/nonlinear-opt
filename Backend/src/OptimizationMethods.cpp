#include "OptLab/OptimizationMethods.h"

#include <chrono>
#include <cmath>
#include "OptLab/MathUtils.h"
#include <algorithm>

namespace
{
    using namespace opt;

    class EvaluationContext
    {
    public:
        explicit EvaluationContext(const ObjectiveFunction& function) : function_(function) {}

        double evaluate(const Vector& x) { ++statistics.functionEvaluations; return function_.evaluate(x); }
        Vector gradient(const Vector& x) { ++statistics.gradientEvaluations; return function_.gradient(x); }
        Matrix hessian(const Vector& x) { ++statistics.hessianEvaluations; return function_.hessian(x); }

        RunStatistics statistics;
    private:
        const ObjectiveFunction& function_;
    };

    struct LineSearchResult
    {
        bool success = false;
        double lambda = 0.0;
        double value = 0.0;
    };

    double phi(EvaluationContext& context, const Vector& x, const Vector& d, double lambda)
    {
        return context.evaluate(add(x, scale(d, lambda)));
    }

    LineSearchResult exactLineSearch1D(EvaluationContext& context, const Vector& x, double fx, const Vector& d, const SolverOptions& options)
    {
        double left = 0.0;
        double right = std::max(options.initialStep, 1e-6);
        double fLeft = fx;
        double fRight = phi(context, x, d, right);

        int tries = 0;
        while (fRight >= fLeft && tries < options.maxLineSearchSteps)
        {
            right *= 0.5;
            if (right < 1e-12)
            {
                break;
            }
            fRight = phi(context, x, d, right);
            ++tries;
        }

        if (!(fRight < fLeft))
        {
            return {};
        }

        double middle = right;
        double fMiddle = fRight;
        right *= 2.0;
        double fFar = phi(context, x, d, right);
        while (fFar < fMiddle && tries < options.maxLineSearchSteps)
        {
            left = middle;
            fLeft = fMiddle;
            middle = right;
            fMiddle = fFar;
            right *= 2.0;
            fFar = phi(context, x, d, right);
            ++tries;
        }

        const double gr = 0.6180339887498948482;
        double a = left;
        double b = right;
        double c = b - gr * (b - a);
        double dPoint = a + gr * (b - a);
        double fc = phi(context, x, d, c);
        double fd = phi(context, x, d, dPoint);
        for (int i = 0; i < 40; ++i)
        {
            if (fc < fd)
            {
                b = dPoint;
                dPoint = c;
                fd = fc;
                c = b - gr * (b - a);
                fc = phi(context, x, d, c);
            }
            else
            {
                a = c;
                c = dPoint;
                fc = fd;
                dPoint = a + gr * (b - a);
                fd = phi(context, x, d, dPoint);
            }
        }

        if (fc < fd)
        {
            return {true, c, fc};
        }
        return {true, dPoint, fd};
    }

    LineSearchResult backtrackingArmijo(EvaluationContext& context, const Vector& x, double fx, const Vector& g, const Vector& d, const SolverOptions& options)
    {
        const double dd = dot(g, d);
        if (!(dd < 0.0))
        {
            return {};
        }

        double lambda = std::max(options.initialStep, 1e-8);
        for (int i = 0; i < options.maxLineSearchSteps; ++i)
        {
            const Vector candidate = add(x, scale(d, lambda));
            const double value = context.evaluate(candidate);
            if (value <= fx + options.armijoC1 * lambda * dd)
            {
                return {true, lambda, value};
            }
            lambda *= options.backtrackingFactor;
        }
        return {};
    }

    IterationRecord makeRecord(int k, const Vector& x, double fx, double gradNorm, double lambda, double beta, const std::string& note)
    {
        IterationRecord record;
        record.iteration = k;
        record.x = x;
        record.fx = fx;
        record.gradNorm = gradNorm;
        record.lambda = lambda;
        record.beta = beta;
        record.note = note;
        return record;
    }

    bool finiteVector(const Vector& x)
    {
        for (double value : x)
        {
            if (!std::isfinite(value))
            {
                return false;
            }
        }
        return true;
    }

    Matrix addDiagonal(const Matrix& a, double value)
    {
        Matrix result = a;
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            result[i][i] += value;
        }
        return result;
    }

    std::pair<Vector, std::string> modifiedNewtonDirection(const Matrix& hessian, const Vector& gradient, const SolverOptions& options)
    {
        Matrix lower;
        double tau = 0.0;
        Matrix candidate = hessian;
        for (int attempt = 0; attempt <= options.maxRegularizationSteps; ++attempt)
        {
            if (tryCholesky(candidate, lower))
            {
                return {solveWithCholesky(lower, scale(gradient, -1.0)), tau > 0.0 ? ("tau=" + std::to_string(tau)) : ""};
            }
            tau = tau == 0.0 ? options.hessianRegularizationStart : tau * 10.0;
            candidate = addDiagonal(hessian, tau);
        }
        throw std::runtime_error("Unable to regularize Hessian");
    }

    double computeBetaFR(const Vector& gNew, const Vector& g)
    {
        return squaredNorm(gNew) / std::max(squaredNorm(g), kTiny);
    }

    double computeBetaPR(const Vector& gNew, const Vector& g)
    {
        const Vector y = sub(gNew, g);
        const double beta = dot(gNew, y) / std::max(squaredNorm(g), kTiny);
        return std::max(0.0, beta);
    }

    OptimizationResult runCgGeneric(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options, MethodKind method)
    {
        EvaluationContext context(function);
        OptimizationResult result;
        result.method = method;
        result.methodName = Optimizer::methodName(result.method);
        result.startPoint = start;

        const auto t0 = std::chrono::steady_clock::now();
        Vector x = start;
        double fx = context.evaluate(x);
        Vector g = context.gradient(x);
        double gNorm = norm(g);
        Vector d = scale(g, -1.0);
        result.history.push_back(makeRecord(0, x, fx, gNorm, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(), "start"));

        for (int k = 0; k < options.maxIterations; ++k)
        {
            if (gNorm < options.epsilon)
            {
                result.converged = true;
                result.message = "||grad|| < epsilon";
                break;
            }

            if (!(dot(g, d) < 0.0))
            {
                d = scale(g, -1.0);
            }

            auto ls = exactLineSearch1D(context, x, fx, d, options);
            if (!ls.success) ls = backtrackingArmijo(context, x, fx, g, d, options);
            if (!ls.success)
            {
                result.lineSearchFailed = true;
                result.message = "Armijo failed";
                break;
            }

            const Vector xNew = add(x, scale(d, ls.lambda));
            const Vector gNew = context.gradient(xNew);
            const double gNewNorm = norm(gNew);
            double beta = method == MethodKind::ConjugateGradientPR ? computeBetaPR(gNew, g) : computeBetaFR(gNew, g);
            std::string note;
            if (method == MethodKind::ConjugateGradientPR && beta == 0.0)
            {
                note = "PR+: beta=max(beta,0)";
            }
            if (options.restartFrequency > 0 && ((k + 1) % options.restartFrequency == 0))
            {
                beta = 0.0;
                note = note.empty() ? "restart" : (note + "; restart");
            }

            Vector dNew = add(scale(gNew, -1.0), scale(d, beta));
            if (!(dot(gNew, dNew) < 0.0))
            {
                dNew = scale(gNew, -1.0);
                beta = 0.0;
                note = note.empty() ? "fallback to -grad" : (note + "; fallback to -grad");
            }

            x = xNew;
            fx = ls.value;
            g = gNew;
            gNorm = gNewNorm;
            d = dNew;
            result.history.push_back(makeRecord(k + 1, x, fx, gNorm, ls.lambda, beta, note));

            if (!std::isfinite(fx) || !finiteVector(x))
            {
                result.numericalIssue = true;
                result.message = "Numerical issue";
                break;
            }
        }

        if (!result.converged && !result.lineSearchFailed && !result.numericalIssue && gNorm < options.epsilon)
        {
            result.converged = true;
            result.message = "||grad|| < epsilon";
        }

        const auto t1 = std::chrono::steady_clock::now();
        result.finalPoint = x;
        result.finalValue = fx;
        result.finalGradientNorm = gNorm;
        result.statistics = context.statistics;
        result.statistics.elapsedMilliseconds = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!result.converged && result.message.empty()) result.message = "Max iterations";
        return result;
    }
    OptimizationResult runCg(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options)
    {
        return runCgGeneric(function, start, options, MethodKind::ConjugateGradientFR);
    }

    OptimizationResult runCgPr(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options)
    {
        return runCgGeneric(function, start, options, MethodKind::ConjugateGradientPR);
    }

    OptimizationResult runNewton(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options)
    {
        EvaluationContext context(function);
        OptimizationResult result;
        result.method = MethodKind::ModifiedNewton;
        result.methodName = Optimizer::methodName(result.method);
        result.startPoint = start;

        const auto t0 = std::chrono::steady_clock::now();
        Vector x = start;
        double fx = context.evaluate(x);
        Vector g = context.gradient(x);
        double gNorm = norm(g);
        result.history.push_back(makeRecord(0, x, fx, gNorm, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(), "start"));

        for (int k = 0; k < options.maxIterations; ++k)
        {
            if (gNorm < options.epsilon)
            {
                result.converged = true;
                result.message = "||grad|| < epsilon";
                break;
            }

            Vector d;
            std::string note;
            try
            {
                const auto dir = modifiedNewtonDirection(context.hessian(x), g, options);
                d = dir.first;
                note = dir.second;
            }
            catch (...)
            {
                d = scale(g, -1.0);
                note = "fallback to -grad";
            }

            if (!(dot(g, d) < 0.0))
            {
                d = scale(g, -1.0);
                note = "direction fixed";
            }

            auto ls = exactLineSearch1D(context, x, fx, d, options);
            if (!ls.success) ls = backtrackingArmijo(context, x, fx, g, d, options);
            if (!ls.success)
            {
                result.lineSearchFailed = true;
                result.message = "Armijo failed";
                break;
            }

            x = add(x, scale(d, ls.lambda));
            fx = ls.value;
            g = context.gradient(x);
            gNorm = norm(g);
            result.history.push_back(makeRecord(k + 1, x, fx, gNorm, ls.lambda, std::numeric_limits<double>::quiet_NaN(), note));

            if (!std::isfinite(fx) || !finiteVector(x))
            {
                result.numericalIssue = true;
                result.message = "Numerical issue";
                break;
            }
        }

        if (!result.converged && !result.lineSearchFailed && !result.numericalIssue && gNorm < options.epsilon)
        {
            result.converged = true;
            result.message = "||grad|| < epsilon";
        }

        const auto t1 = std::chrono::steady_clock::now();
        result.finalPoint = x;
        result.finalValue = fx;
        result.finalGradientNorm = gNorm;
        result.statistics = context.statistics;
        result.statistics.elapsedMilliseconds = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!result.converged && result.message.empty()) result.message = "Max iterations";
        return result;
    }

    OptimizationResult runBfgsImpl(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options)
    {
        EvaluationContext context(function);
        OptimizationResult result;
        result.method = MethodKind::BFGS;
        result.methodName = Optimizer::methodName(result.method);
        result.startPoint = start;

        const auto t0 = std::chrono::steady_clock::now();

        Vector x = start;
        double fx = context.evaluate(x);
        Vector g = context.gradient(x);
        double gNorm = norm(g);

        Matrix b = identity(x.size());

        result.history.push_back(
            makeRecord(
                0,
                x,
                fx,
                gNorm,
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::quiet_NaN(),
                "start"));

        for (int k = 0; k < options.maxIterations; ++k)
        {
            if (gNorm < options.epsilon)
            {
                result.converged = true;
                result.message = "||grad|| < epsilon";
                break;
            }

            std::string note;

            Vector d = scale(matVec(b, g), -1.0);

            if (!(dot(g, d) < 0.0))
            {
                b = identity(x.size());
                d = scale(g, -1.0);
                note = "reset B / fallback to -grad";
            }

            auto ls = exactLineSearch1D(context, x, fx, d, options);
            if (!ls.success)
            {
                ls = backtrackingArmijo(context, x, fx, g, d, options);
            }

            if (!ls.success)
            {
                result.lineSearchFailed = true;
                result.message = "Armijo failed";
                break;
            }

            const Vector xNew = add(x, scale(d, ls.lambda));
            const Vector gNew = context.gradient(xNew);
            const double gNewNorm = norm(gNew);

            const Vector s = sub(xNew, x);
            const Vector y = sub(gNew, g);
            const double ys = dot(y, s);

            if (ys > kTiny)
            {
                const double rho = 1.0 / ys;

                const Matrix I = identity(x.size());
                const Matrix syT = outer(s, y);
                const Matrix ysT = outer(y, s);
                const Matrix ssT = outer(s, s);

                Matrix left = sub(I, scale(syT, rho));
                Matrix right = sub(I, scale(ysT, rho));

                b = add(matMul(matMul(left, b), right), scale(ssT, rho));
            }
            else
            {
                b = identity(x.size());
                note = "reset B";
            }

            x = xNew;
            fx = ls.value;
            g = gNew;
            gNorm = gNewNorm;

            result.history.push_back(
                makeRecord(
                    k + 1,
                    x,
                    fx,
                    gNorm,
                    ls.lambda,
                    std::numeric_limits<double>::quiet_NaN(),
                    note));

            if (!std::isfinite(fx) || !finiteVector(x))
            {
                result.numericalIssue = true;
                result.message = "Numerical issue";
                break;
            }
        }

        if (!result.converged && !result.lineSearchFailed && !result.numericalIssue && gNorm < options.epsilon)
        {
            result.converged = true;
            result.message = "||grad|| < epsilon";
        }

        const auto t1 = std::chrono::steady_clock::now();

        result.finalPoint = x;
        result.finalValue = fx;
        result.finalGradientNorm = gNorm;
        result.statistics = context.statistics;
        result.statistics.elapsedMilliseconds =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!result.converged && result.message.empty())
        {
            result.message = "Max iterations";
        }

        return result;
    }
}

namespace opt
{
    OptimizationResult Optimizer::run(MethodKind method, const ObjectiveFunction& function, const Vector& start, const SolverOptions& options)
    {
        switch (method)
        {
        case MethodKind::ConjugateGradientFR: return runCg(function, start, options);
        case MethodKind::ConjugateGradientPR: return runCgPr(function, start, options);
        case MethodKind::ModifiedNewton: return runNewton(function, start, options);
        case MethodKind::BFGS: return runBfgsImpl(function, start, options);
        }
        throw std::logic_error("Unknown method");
    }

    ComparisonTable Optimizer::runAllMethods(const ObjectiveFunction& function, const Vector& start, const SolverOptions& options)
    {
        ComparisonTable table;
        table.functionName = function.name();
        if (!function.knownMinimizers().empty())
        {
            table.referencePoint = function.knownMinimizers().front();
        }

        for (MethodKind method : {MethodKind::ConjugateGradientFR, MethodKind::ConjugateGradientPR, MethodKind::ModifiedNewton, MethodKind::BFGS})
        {
            const auto result = run(method, function, start, options);
            ComparisonRow row;
            row.methodName = result.methodName;
            row.iterations = static_cast<int>(result.history.size()) - 1;
            row.functionEvaluations = result.statistics.functionEvaluations;
            row.gradientEvaluations = result.statistics.gradientEvaluations;
            row.hessianEvaluations = result.statistics.hessianEvaluations;
            row.finalValue = result.finalValue;
            row.finalGradientNorm = result.finalGradientNorm;
            row.elapsedMilliseconds = result.statistics.elapsedMilliseconds;
            row.finalPoint = result.finalPoint;
            row.converged = result.converged;
            if (!table.referencePoint.empty())
            {
                row.distanceToReference = norm(sub(row.finalPoint, table.referencePoint));
            }
            table.rows.push_back(row);
        }

        return table;
    }

    std::string Optimizer::methodName(MethodKind method)
    {
        switch (method)
        {
        case MethodKind::ConjugateGradientFR: return "CG (Флетчер–Ривз)";
        case MethodKind::ConjugateGradientPR: return "CG (Полак–Рибьер)";
        case MethodKind::ModifiedNewton: return "Ньютон (модифицированный)";
        case MethodKind::BFGS: return "BFGS";
        }
        return "Unknown";
    }
}
