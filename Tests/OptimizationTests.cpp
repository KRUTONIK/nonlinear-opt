#include "pch.h"
#include <set>

#include "OptLab/ObjectiveFunctions.h"
#include "OptLab/OptimizationMethods.h"
#include "OptLab/VariantFactory.h"

using namespace Microsoft::VisualStudio::CppUnitTestFramework;

namespace
{
    opt::SolverOptions strictOptions(double eps = 1e-6, int maxIterations = 4000, int restart = 10)
    {
        opt::SolverOptions options;
        options.epsilon = eps;
        options.maxIterations = maxIterations;
        options.restartFrequency = restart;
        options.initialStep = 1.0;
        return options;
    }

    opt::Polynomial10D makeTeacherQuadraticPolynomial()
    {
        return opt::Polynomial10D::parse(
            "x1^2 + x2^2 + x3^2 + x4^2 + x5^2 + x6^2 + x7^2 + x8^2 + x9^2 + x10^2",
            opt::Vector(10, 1.0));
    }

    opt::Polynomial10D makeTeacherCrossPolynomial()
    {
        return opt::Polynomial10D::parse(
            "1*x1^2 + 2*x2^2 + 3*x3^2 + 4*x4^2 + 5*x5^2 + 6*x6^2 + 7*x7^2 + 8*x8^2 + 9*x9^2 + 10*x10^2 "
            "+ 0.5*x1*x2 + 0.5*x2*x3 + 0.5*x3*x4 + 0.5*x4*x5 + 0.5*x5*x6 + 0.5*x6*x7 + 0.5*x7*x8 + 0.5*x8*x9 + 0.5*x9*x10 "
            "- 1*x1 + 1*x2 - 1*x3 + 1*x4 - 1*x5 + 1*x6 - 1*x7 + 1*x8 - 1*x9 + 1*x10",
            opt::Vector(10, -5.0));
    }
}

namespace OptimizationTests
{
    TEST_CLASS(ObjectiveFunctionTests)
    {
    public:
        TEST_METHOD(BuiltinCatalogContainsAllEightFunctions)
        {
            const auto all = opt::createAllBuiltinFunctions();
            Assert::AreEqual<size_t>(8, all.size());

            std::set<std::string> ids;
            for (const auto& f : all)
            {
                ids.insert(f->id());
            }
            Assert::AreEqual<size_t>(8, ids.size());
        }

        TEST_METHOD(KnownMinimaGiveZeroForBoothSphereRosenbrock)
        {
            auto booth = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Booth);
            auto sphere = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Sphere2D);
            auto rosen = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);

            Assert::IsTrue(std::abs(booth->evaluate({1.0, 3.0})) < 1e-12);
            Assert::IsTrue(std::abs(sphere->evaluate({0.0, 0.0})) < 1e-12);
            Assert::IsTrue(std::abs(rosen->evaluate({1.0, 1.0})) < 1e-12);
        }

        TEST_METHOD(HimmelblauGradientIsNearZeroAtKnownMinimum)
        {
            auto himmel = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Himmelblau);
            const auto gradient = himmel->gradient({3.0, 2.0});
            Assert::IsTrue(opt::norm(gradient) < 1e-10);
        }

        TEST_METHOD(HardcodedQuadraticHessiansMatchExpectedMatrices)
        {
            auto booth = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Booth);
            auto sphere = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Sphere2D);
            auto matyas = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Matyas);

            auto hb = booth->hessian({0.5, -1.0});
            auto hs = sphere->hessian({2.0, 3.0});
            auto hm = matyas->hessian({4.0, -5.0});

            Assert::IsTrue(std::abs(hb[0][0] - 10.0) < 1e-12 && std::abs(hb[0][1] - 8.0) < 1e-12);
            Assert::IsTrue(std::abs(hb[1][0] - 8.0) < 1e-12 && std::abs(hb[1][1] - 10.0) < 1e-12);
            Assert::IsTrue(std::abs(hs[0][0] - 2.0) < 1e-12 && std::abs(hs[0][1]) < 1e-12 && std::abs(hs[1][1] - 2.0) < 1e-12);
            Assert::IsTrue(std::abs(hm[0][0] - 0.52) < 1e-12 && std::abs(hm[0][1] + 0.48) < 1e-12);
        }

        TEST_METHOD(PolynomialParserBuildsValidFunction)
        {
            const std::string expr = "2*x1^2 - 3*x1*x2 + 4*x3^4 + 1.5";
            auto poly = opt::Polynomial10D::parse(expr, opt::Vector(10, 0.0));
            Assert::AreEqual(10, poly.dimension());
            const double value = poly.evaluate({1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
            Assert::IsTrue(std::abs(value - (2.0 - 6.0 + 4.0 + 1.5)) < 1e-12);
        }

        TEST_METHOD(PolynomialGradientAndHessianMatchSimpleQuadratic)
        {
            auto poly = opt::Polynomial10D::parse("3*x1^2 + 2*x1*x2 + 5*x2^2", opt::Vector(10, 0.0));
            auto g = poly.gradient({2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
            auto h = poly.hessian({2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});

            Assert::IsTrue(std::abs(g[0] - 10.0) < 1e-12);
            Assert::IsTrue(std::abs(g[1] + 6.0) < 1e-12);
            Assert::IsTrue(std::abs(h[0][0] - 6.0) < 1e-12);
            Assert::IsTrue(std::abs(h[0][1] - 2.0) < 1e-12);
            Assert::IsTrue(std::abs(h[1][0] - 2.0) < 1e-12);
            Assert::IsTrue(std::abs(h[1][1] - 10.0) < 1e-12);
        }
    };

    TEST_CLASS(OptimizerMethodTests)
    {
    public:
        TEST_METHOD(ConjugateGradientConvergesOnVariant14ThreeHumpCamel)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::ThreeHumpCamel);
            auto result = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *function, {1.0, -3.0}, strictOptions(1e-6, 120, 2));

            Assert::IsTrue(result.converged);
            Assert::IsTrue(result.history.size() > 1);
        }

        TEST_METHOD(NewtonFindsSphereMinimumVeryFast)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Sphere2D);
            auto result = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *function, {-3.0, -3.0}, strictOptions(1e-8, 5, 0));

            Assert::IsTrue(result.converged);
            Assert::IsTrue(result.history.size() <= 3);
            Assert::IsTrue(opt::norm(result.finalPoint) < 1e-8);
        }

        TEST_METHOD(PolakRibiereConvergesOnVariant14Rosenbrock)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);
            auto result = opt::Optimizer::run(opt::MethodKind::ConjugateGradientPR, *function, {-3.0, -4.0}, strictOptions(1e-6, 600, 2));

            Assert::IsTrue(result.converged);
            Assert::IsTrue(opt::norm(opt::sub(result.finalPoint, opt::Vector{1.0, 1.0})) < 1e-3);
        }

        TEST_METHOD(BfgsConvergesOnVariant14Rosenbrock)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);
            auto result = opt::Optimizer::run(opt::MethodKind::BFGS, *function, {-3.0, -4.0}, strictOptions(1e-6, 400, 10));

            Assert::IsTrue(result.converged);
            Assert::IsTrue(opt::norm(opt::sub(result.finalPoint, opt::Vector{1.0, 1.0})) < 1e-4);
        }

        TEST_METHOD(AllMethodsConvergeForVariant14Polynomial)
        {
            auto function = opt::createVariant14Polynomial();
            const opt::Vector start = {2.1, -2.6, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

            for (auto method : {opt::MethodKind::ConjugateGradientFR, opt::MethodKind::ConjugateGradientPR, opt::MethodKind::ModifiedNewton, opt::MethodKind::BFGS})
            {
                auto result = opt::Optimizer::run(method, *function, start, strictOptions(1e-4, 2000, 10));
                Assert::IsTrue(result.converged);
                Assert::IsTrue(result.finalGradientNorm < 1e-3);
            }
        }

        TEST_METHOD(StartAtOptimumStopsImmediately)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Sphere2D);
            auto result = opt::Optimizer::run(opt::MethodKind::ConjugateGradientPR, *function, {0.0, 0.0}, strictOptions(1e-8, 50, 0));

            Assert::IsTrue(result.converged);
            Assert::AreEqual<size_t>(1, result.history.size());
        }


        TEST_METHOD(ElapsedMillisecondsAreMeasured)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Sphere2D);
            auto result = opt::Optimizer::run(opt::MethodKind::BFGS, *function, {5.0, 5.0}, strictOptions(1e-6, 100, 2));
            Assert::IsTrue(result.statistics.elapsedMilliseconds >= 0.0);
        }

        TEST_METHOD(ComparisonTableContainsFourRows)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Booth);
            auto table = opt::Optimizer::runAllMethods(*function, {-5.0, -5.0}, strictOptions(1e-6, 100, 2));
            Assert::AreEqual<size_t>(4, table.rows.size());
        }

        TEST_METHOD(CgProducesIterationHistoryAndLambdaValues)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Himmelblau);
            auto result = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *function, {2.0, -2.0}, strictOptions(1e-6, 200, 2));
            Assert::IsTrue(result.history.size() > 1);
            Assert::IsTrue(!std::isnan(result.history[1].lambda));
        }

        TEST_METHOD(PolakRibiereStoresNonNegativeBeta)
        {
            auto function = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);
            auto result = opt::Optimizer::run(opt::MethodKind::ConjugateGradientPR, *function, {-1.2, 1.0}, strictOptions(1e-6, 200, 2));
            Assert::IsTrue(result.history.size() > 1);
            for (const auto& row : result.history)
            {
                if (!std::isnan(row.beta))
                {
                    Assert::IsTrue(row.beta >= -1e-12);
                }
            }
        }

        TEST_METHOD(Trap1RosenbrockFromMinus3Minus4AllMethodsStillConverge)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);
            const auto options = strictOptions(1e-6, 200, 10);

            auto cg = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *f, {-3.0, -4.0}, options);
            auto n = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *f, {-3.0, -4.0}, options);
            auto b = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {-3.0, -4.0}, options);

            Assert::IsTrue(cg.converged);
            Assert::IsTrue(n.converged);
            Assert::IsTrue(b.converged);

            Assert::IsTrue(opt::norm(opt::sub(cg.finalPoint, opt::Vector{ 1.0, 1.0 })) < 1e-3);
            Assert::IsTrue(opt::norm(opt::sub(n.finalPoint, opt::Vector{ 1.0, 1.0 })) < 1e-3);
            Assert::IsTrue(opt::norm(opt::sub(b.finalPoint, opt::Vector{ 1.0, 1.0 })) < 1e-3);
            Assert::IsTrue(n.history.size() <= cg.history.size());
        }

        TEST_METHOD(Trap2HimmelblauNearSaddleDoesNotFreeze)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Himmelblau);
            const auto options = strictOptions(1e-6, 200, 10);

            for (auto method : {opt::MethodKind::ConjugateGradientFR, opt::MethodKind::ConjugateGradientPR, opt::MethodKind::ModifiedNewton, opt::MethodKind::BFGS})
            {
                auto r = opt::Optimizer::run(method, *f, {-0.27, -0.92}, options);
                Assert::IsTrue(r.converged);
                Assert::IsTrue(!r.numericalIssue);
                Assert::IsTrue(!r.lineSearchFailed);
            }
        }

        TEST_METHOD(Trap3RosenbrockFarStartNeedsLineSearchAndConverges)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);
            auto newton = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *f, {-5.0, -5.0}, strictOptions(1e-4, 200, 10));
            auto bfgs = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {-5.0, -5.0}, strictOptions(1e-4, 200, 10));

            Assert::IsTrue(newton.converged);
            Assert::IsTrue(bfgs.converged);
            Assert::IsTrue(opt::norm(opt::sub(newton.finalPoint, opt::Vector{1.0, 1.0})) < 1e-3);
            Assert::IsTrue(opt::norm(opt::sub(bfgs.finalPoint, opt::Vector{1.0, 1.0})) < 1e-2);
        }

        TEST_METHOD(Trap4ThreeHumpCamelDoesNotGiveFalseNanOrFreeze)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::ThreeHumpCamel);
            const auto options = strictOptions(1e-6, 200, 10);

            for (auto method : {opt::MethodKind::ConjugateGradientFR, opt::MethodKind::ConjugateGradientPR, opt::MethodKind::ModifiedNewton, opt::MethodKind::BFGS})
            {
                auto r = opt::Optimizer::run(method, *f, {5.0, 5.0}, options);
                Assert::IsTrue(r.converged);
                Assert::IsTrue(!r.numericalIssue);
                Assert::IsTrue(std::isfinite(r.finalValue));
            }
        }

        TEST_METHOD(Trap5BealeFarStartStaysFiniteAndConverges)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Beale);
            const auto options = strictOptions(1e-6, 500, 10);

            for (auto method : {opt::MethodKind::ConjugateGradientFR, opt::MethodKind::ConjugateGradientPR, opt::MethodKind::ModifiedNewton, opt::MethodKind::BFGS})
            {
                auto r = opt::Optimizer::run(method, *f, {10.0, 10.0}, options);
                Assert::IsTrue(r.converged);
                Assert::IsTrue(!r.numericalIssue);
                Assert::IsTrue(std::isfinite(r.finalValue));
                Assert::IsTrue(opt::norm(opt::sub(r.finalPoint, opt::Vector{3.0, 0.5})) < 1e-2);
            }
        }

        TEST_METHOD(Trap6HimmelblauAtOneOneConvergesToThreeTwoWithDifferentSpeeds)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Himmelblau);
            const auto options = strictOptions(1e-8, 200, 2);

            auto cg = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *f, {1.0, 1.0}, options);
            auto n = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *f, {1.0, 1.0}, options);
            auto b = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {1.0, 1.0}, options);

            for (const auto* r : {&cg, &n, &b})
            {
                Assert::IsTrue(r->converged);
                Assert::IsTrue(opt::norm(opt::sub(r->finalPoint, opt::Vector{3.0, 2.0})) < 5e-4);
            }
            Assert::IsTrue(n.history.size() <= cg.history.size());
        }

        TEST_METHOD(Trap7ReferenceRosenbrockAllMethodsConvergeAndCgIsSlowest)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Rosenbrock);
            const auto options = strictOptions(1e-8, 200, 2);

            auto cg = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *f, {-1.2, 1.0}, options);
            auto n = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *f, {-1.2, 1.0}, options);
            auto b = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {-1.2, 1.0}, options);

            Assert::IsTrue(cg.converged);
            Assert::IsTrue(n.converged);
            Assert::IsTrue(b.converged);
            Assert::IsTrue(cg.history.size() > n.history.size());
            Assert::IsTrue(cg.history.size() >= b.history.size());
        }

        TEST_METHOD(Trap8HimmelblauDifferentStartsReachDifferentKnownMinima)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Himmelblau);
            auto r1 = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {-4.0, -4.0}, strictOptions(1e-6, 200, 2));
            auto r2 = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {-1.0, 0.0}, strictOptions(1e-6, 200, 2));

            Assert::IsTrue(r1.converged);
            Assert::IsTrue(r2.converged);
            Assert::IsTrue(opt::norm(opt::sub(r1.finalPoint, opt::Vector{-3.779310253, -3.283185991})) < 5e-3);
            Assert::IsTrue(opt::norm(opt::sub(r2.finalPoint, r1.finalPoint)) > 1.0);
        }

        TEST_METHOD(Trap9TeacherQuadraticPolynomialNewtonFinishesInOneStep)
        {
            auto poly = makeTeacherQuadraticPolynomial();
            const opt::Vector start(10, 10.0);

            auto newton = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, poly, start, strictOptions(1e-4, 10, 10));
            auto cg = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, poly, start, strictOptions(1e-4, 20, 10));
            auto b = opt::Optimizer::run(opt::MethodKind::BFGS, poly, start, strictOptions(1e-4, 20, 10));

            Assert::IsTrue(newton.converged);
            Assert::IsTrue(newton.history.size() <= 2);
            Assert::IsTrue(cg.converged);
            Assert::IsTrue(cg.history.size() <= 11);
            Assert::IsTrue(b.converged);
            Assert::IsTrue(b.history.size() <= 11);
        }

        TEST_METHOD(Trap10MatyasIsEasyForAllMethods)
        {
            auto f = opt::createBuiltinFunction(opt::BuiltinFunctionKind::Matyas);
            const auto options = strictOptions(1e-10, 20, 2);

            auto cg = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *f, {10.0, 10.0}, options);
            auto n = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *f, {10.0, 10.0}, options);
            auto b = opt::Optimizer::run(opt::MethodKind::BFGS, *f, {10.0, 10.0}, options);

            Assert::IsTrue(cg.converged);
            Assert::IsTrue(n.converged);
            Assert::IsTrue(b.converged);
            Assert::IsTrue(cg.history.size() < 5);
            Assert::IsTrue(n.history.size() < 5);
            Assert::IsTrue(b.history.size() < 5);
        }

        TEST_METHOD(TeacherCrossPolynomialConvergesAndVariantHighDegreePolynomialStaysFinite)
        {
            auto cross = makeTeacherCrossPolynomial();
            auto quadraticNewton = opt::Optimizer::run(opt::MethodKind::ModifiedNewton, cross, opt::Vector(10, -5.0), strictOptions(1e-6, 50, 10));
            auto quadraticBfgs = opt::Optimizer::run(opt::MethodKind::BFGS, cross, opt::Vector(10, -5.0), strictOptions(1e-6, 50, 10));
            auto quadraticCg = opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, cross, opt::Vector(10, -5.0), strictOptions(1e-6, 50, 10));

            Assert::IsTrue(quadraticNewton.converged);
            Assert::IsTrue(quadraticNewton.history.size() <= 2);
            Assert::IsTrue(quadraticBfgs.converged);
            Assert::IsTrue(quadraticCg.converged);

            auto variantPoly = opt::createVariant14Polynomial();
            auto robust = opt::Optimizer::run(opt::MethodKind::BFGS, *variantPoly, opt::Vector(10, 0.0), strictOptions(1e-4, 1000, 10));
            Assert::IsTrue(!robust.numericalIssue);
            Assert::IsTrue(std::isfinite(robust.finalValue));
        }
    };
}
