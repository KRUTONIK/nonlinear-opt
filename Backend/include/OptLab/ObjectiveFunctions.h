#pragma once

#include "OptLab/MathUtils.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace opt
{
    struct PlotBounds
    {
        double xMin = -5.0;
        double xMax = 5.0;
        double yMin = -5.0;
        double yMax = 5.0;
    };

    class ObjectiveFunction
    {
    public:
        virtual ~ObjectiveFunction() = default;

        virtual std::string id() const = 0;
        virtual std::string name() const = 0;
        virtual int dimension() const = 0;
        virtual double evaluate(const Vector& x) const = 0;
        virtual Vector gradient(const Vector& x) const = 0;
        virtual Matrix hessian(const Vector& x) const = 0;
        virtual Vector defaultStart() const = 0;
        virtual PlotBounds defaultPlotBounds() const = 0;
        virtual std::vector<Vector> knownMinimizers() const = 0;
        virtual double knownMinimumValue() const = 0;
        virtual bool isTwoDimensional() const = 0;
        virtual std::pair<int, int> defaultSectionPair() const = 0;
        virtual Vector defaultSectionAnchor() const = 0;
        virtual std::string description() const = 0;
    };

    enum class BuiltinFunctionKind
    {
        Himmelblau,
        Rosenbrock,
        Booth,
        Beale,
        Matyas,
        ThreeHumpCamel,
        Sphere2D,
        Rastrigin2D
    };

    class BuiltinFunction final : public ObjectiveFunction
    {
    public:
        explicit BuiltinFunction(BuiltinFunctionKind kind);

        std::string id() const override;
        std::string name() const override;
        int dimension() const override;
        double evaluate(const Vector& x) const override;
        Vector gradient(const Vector& x) const override;
        Matrix hessian(const Vector& x) const override;
        Vector defaultStart() const override;
        PlotBounds defaultPlotBounds() const override;
        std::vector<Vector> knownMinimizers() const override;
        double knownMinimumValue() const override;
        bool isTwoDimensional() const override;
        std::pair<int, int> defaultSectionPair() const override;
        Vector defaultSectionAnchor() const override;
        std::string description() const override;

    private:
        BuiltinFunctionKind kind_;
    };

    struct Monomial
    {
        double coefficient = 0.0;
        std::vector<int> powers;
    };

    class Polynomial10D final : public ObjectiveFunction
    {
    public:
        Polynomial10D(std::string name, std::vector<Monomial> terms, Vector defaultStart, std::string expression);

        static Polynomial10D createVariant14Default();
        static Polynomial10D parse(const std::string& expression, const Vector& defaultStart);

        std::string id() const override;
        std::string name() const override;
        int dimension() const override;
        double evaluate(const Vector& x) const override;
        Vector gradient(const Vector& x) const override;
        Matrix hessian(const Vector& x) const override;
        Vector defaultStart() const override;
        PlotBounds defaultPlotBounds() const override;
        std::vector<Vector> knownMinimizers() const override;
        double knownMinimumValue() const override;
        bool isTwoDimensional() const override;
        std::pair<int, int> defaultSectionPair() const override;
        Vector defaultSectionAnchor() const override;
        std::string description() const override;

        const std::string& expression() const;

    private:
        static std::vector<Monomial> parseTerms(const std::string& expression);
        static double evaluateMonomial(const Monomial& term, const Vector& x);
        static std::string compactExpression(const std::vector<Monomial>& terms);

        std::string name_;
        std::vector<Monomial> terms_;
        Vector defaultStart_;
        std::string expression_;
    };

    std::vector<std::shared_ptr<ObjectiveFunction>> createAllBuiltinFunctions();
    std::shared_ptr<ObjectiveFunction> createBuiltinFunction(BuiltinFunctionKind kind);
}
