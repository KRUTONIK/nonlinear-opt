#include "OptLab/ObjectiveFunctions.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace
{
    using namespace opt;

    constexpr double kPi = 3.141592653589793238462643383279502884;

    Matrix hardcodedBoothHessian()
    {
        return {{10.0, 8.0}, {8.0, 10.0}};
    }

    Matrix hardcodedMatyasHessian()
    {
        return {{0.52, -0.48}, {-0.48, 0.52}};
    }

    Matrix hardcodedSphereHessian()
    {
        return {{2.0, 0.0}, {0.0, 2.0}};
    }

    void ensureDimension(const Vector& x, int expected, const std::string& name)
    {
        if (static_cast<int>(x.size()) != expected)
        {
            throw std::invalid_argument(name + ": dimension mismatch");
        }
    }

    double p(double x, int n)
    {
        return std::pow(x, static_cast<double>(n));
    }
}

namespace opt
{
    BuiltinFunction::BuiltinFunction(BuiltinFunctionKind kind)
        : kind_(kind)
    {
    }

    std::string BuiltinFunction::id() const
    {
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau: return "himmelblau";
        case BuiltinFunctionKind::Rosenbrock: return "rosenbrock";
        case BuiltinFunctionKind::Booth: return "booth";
        case BuiltinFunctionKind::Beale: return "beale";
        case BuiltinFunctionKind::Matyas: return "matyas";
        case BuiltinFunctionKind::ThreeHumpCamel: return "three_hump_camel";
        case BuiltinFunctionKind::Sphere2D: return "sphere";
        case BuiltinFunctionKind::Rastrigin2D: return "rastrigin";
        }
        return "unknown";
    }

    std::string BuiltinFunction::name() const
    {
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau: return "Химмельблау";
        case BuiltinFunctionKind::Rosenbrock: return "Розенброк";
        case BuiltinFunctionKind::Booth: return "Бут (Booth)";
        case BuiltinFunctionKind::Beale: return "Бил (Beale)";
        case BuiltinFunctionKind::Matyas: return "Матьяс";
        case BuiltinFunctionKind::ThreeHumpCamel: return "Трёхгорбый верблюд";
        case BuiltinFunctionKind::Sphere2D: return "Сфера (n=2)";
        case BuiltinFunctionKind::Rastrigin2D: return "Растригин (n=2)";
        }
        return "Unknown";
    }

    int BuiltinFunction::dimension() const { return 2; }

    double BuiltinFunction::evaluate(const Vector& x) const
    {
        ensureDimension(x, 2, name());
        const double x1 = x[0], x2 = x[1];
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau:
        {
            const double a = x1 * x1 + x2 - 11.0;
            const double b = x1 + x2 * x2 - 7.0;
            return a * a + b * b;
        }
        case BuiltinFunctionKind::Rosenbrock:
            return (1.0 - x1) * (1.0 - x1) + 100.0 * (x2 - x1 * x1) * (x2 - x1 * x1);
        case BuiltinFunctionKind::Booth:
        {
            const double a = x1 + 2.0 * x2 - 7.0;
            const double b = 2.0 * x1 + x2 - 5.0;
            return a * a + b * b;
        }
        case BuiltinFunctionKind::Beale:
        {
            const double a = 1.5 - x1 + x1 * x2;
            const double b = 2.25 - x1 + x1 * x2 * x2;
            const double c = 2.625 - x1 + x1 * x2 * x2 * x2;
            return a * a + b * b + c * c;
        }
        case BuiltinFunctionKind::Matyas:
            return 0.26 * (x1 * x1 + x2 * x2) - 0.48 * x1 * x2;
        case BuiltinFunctionKind::ThreeHumpCamel:
            return 2.0 * x1 * x1 - 1.05 * p(x1, 4) + p(x1, 6) / 6.0 + x1 * x2 + x2 * x2;
        case BuiltinFunctionKind::Sphere2D:
            return x1 * x1 + x2 * x2;
        case BuiltinFunctionKind::Rastrigin2D:
            return 20.0 + x1 * x1 + x2 * x2 - 10.0 * (std::cos(2.0 * kPi * x1) + std::cos(2.0 * kPi * x2));
        }
        return 0.0;
    }

    Vector BuiltinFunction::gradient(const Vector& x) const
    {
        ensureDimension(x, 2, name());
        const double x1 = x[0], x2 = x[1];
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau:
        {
            const double a = x1 * x1 + x2 - 11.0;
            const double b = x1 + x2 * x2 - 7.0;
            return {4.0 * x1 * a + 2.0 * b, 2.0 * a + 4.0 * x2 * b};
        }
        case BuiltinFunctionKind::Rosenbrock:
            return {2.0 * (x1 - 1.0) - 400.0 * x1 * (x2 - x1 * x1), 200.0 * (x2 - x1 * x1)};
        case BuiltinFunctionKind::Booth:
        {
            const double a = x1 + 2.0 * x2 - 7.0;
            const double b = 2.0 * x1 + x2 - 5.0;
            return {2.0 * a + 4.0 * b, 4.0 * a + 2.0 * b};
        }
        case BuiltinFunctionKind::Beale:
        {
            const double a = 1.5 - x1 + x1 * x2;
            const double b = 2.25 - x1 + x1 * x2 * x2;
            const double c = 2.625 - x1 + x1 * x2 * x2 * x2;
            return {
                2.0 * a * (-1.0 + x2) + 2.0 * b * (-1.0 + x2 * x2) + 2.0 * c * (-1.0 + x2 * x2 * x2),
                2.0 * a * x1 + 2.0 * b * (2.0 * x1 * x2) + 2.0 * c * (3.0 * x1 * x2 * x2)
            };
        }
        case BuiltinFunctionKind::Matyas:
            return {0.52 * x1 - 0.48 * x2, 0.52 * x2 - 0.48 * x1};
        case BuiltinFunctionKind::ThreeHumpCamel:
            return {4.0 * x1 - 4.2 * p(x1, 3) + p(x1, 5) + x2, x1 + 2.0 * x2};
        case BuiltinFunctionKind::Sphere2D:
            return {2.0 * x1, 2.0 * x2};
        case BuiltinFunctionKind::Rastrigin2D:
            return {2.0 * x1 + 20.0 * kPi * std::sin(2.0 * kPi * x1), 2.0 * x2 + 20.0 * kPi * std::sin(2.0 * kPi * x2)};
        }
        return {};
    }

    Matrix BuiltinFunction::hessian(const Vector& x) const
    {
        ensureDimension(x, 2, name());
        const double x1 = x[0], x2 = x[1];
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau:
        {
            const double a = x1 * x1 + x2 - 11.0;
            const double b = x1 + x2 * x2 - 7.0;
            return {{4.0 * a + 8.0 * x1 * x1 + 2.0, 4.0 * x1 + 4.0 * x2},
                    {4.0 * x1 + 4.0 * x2, 2.0 + 4.0 * b + 8.0 * x2 * x2}};
        }
        case BuiltinFunctionKind::Rosenbrock:
            return {{1200.0 * x1 * x1 - 400.0 * x2 + 2.0, -400.0 * x1}, {-400.0 * x1, 200.0}};
        case BuiltinFunctionKind::Booth:
            return hardcodedBoothHessian();
        case BuiltinFunctionKind::Beale:
        {
            const double a = 1.5 - x1 + x1 * x2;
            const double b = 2.25 - x1 + x1 * x2 * x2;
            const double c = 2.625 - x1 + x1 * x2 * x2 * x2;
            const double hxx = 2.0 * p(-1.0 + x2, 2) + 2.0 * p(-1.0 + x2 * x2, 2) + 2.0 * p(-1.0 + x2 * x2 * x2, 2);
            const double hyy = 2.0 * x1 * x1 + 2.0 * p(2.0 * x1 * x2, 2) + 2.0 * b * (2.0 * x1) + 2.0 * p(3.0 * x1 * x2 * x2, 2) + 2.0 * c * (6.0 * x1 * x2);
            const double hxy = 2.0 * (-1.0 + x2) * x1 + 2.0 * a
                + 2.0 * (-1.0 + x2 * x2) * (2.0 * x1 * x2) + 2.0 * b * (2.0 * x2)
                + 2.0 * (-1.0 + x2 * x2 * x2) * (3.0 * x1 * x2 * x2) + 2.0 * c * (3.0 * x2 * x2);
            return {{hxx, hxy}, {hxy, hyy}};
        }
        case BuiltinFunctionKind::Matyas:
            return hardcodedMatyasHessian();
        case BuiltinFunctionKind::ThreeHumpCamel:
            return {{4.0 - 12.6 * x1 * x1 + 5.0 * p(x1, 4), 1.0}, {1.0, 2.0}};
        case BuiltinFunctionKind::Sphere2D:
            return hardcodedSphereHessian();
        case BuiltinFunctionKind::Rastrigin2D:
            return {{2.0 + 40.0 * kPi * kPi * std::cos(2.0 * kPi * x1), 0.0}, {0.0, 2.0 + 40.0 * kPi * kPi * std::cos(2.0 * kPi * x2)}};
        }
        return {};
    }

    Vector BuiltinFunction::defaultStart() const
    {
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau: return {0.0, 0.0};
        case BuiltinFunctionKind::Rosenbrock: return {-1.2, 1.0};
        case BuiltinFunctionKind::Booth: return {0.0, 0.0};
        case BuiltinFunctionKind::Beale: return {0.0, 0.0};
        case BuiltinFunctionKind::Matyas: return {5.0, 5.0};
        case BuiltinFunctionKind::ThreeHumpCamel: return {2.0, 2.0};
        case BuiltinFunctionKind::Sphere2D: return {5.0, 5.0};
        case BuiltinFunctionKind::Rastrigin2D: return {2.5, 2.5};
        }
        return {};
    }

    PlotBounds BuiltinFunction::defaultPlotBounds() const
    {
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau: return {-6.0, 6.0, -6.0, 6.0};
        case BuiltinFunctionKind::Rosenbrock: return {-3.0, 3.0, -1.0, 5.0};
        case BuiltinFunctionKind::Booth: return {-10.0, 10.0, -10.0, 10.0};
        case BuiltinFunctionKind::Beale: return {-4.5, 4.5, -4.5, 4.5};
        case BuiltinFunctionKind::Matyas: return {-8.0, 8.0, -8.0, 8.0};
        case BuiltinFunctionKind::ThreeHumpCamel: return {-4.5, 4.5, -4.5, 4.5};
        case BuiltinFunctionKind::Sphere2D: return {-6.0, 6.0, -6.0, 6.0};
        case BuiltinFunctionKind::Rastrigin2D: return {-5.12, 5.12, -5.12, 5.12};
        }
        return {};
    }

    std::vector<Vector> BuiltinFunction::knownMinimizers() const
    {
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau:
            return {{3.0, 2.0}, {-2.805118, 3.131312}, {-3.779310, -3.283186}, {3.584428, -1.848126}};
        case BuiltinFunctionKind::Rosenbrock: return {{1.0, 1.0}};
        case BuiltinFunctionKind::Booth: return {{1.0, 3.0}};
        case BuiltinFunctionKind::Beale: return {{3.0, 0.5}};
        case BuiltinFunctionKind::Matyas: return {{0.0, 0.0}};
        case BuiltinFunctionKind::ThreeHumpCamel: return {{0.0, 0.0}};
        case BuiltinFunctionKind::Sphere2D: return {{0.0, 0.0}};
        case BuiltinFunctionKind::Rastrigin2D: return {{0.0, 0.0}};
        }
        return {};
    }

    double BuiltinFunction::knownMinimumValue() const { return 0.0; }
    bool BuiltinFunction::isTwoDimensional() const { return true; }
    std::pair<int, int> BuiltinFunction::defaultSectionPair() const { return {0, 1}; }
    Vector BuiltinFunction::defaultSectionAnchor() const { return defaultStart(); }

    std::string BuiltinFunction::description() const
    {
        switch (kind_)
        {
        case BuiltinFunctionKind::Himmelblau: return "Многоэкстремальная 2D-функция с четырьмя минимумами.";
        case BuiltinFunctionKind::Rosenbrock: return "Классическая овражная функция.";
        case BuiltinFunctionKind::Booth: return "Квадратичная тестовая функция.";
        case BuiltinFunctionKind::Beale: return "Полиномиальная невыпуклая функция.";
        case BuiltinFunctionKind::Matyas: return "Почти вырожденная квадратичная функция.";
        case BuiltinFunctionKind::ThreeHumpCamel: return "Нелинейная функция с плоским минимумом.";
        case BuiltinFunctionKind::Sphere2D: return "Строго выпуклая эталонная функция.";
        case BuiltinFunctionKind::Rastrigin2D: return "Многомодальная функция глобальной оптимизации.";
        }
        return {};
    }

    Polynomial10D::Polynomial10D(std::string name, std::vector<Monomial> terms, Vector defaultStart, std::string expression)
        : name_(std::move(name)), terms_(std::move(terms)), defaultStart_(std::move(defaultStart)), expression_(std::move(expression))
    {
    }

    Polynomial10D Polynomial10D::createVariant14Default()
    {
        const std::string expression =
            "3.2*x1^2 + 1.9*x2^2 + 7.0*x3^2 + 4.8*x4^2 + 6.1*x5^2 + 2.7*x6^2 + "
            "5.5*x7^2 + 8.3*x8^2 + 4.2*x9^2 + 7.6*x10^2 + 0.8*x1*x4 - 1.1*x2*x5 + 0.9*x3*x7 "
            "- 1.3*x6*x9 + 1.4*x1 - 0.8*x3 + 0.5*x4 - 1.2*x6 + 1.1*x8 - 0.6*x10 + 0.011*x2^6";
        return Polynomial10D("Полином 10D (вариант 14)", parseTerms(expression), {2.1, -2.6, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, expression);
    }

    Polynomial10D Polynomial10D::parse(const std::string& expression, const Vector& defaultStart)
    {
        return Polynomial10D("Пользовательский полином 10D", parseTerms(expression), defaultStart, expression);
    }

    std::string Polynomial10D::id() const { return "polynomial10d"; }
    std::string Polynomial10D::name() const { return name_; }
    int Polynomial10D::dimension() const { return 10; }

    double Polynomial10D::evaluateMonomial(const Monomial& term, const Vector& x)
    {
        double value = term.coefficient;
        for (int i = 0; i < 10; ++i)
        {
            if (term.powers[i] != 0)
            {
                value *= p(x[i], term.powers[i]);
            }
        }
        return value;
    }

    double Polynomial10D::evaluate(const Vector& x) const
    {
        ensureDimension(x, 10, name_);
        double result = 0.0;
        for (const auto& term : terms_)
        {
            result += evaluateMonomial(term, x);
        }
        return result;
    }

    Vector Polynomial10D::gradient(const Vector& x) const
    {
        ensureDimension(x, 10, name_);
        Vector g(10, 0.0);
        for (const auto& term : terms_)
        {
            for (int i = 0; i < 10; ++i)
            {
                if (term.powers[i] == 0)
                {
                    continue;
                }

                double value = term.coefficient * static_cast<double>(term.powers[i]);
                for (int j = 0; j < 10; ++j)
                {
                    int power = term.powers[j];
                    if (j == i)
                    {
                        power -= 1;
                    }
                    if (power > 0)
                    {
                        value *= p(x[j], power);
                    }
                }
                g[i] += value;
            }
        }
        return g;
    }

    Matrix Polynomial10D::hessian(const Vector& x) const
    {
        ensureDimension(x, 10, name_);
        Matrix h(10, Vector(10, 0.0));
        for (const auto& term : terms_)
        {
            for (int i = 0; i < 10; ++i)
            {
                if (term.powers[i] == 0)
                {
                    continue;
                }
                for (int j = 0; j < 10; ++j)
                {
                    if (term.powers[j] == 0)
                    {
                        continue;
                    }

                    double value = term.coefficient;
                    if (i == j)
                    {
                        if (term.powers[i] < 2)
                        {
                            continue;
                        }
                        value *= static_cast<double>(term.powers[i]) * static_cast<double>(term.powers[i] - 1);
                    }
                    else
                    {
                        value *= static_cast<double>(term.powers[i]) * static_cast<double>(term.powers[j]);
                    }

                    for (int k = 0; k < 10; ++k)
                    {
                        int power = term.powers[k];
                        if (k == i) power -= 1;
                        if (k == j) power -= 1;
                        if (power > 0) value *= p(x[k], power);
                    }
                    h[i][j] += value;
                }
            }
        }
        return h;
    }

    Vector Polynomial10D::defaultStart() const { return defaultStart_; }
    PlotBounds Polynomial10D::defaultPlotBounds() const { return {-3.5, 3.5, -3.5, 3.5}; }
    std::vector<Vector> Polynomial10D::knownMinimizers() const { return {}; }
    double Polynomial10D::knownMinimumValue() const { return std::numeric_limits<double>::quiet_NaN(); }
    bool Polynomial10D::isTwoDimensional() const { return false; }
    std::pair<int, int> Polynomial10D::defaultSectionPair() const { return {0, 2}; }
    Vector Polynomial10D::defaultSectionAnchor() const { return defaultStart_; }
    std::string Polynomial10D::description() const { return "Полином 10-й степени от 10 переменных с парсером пользовательского выражения."; }
    const std::string& Polynomial10D::expression() const { return expression_; }

    std::vector<Monomial> Polynomial10D::parseTerms(const std::string& expression)
    {
        std::string s;
        for (char ch : expression)
        {
            if (!std::isspace(static_cast<unsigned char>(ch))) s.push_back(ch);
        }
        if (s.empty()) throw std::invalid_argument("Polynomial expression is empty");
        if (s[0] != '+' && s[0] != '-') s.insert(s.begin(), '+');

        std::vector<Monomial> terms;
        std::size_t pos = 0;
        while (pos < s.size())
        {
            char sign = s[pos];
            std::size_t next = pos + 1;
            while (next < s.size() && s[next] != '+' && s[next] != '-') ++next;
            std::string token = s.substr(pos + 1, next - pos - 1);
            Monomial term;
            term.coefficient = sign == '-' ? -1.0 : 1.0;
            term.powers.assign(10, 0);

            std::size_t start = 0;
            while (start < token.size())
            {
                std::size_t end = token.find('*', start);
                if (end == std::string::npos) end = token.size();
                std::string factor = token.substr(start, end - start);
                if (!factor.empty() && (factor[0] == 'x' || factor[0] == 'X'))
                {
                    std::size_t idxEnd = 1;
                    while (idxEnd < factor.size() && std::isdigit(static_cast<unsigned char>(factor[idxEnd]))) ++idxEnd;
                    int index = std::stoi(factor.substr(1, idxEnd - 1));
                    int power = 1;
                    if (idxEnd < factor.size() && factor[idxEnd] == '^')
                    {
                        power = std::stoi(factor.substr(idxEnd + 1));
                    }
                    term.powers[index - 1] += power;
                }
                else
                {
                    term.coefficient *= std::stod(factor);
                }
                start = end + 1;
            }
            terms.push_back(term);
            pos = next;
        }
        return terms;
    }

    std::string Polynomial10D::compactExpression(const std::vector<Monomial>& terms)
    {
        std::ostringstream stream;
        for (std::size_t t = 0; t < terms.size(); ++t)
        {
            const auto& term = terms[t];
            if (t > 0) stream << (term.coefficient >= 0.0 ? " + " : " - ");
            else if (term.coefficient < 0.0) stream << "-";
            const double c = std::abs(term.coefficient);
            bool printed = false;
            bool hasVariable = false;
            for (int power : term.powers) if (power) hasVariable = true;
            if (!hasVariable || std::abs(c - 1.0) > 1e-12)
            {
                stream << c;
                printed = true;
            }
            for (int i = 0; i < 10; ++i)
            {
                if (term.powers[i] == 0) continue;
                if (printed) stream << "*";
                stream << "x" << (i + 1);
                if (term.powers[i] != 1) stream << "^" << term.powers[i];
                printed = true;
            }
        }
        return stream.str();
    }

    std::vector<std::shared_ptr<ObjectiveFunction>> createAllBuiltinFunctions()
    {
        return {
            createBuiltinFunction(BuiltinFunctionKind::Himmelblau),
            createBuiltinFunction(BuiltinFunctionKind::Rosenbrock),
            createBuiltinFunction(BuiltinFunctionKind::Booth),
            createBuiltinFunction(BuiltinFunctionKind::Beale),
            createBuiltinFunction(BuiltinFunctionKind::Matyas),
            createBuiltinFunction(BuiltinFunctionKind::ThreeHumpCamel),
            createBuiltinFunction(BuiltinFunctionKind::Sphere2D),
            createBuiltinFunction(BuiltinFunctionKind::Rastrigin2D),
        };
    }

    std::shared_ptr<ObjectiveFunction> createBuiltinFunction(BuiltinFunctionKind kind)
    {
        return std::make_shared<BuiltinFunction>(kind);
    }
}
