#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace opt
{
    using Vector = std::vector<double>;
    using Matrix = std::vector<Vector>;

    constexpr double kTiny = 1e-12;

    Vector zeros(std::size_t n);
    Matrix identity(std::size_t n);
    Matrix zeros(std::size_t rows, std::size_t cols);

    double dot(const Vector& a, const Vector& b);
    double norm(const Vector& a);
    double squaredNorm(const Vector& a);
    Vector add(const Vector& a, const Vector& b);
    Vector sub(const Vector& a, const Vector& b);
    Vector scale(const Vector& a, double factor);
    Matrix add(const Matrix& a, const Matrix& b);
    Matrix sub(const Matrix& a, const Matrix& b);
    Matrix scale(const Matrix& a, double factor);
    Vector matVec(const Matrix& a, const Vector& x);
    Matrix outer(const Vector& a, const Vector& b);
    Matrix matMul(const Matrix& a, const Matrix& b);

    Vector solveLinearSystem(Matrix a, Vector b);
    bool tryCholesky(const Matrix& a, Matrix& lower);
    Vector solveWithCholesky(const Matrix& lower, const Vector& b);

    std::string vectorToString(const Vector& x, int precision = 6);
}
