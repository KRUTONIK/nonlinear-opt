#include "OptLab/MathUtils.h"

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace opt
{
    Vector zeros(std::size_t n)
    {
        return Vector(n, 0.0);
    }

    Matrix identity(std::size_t n)
    {
        Matrix result(n, Vector(n, 0.0));
        for (std::size_t i = 0; i < n; ++i)
        {
            result[i][i] = 1.0;
        }
        return result;
    }

    Matrix zeros(std::size_t rows, std::size_t cols)
    {
        return Matrix(rows, Vector(cols, 0.0));
    }

    double dot(const Vector& a, const Vector& b)
    {
        if (a.size() != b.size())
        {
            throw std::invalid_argument("dot: dimension mismatch");
        }

        double result = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            result += a[i] * b[i];
        }
        return result;
    }

    double squaredNorm(const Vector& a)
    {
        return dot(a, a);
    }

    double norm(const Vector& a)
    {
        return std::sqrt(squaredNorm(a));
    }

    Vector add(const Vector& a, const Vector& b)
    {
        if (a.size() != b.size())
        {
            throw std::invalid_argument("add(Vector): dimension mismatch");
        }

        Vector result(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            result[i] = a[i] + b[i];
        }
        return result;
    }

    Vector sub(const Vector& a, const Vector& b)
    {
        if (a.size() != b.size())
        {
            throw std::invalid_argument("sub(Vector): dimension mismatch");
        }

        Vector result(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            result[i] = a[i] - b[i];
        }
        return result;
    }

    Vector scale(const Vector& a, double factor)
    {
        Vector result(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            result[i] = a[i] * factor;
        }
        return result;
    }

    Matrix add(const Matrix& a, const Matrix& b)
    {
        if (a.size() != b.size() || (!a.empty() && a.front().size() != b.front().size()))
        {
            throw std::invalid_argument("add(Matrix): dimension mismatch");
        }

        Matrix result = a;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            for (std::size_t j = 0; j < a[i].size(); ++j)
            {
                result[i][j] += b[i][j];
            }
        }
        return result;
    }

    Matrix sub(const Matrix& a, const Matrix& b)
    {
        if (a.size() != b.size() || (!a.empty() && a.front().size() != b.front().size()))
        {
            throw std::invalid_argument("sub(Matrix): dimension mismatch");
        }

        Matrix result = a;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            for (std::size_t j = 0; j < a[i].size(); ++j)
            {
                result[i][j] -= b[i][j];
            }
        }
        return result;
    }

    Matrix scale(const Matrix& a, double factor)
    {
        Matrix result = a;
        for (auto& row : result)
        {
            for (double& value : row)
            {
                value *= factor;
            }
        }
        return result;
    }

    Vector matVec(const Matrix& a, const Vector& x)
    {
        if (a.empty())
        {
            return {};
        }
        if (a.front().size() != x.size())
        {
            throw std::invalid_argument("matVec: dimension mismatch");
        }

        Vector result(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            for (std::size_t j = 0; j < x.size(); ++j)
            {
                result[i] += a[i][j] * x[j];
            }
        }
        return result;
    }

    Matrix outer(const Vector& a, const Vector& b)
    {
        Matrix result(a.size(), Vector(b.size(), 0.0));
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            for (std::size_t j = 0; j < b.size(); ++j)
            {
                result[i][j] = a[i] * b[j];
            }
        }
        return result;
    }

    Vector solveLinearSystem(Matrix a, Vector b)
    {
        const std::size_t n = a.size();
        if (n == 0 || a.front().size() != n || b.size() != n)
        {
            throw std::invalid_argument("solveLinearSystem: invalid dimensions");
        }

        for (std::size_t i = 0; i < n; ++i)
        {
            std::size_t pivot = i;
            double best = std::abs(a[i][i]);
            for (std::size_t r = i + 1; r < n; ++r)
            {
                if (std::abs(a[r][i]) > best)
                {
                    best = std::abs(a[r][i]);
                    pivot = r;
                }
            }

            if (best < kTiny)
            {
                throw std::runtime_error("solveLinearSystem: singular matrix");
            }

            if (pivot != i)
            {
                std::swap(a[i], a[pivot]);
                std::swap(b[i], b[pivot]);
            }

            const double diagonal = a[i][i];
            for (std::size_t r = i + 1; r < n; ++r)
            {
                const double factor = a[r][i] / diagonal;
                a[r][i] = 0.0;
                for (std::size_t c = i + 1; c < n; ++c)
                {
                    a[r][c] -= factor * a[i][c];
                }
                b[r] -= factor * b[i];
            }
        }

        Vector x(n, 0.0);
        for (std::size_t row = n; row-- > 0;)
        {
            double sum = b[row];
            for (std::size_t col = row + 1; col < n; ++col)
            {
                sum -= a[row][col] * x[col];
            }
            x[row] = sum / a[row][row];
        }
        return x;
    }

    bool tryCholesky(const Matrix& a, Matrix& lower)
    {
        const std::size_t n = a.size();
        if (n == 0 || a.front().size() != n)
        {
            return false;
        }

        lower = Matrix(n, Vector(n, 0.0));
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                double sum = a[i][j];
                for (std::size_t k = 0; k < j; ++k)
                {
                    sum -= lower[i][k] * lower[j][k];
                }

                if (i == j)
                {
                    if (sum <= kTiny)
                    {
                        return false;
                    }
                    lower[i][j] = std::sqrt(sum);
                }
                else
                {
                    lower[i][j] = sum / lower[j][j];
                }
            }
        }
        return true;
    }

    Vector solveWithCholesky(const Matrix& lower, const Vector& b)
    {
        const std::size_t n = lower.size();
        Vector y(n, 0.0);
        for (std::size_t i = 0; i < n; ++i)
        {
            double sum = b[i];
            for (std::size_t j = 0; j < i; ++j)
            {
                sum -= lower[i][j] * y[j];
            }
            y[i] = sum / lower[i][i];
        }

        Vector x(n, 0.0);
        for (std::size_t i = n; i-- > 0;)
        {
            double sum = y[i];
            for (std::size_t j = i + 1; j < n; ++j)
            {
                sum -= lower[j][i] * x[j];
            }
            x[i] = sum / lower[i][i];
        }
        return x;
    }

    std::string vectorToString(const Vector& x, int precision)
    {
        std::ostringstream stream;
        stream << '[' << std::fixed << std::setprecision(precision);
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            if (i != 0)
            {
                stream << ", ";
            }
            stream << x[i];
        }
        stream << ']';
        return stream.str();
    }

    Matrix matMul(const Matrix& a, const Matrix& b)
    {
        if (a.empty() || b.empty())
        {
            return {};
        }

        const std::size_t rowsA = a.size();
        const std::size_t colsA = a.front().size();
        const std::size_t rowsB = b.size();
        const std::size_t colsB = b.front().size();

        if (colsA != rowsB)
        {
            throw std::invalid_argument("matMul: dimension mismatch");
        }

        Matrix result(rowsA, Vector(colsB, 0.0));

        for (std::size_t i = 0; i < rowsA; ++i)
        {
            if (a[i].size() != colsA)
            {
                throw std::invalid_argument("matMul: inconsistent row size in first matrix");
            }

            for (std::size_t k = 0; k < colsA; ++k)
            {
                const double aik = a[i][k];

                if (b[k].size() != colsB)
                {
                    throw std::invalid_argument("matMul: inconsistent row size in second matrix");
                }

                for (std::size_t j = 0; j < colsB; ++j)
                {
                    result[i][j] += aik * b[k][j];
                }
            }
        }

        return result;
    }
}
