#include "OptLab/CsvExport.h"

#include "OptLab/MathUtils.h"

#include <sstream>

namespace opt
{
    std::string buildIterationCsv(const OptimizationResult& result)
    {
        std::ostringstream stream;
        stream << "Method,Iteration,f(x),||grad||,lambda,beta,x\n";
        for (const auto& row : result.history)
        {
            stream << '"' << result.methodName << '"' << ','
                   << row.iteration << ','
                   << row.fx << ','
                   << row.gradNorm << ','
                   << row.lambda << ','
                   << row.beta << ','
                   << '"' << vectorToString(row.x, 8) << '"' << '\n';
        }
        return stream.str();
    }

    std::string buildComparisonCsv(const ComparisonTable& table)
    {
        std::ostringstream stream;
        stream << "Function,Method,Iterations,f_evals,grad_evals,hess_evals,elapsed_ms,f(x*),||grad||,distance_to_reference,x*\n";
        for (const auto& row : table.rows)
        {
            stream << '"' << table.functionName << '"' << ','
                   << '"' << row.methodName << '"' << ','
                   << row.iterations << ','
                   << row.functionEvaluations << ','
                   << row.gradientEvaluations << ','
                   << row.hessianEvaluations << ','
                   << row.elapsedMilliseconds << ','
                   << row.finalValue << ','
                   << row.finalGradientNorm << ','
                   << row.distanceToReference << ','
                   << '"' << vectorToString(row.finalPoint, 8) << '"' << '\n';
        }
        return stream.str();
    }
}
