#include "OptLab/CsvExport.h"
#include "OptLab/MathUtils.h"
#include "OptLab/ObjectiveFunctions.h"
#include "OptLab/OptimizationMethods.h"
#include "OptLab/VariantFactory.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shobjidl.h>
#pragma comment(lib, "Ole32.lib")
#pragma comment(lib, "Shell32.lib")
#endif

namespace fs = std::filesystem;

namespace
{
    using namespace opt;

    struct CaseSpec
    {
        std::string slug;
        std::string title;
        std::string group;
        std::shared_ptr<ObjectiveFunction> function;
        Vector start;
        SolverOptions options;
        std::string notes;
        bool includeInTopSummary = true;
    };

    struct CaseRunBundle
    {
        CaseSpec spec;
        std::vector<OptimizationResult> results;
        ComparisonTable comparison;
        std::pair<int, int> sectionPair{ 0, 1 };
        Vector sectionAnchor;
    };

    class ExplicitTeacherPolynomial final : public ObjectiveFunction
    {
    public:
        ExplicitTeacherPolynomial(std::string id,
            std::string name,
            std::string description,
            Vector defaultStart,
            std::pair<int, int> sectionPair,
            std::string expression,
            std::function<double(const Vector&)> evaluator,
            std::function<Vector(const Vector&)> gradient,
            std::function<Matrix(const Vector&)> hessian)
            : id_(std::move(id)),
            name_(std::move(name)),
            description_(std::move(description)),
            defaultStart_(std::move(defaultStart)),
            sectionPair_(sectionPair),
            expression_(std::move(expression)),
            evaluator_(std::move(evaluator)),
            gradient_(std::move(gradient)),
            hessian_(std::move(hessian))
        {
        }

        std::string id() const override { return id_; }
        std::string name() const override { return name_; }
        int dimension() const override { return 10; }
        double evaluate(const Vector& x) const override { return evaluator_(x); }
        Vector gradient(const Vector& x) const override { return gradient_(x); }
        Matrix hessian(const Vector& x) const override { return hessian_(x); }
        Vector defaultStart() const override { return defaultStart_; }
        PlotBounds defaultPlotBounds() const override { return { -6.0, 6.0, -6.0, 6.0 }; }
        std::vector<Vector> knownMinimizers() const override { return knownMinimizers_; }
        double knownMinimumValue() const override { return knownMinimumValue_; }
        bool isTwoDimensional() const override { return false; }
        std::pair<int, int> defaultSectionPair() const override { return sectionPair_; }
        Vector defaultSectionAnchor() const override { return defaultSectionAnchor_; }
        std::string description() const override { return description_; }
        const std::string& expression() const { return expression_; }

        void setKnownMinimum(Vector point, double value)
        {
            knownMinimizers_ = { std::move(point) };
            knownMinimumValue_ = value;
        }

        void setSectionAnchor(Vector anchor)
        {
            defaultSectionAnchor_ = std::move(anchor);
        }

    private:
        std::string id_;
        std::string name_;
        std::string description_;
        Vector defaultStart_;
        std::pair<int, int> sectionPair_;
        std::string expression_;
        std::function<double(const Vector&)> evaluator_;
        std::function<Vector(const Vector&)> gradient_;
        std::function<Matrix(const Vector&)> hessian_;
        std::vector<Vector> knownMinimizers_;
        double knownMinimumValue_ = std::numeric_limits<double>::quiet_NaN();
        Vector defaultSectionAnchor_ = Vector(10, 0.0);
    };

    std::string jsonEscape(const std::string& s)
    {
        std::ostringstream out;
        for (const unsigned char ch : s)
        {
            switch (ch)
            {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20)
                {
                    out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch) << std::dec;
                }
                else
                {
                    out << static_cast<char>(ch);
                }
                break;
            }
        }
        return out.str();
    }

    std::string vectorJson(const Vector& x)
    {
        std::ostringstream out;
        out << '[';
        for (std::size_t i = 0; i < x.size(); ++i)
        {
            if (i) out << ',';
            out << std::setprecision(17) << x[i];
        }
        out << ']';
        return out.str();
    }

    std::string optionsJson(const SolverOptions& opt)
    {
        std::ostringstream out;
        out << "{";
        out << "\"epsilon\":" << std::setprecision(17) << opt.epsilon << ',';
        out << "\"initialStep\":" << opt.initialStep << ',';
        out << "\"armijoC1\":" << opt.armijoC1 << ',';
        out << "\"backtrackingFactor\":" << opt.backtrackingFactor << ',';
        out << "\"maxLineSearchSteps\":" << opt.maxLineSearchSteps << ',';
        out << "\"maxIterations\":" << opt.maxIterations << ',';
        out << "\"restartFrequency\":" << opt.restartFrequency << ',';
        out << "\"hessianRegularizationStart\":" << opt.hessianRegularizationStart << ',';
        out << "\"maxRegularizationSteps\":" << opt.maxRegularizationSteps;
        out << "}";
        return out.str();
    }

    std::string methodSlug(MethodKind method)
    {
        switch (method)
        {
        case MethodKind::ConjugateGradientFR: return "cg";
        case MethodKind::ConjugateGradientPR: return "pr";
        case MethodKind::ModifiedNewton: return "newton";
        case MethodKind::BFGS: return "bfgs";
        }
        return "unknown";
    }

    std::string sanitize(const std::string& value)
    {
        std::string out;
        for (char c : value)
        {
            if (std::isalnum(static_cast<unsigned char>(c))) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            else if (c == '_' || c == '-') out.push_back(c);
            else out.push_back('_');
        }
        while (out.find("__") != std::string::npos) out.replace(out.find("__"), 2, "_");
        if (out.empty()) out = "case";
        return out;
    }

    void writeText(const fs::path& file, const std::string& text)
    {
        fs::create_directories(file.parent_path());
        std::ofstream out(file, std::ios::binary);
        out << text;
    }

    std::string nowStamp()
    {
        const auto now = std::chrono::system_clock::now();
        const auto time = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &time);
#else
        localtime_r(&time, &tm);
#endif
        std::ostringstream ss;
        ss << std::put_time(&tm, "%Y%m%d_%H%M%S");
        return ss.str();
    }

    std::optional<fs::path> chooseFolderDialog()
    {
#ifdef _WIN32
        HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        const bool coInitOk = SUCCEEDED(hr) || hr == RPC_E_CHANGED_MODE;
        IFileOpenDialog* dialog = nullptr;
        if (!coInitOk) return std::nullopt;

        fs::path chosen;
        if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dialog))))
        {
            DWORD options = 0;
            dialog->GetOptions(&options);
            dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
            dialog->SetTitle(L"Выберите папку для экспорта данных отчёта");
            if (dialog->Show(nullptr) == S_OK)
            {
                IShellItem* item = nullptr;
                if (SUCCEEDED(dialog->GetResult(&item)))
                {
                    PWSTR path = nullptr;
                    if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path)
                    {
                        chosen = fs::path(path);
                        CoTaskMemFree(path);
                    }
                    item->Release();
                }
            }
            dialog->Release();
        }
        if (hr == S_OK) CoUninitialize();
        if (!chosen.empty()) return chosen;
#endif
        return std::nullopt;
    }

    fs::path chooseOutputRoot(int argc, char* argv[])
    {
        if (argc > 1)
        {
            return fs::path(argv[1]);
        }

        if (const auto selected = chooseFolderDialog())
        {
            return *selected;
        }

        std::cout << "Введите путь к папке для экспорта (пусто = текущая папка/export_" << nowStamp() << "): ";
        std::string line;
        std::getline(std::cin, line);
        if (line.empty())
        {
            return fs::current_path() / ("export_" + nowStamp());
        }
        return fs::path(line);
    }

    SolverOptions makeMainOptions(const ObjectiveFunction& function)
    {
        SolverOptions options;
        options.epsilon = function.dimension() == 2 ? 1e-6 : 1e-6;
        options.initialStep = 1.0;
        options.maxIterations = function.id() == "rosenbrock" ? 4000 : (function.dimension() == 2 ? 1200 : 2500);
        options.restartFrequency = function.dimension();
        options.maxLineSearchSteps = 40;
        options.backtrackingFactor = 0.5;
        options.armijoC1 = 1e-4;
        return options;
    }

    SolverOptions makeTrapOptions(double epsilon, double initialStep, int maxIterations, int restartFrequency)
    {
        SolverOptions options;
        options.epsilon = epsilon;
        options.initialStep = initialStep;
        options.maxIterations = maxIterations;
        options.restartFrequency = restartFrequency;
        options.maxLineSearchSteps = 50;
        options.backtrackingFactor = 0.5;
        options.armijoC1 = 1e-4;
        return options;
    }

    std::shared_ptr<ObjectiveFunction> teacherQuadraticPolynomial()
    {
        auto evaluator = [](const Vector& x)
            {
                double sum = 0.0;
                for (double v : x) sum += v * v;
                return sum;
            };

        auto gradient = [](const Vector& x)
            {
                Vector g(x.size(), 0.0);
                for (std::size_t i = 0; i < x.size(); ++i) g[i] = 2.0 * x[i];
                return g;
            };

        auto hessian = [](const Vector& x)
            {
                (void)x;
                Matrix h(10, Vector(10, 0.0));
                for (int i = 0; i < 10; ++i) h[i][i] = 2.0;
                return h;
            };

        auto poly = std::make_shared<ExplicitTeacherPolynomial>(
            "teacher_poly_quadratic",
            "Проверочный полином 10D: квадратичный",
            "Лёгкий тест со слайдов преподавателя: сумма квадратов.",
            Vector(10, 1.0),
            std::make_pair(0, 1),
            "x1^2 + x2^2 + x3^2 + x4^2 + x5^2 + x6^2 + x7^2 + x8^2 + x9^2 + x10^2",
            evaluator,
            gradient,
            hessian);
        poly->setKnownMinimum(Vector(10, 0.0), 0.0);
        poly->setSectionAnchor(Vector(10, 0.0));
        return poly;
    }

    std::shared_ptr<ObjectiveFunction> teacherCrossPolynomial()
    {
        auto evaluator = [](const Vector& x)
            {
                double sum = 0.0;
                for (double v : x) sum += v * v;
                for (int i = 0; i < 9; ++i) sum += 0.5 * x[i] * x[i + 1];
                for (int i = 0; i < 10; ++i) sum += ((i % 2 == 0) ? -1.0 : 1.0) * x[i];
                return sum;
            };

        auto gradient = [](const Vector& x)
            {
                Vector g(10, 0.0);
                for (int i = 0; i < 10; ++i)
                {
                    g[i] += 2.0 * x[i];
                    g[i] += ((i % 2 == 0) ? -1.0 : 1.0);
                    if (i > 0) g[i] += 0.5 * x[i - 1];
                    if (i < 9) g[i] += 0.5 * x[i + 1];
                }
                return g;
            };

        auto hessian = [](const Vector& x)
            {
                (void)x;
                Matrix h(10, Vector(10, 0.0));
                for (int i = 0; i < 10; ++i) h[i][i] = 2.0;
                for (int i = 0; i < 9; ++i)
                {
                    h[i][i + 1] = 0.5;
                    h[i + 1][i] = 0.5;
                }
                return h;
            };

        auto poly = std::make_shared<ExplicitTeacherPolynomial>(
            "teacher_poly_cross",
            "Проверочный полином 10D: с перекрёстными членами",
            "Средний тест со слайдов преподавателя: квадратичная форма с соседними перекрёстными членами.",
            Vector(10, -5.0),
            std::make_pair(0, 1),
            "sum(x_i^2) + 0.5*sum(x_i*x_{i+1}) + sum((-1)^i*x_i)",
            evaluator,
            gradient,
            hessian);
        poly->setSectionAnchor(Vector(10, 0.0));
        return poly;
    }

    std::shared_ptr<ObjectiveFunction> teacherHighDegreePolynomial()
    {
        auto evaluator = [](const Vector& x)
            {
                double sum = 0.0;
                for (int i = 0; i < 10; ++i)
                {
                    const double shift = static_cast<double>(i + 1) / 5.0;
                    sum += std::pow(x[i] - shift, 10.0);
                }
                for (int i = 0; i < 9; ++i)
                {
                    const double d = x[i] - x[i + 1];
                    sum += 10.0 * d * d;
                }
                return sum;
            };

        auto gradient = [evaluator](const Vector& x)
            {
                const double h = 1e-6;
                Vector g(x.size(), 0.0);
                for (std::size_t i = 0; i < x.size(); ++i)
                {
                    Vector xp = x, xm = x;
                    xp[i] += h;
                    xm[i] -= h;
                    g[i] = (evaluator(xp) - evaluator(xm)) / (2.0 * h);
                }
                return g;
            };

        auto hessian = [evaluator](const Vector& x)
            {
                const double h = 2e-4;
                const int n = static_cast<int>(x.size());
                Matrix H(n, Vector(n, 0.0));
                for (int i = 0; i < n; ++i)
                {
                    for (int j = 0; j < n; ++j)
                    {
                        Vector xpp = x, xpm = x, xmp = x, xmm = x;
                        xpp[i] += h; xpp[j] += h;
                        xpm[i] += h; xpm[j] -= h;
                        xmp[i] -= h; xmp[j] += h;
                        xmm[i] -= h; xmm[j] -= h;
                        H[i][j] = (evaluator(xpp) - evaluator(xpm) - evaluator(xmp) + evaluator(xmm)) / (4.0 * h * h);
                    }
                }
                return H;
            };

        auto poly = std::make_shared<ExplicitTeacherPolynomial>(
            "teacher_poly_high_degree",
            "Проверочный полином 10D: высокостепенной",
            "Сложный высокостепенной тест со слайдов преподавателя.",
            Vector(10, 0.0),
            std::make_pair(0, 1),
            "sum((x_i - i/5)^10) + 10*sum((x_i - x_{i+1})^2)",
            evaluator,
            gradient,
            hessian);
        poly->setSectionAnchor(Vector(10, 0.0));
        return poly;
    }

    std::map<std::string, Vector> variant14Starts()
    {
        return {
            {"three_hump_camel", {1.0, -3.0}},
            {"beale", {0.5, 0.5}},
            {"himmelblau", {2.0, -2.0}},
            {"rosenbrock", {-3.0, -4.0}}
        };
    }

    std::vector<CaseSpec> buildMainCases()
    {
        std::vector<CaseSpec> cases;
        const auto overrides = variant14Starts();
        for (const auto& function : createAllBuiltinFunctions())
        {
            CaseSpec spec;
            spec.slug = "builtin_" + sanitize(function->id());
            spec.title = function->name();
            spec.group = "main";
            spec.function = function;
            const auto it = overrides.find(function->id());
            spec.start = (it != overrides.end()) ? it->second : function->defaultStart();
            spec.options = makeMainOptions(*function);
            spec.notes = (it != overrides.end()) ? "Для этой функции использован старт варианта 14." : "Использован встроенный старт по умолчанию.";
            cases.push_back(spec);
        }

        CaseSpec poly;
        poly.slug = "polynomial10d_variant14";
        poly.title = "Полином 10D (вариант 14)";
        poly.group = "main";
        poly.function = createVariant14Polynomial();
        poly.start = { 2.1, -2.6, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        poly.options = makeMainOptions(*poly.function);
        poly.options.maxIterations = 3000;
        poly.notes = "Основной полином варианта 14.";
        cases.push_back(poly);
        return cases;
    }

    std::vector<CaseSpec> buildTrapCases()
    {
        std::vector<CaseSpec> cases;

        auto addBuiltinTrap = [&](const std::string& slug, BuiltinFunctionKind kind, Vector start, double eps, double lambda0, int maxIterations, const std::string& notes)
            {
                CaseSpec spec;
                spec.slug = slug;
                spec.title = createBuiltinFunction(kind)->name();
                spec.group = "traps";
                spec.function = createBuiltinFunction(kind);
                spec.start = std::move(start);
                spec.options = makeTrapOptions(eps, lambda0, maxIterations, spec.function->dimension());
                spec.notes = notes;
                spec.includeInTopSummary = false;
                cases.push_back(spec);
            };

        addBuiltinTrap("trap01_rosenbrock_start_minus3_minus4", BuiltinFunctionKind::Rosenbrock, { -3.0, -4.0 }, 1e-6, 1.0, 12000,
            "Ловушка №1: овраг Розенброка, проверить устойчивость и сходимость всех методов.");
        addBuiltinTrap("trap02_himmelblau_near_saddle", BuiltinFunctionKind::Himmelblau, { -0.27, -0.92 }, 1e-6, 1.0, 3000,
            "Ловушка №2: старт рядом с седловой точкой, не должно быть зависания.");
        addBuiltinTrap("trap03_rosenbrock_far_start_lambda1", BuiltinFunctionKind::Rosenbrock, { -5.0, -5.0 }, 1e-4, 1.0, 12000,
            "Ловушка №3: далёкий старт, шаг 1; без бэктрекинга возможна расходимость.");
        addBuiltinTrap("trap04_three_hump_camel_flat", BuiltinFunctionKind::ThreeHumpCamel, { 5.0, 5.0 }, 1e-6, 1.0, 5000,
            "Ловушка №4: почти плоская область, не должно быть ложной сходимости/NaN.");
        addBuiltinTrap("trap05_beale_far_start", BuiltinFunctionKind::Beale, { 10.0, 10.0 }, 1e-6, 1.0, 6000,
            "Ловушка №5: далёкий старт и большие градиенты.");
        addBuiltinTrap("trap06_himmelblau_one_one", BuiltinFunctionKind::Himmelblau, { 1.0, 1.0 }, 1e-8, 1.0, 3000,
            "Ловушка №6: все методы должны сойтись к (3,2), но с разной скоростью.");
        addBuiltinTrap("trap07_rosenbrock_reference", BuiltinFunctionKind::Rosenbrock, { -1.2, 1.0 }, 1e-8, 1.0, 12000,
            "Ловушка №7: эталонный тест Розенброка; особенно важен рестарт CG.");
        addBuiltinTrap("trap08_himmelblau_minus4_minus4", BuiltinFunctionKind::Himmelblau, { -4.0, -4.0 }, 1e-8, 1.0, 3000,
            "Ловушка №8: проверка зависимости найденного минимума от стартовой точки.");
        addBuiltinTrap("trap10_matyas_ten_ten", BuiltinFunctionKind::Matyas, { 10.0, 10.0 }, 1e-10, 1.0, 500,
            "Ловушка №10: хорошо обусловленная задача; все методы должны быстро сойтись.");

        {
            CaseSpec spec;
            spec.slug = "trap09_teacher_quadratic_polynomial";
            spec.title = "Полином 10D: лёгкий квадратичный тест";
            spec.group = "traps";
            spec.function = teacherQuadraticPolynomial();
            spec.start = Vector(10, 10.0);
            spec.options = makeTrapOptions(1e-4, 1.0, 500, 10);
            spec.notes = "Ловушка №9: Ньютон должен фактически сойтись за 1 шаг на квадратичном полиноме.";
            spec.includeInTopSummary = false;
            cases.push_back(spec);
        }

        {
            CaseSpec spec;
            spec.slug = "teacher_poly_cross";
            spec.title = "Полином 10D: средний тест с перекрёстными членами";
            spec.group = "traps";
            spec.function = teacherCrossPolynomial();
            spec.start = Vector(10, -5.0);
            spec.options = makeTrapOptions(1e-6, 1.0, 2000, 10);
            spec.notes = "Дополнительный тест со слайда: квадратичная форма с соседними перекрёстными членами.";
            spec.includeInTopSummary = false;
            cases.push_back(spec);
        }

        {
            CaseSpec spec;
            spec.slug = "teacher_poly_high_degree";
            spec.title = "Полином 10D: сложный высокостепенной тест";
            spec.group = "traps";
            spec.function = teacherHighDegreePolynomial();
            spec.start = Vector(10, 0.0);
            spec.options = makeTrapOptions(1e-6, 1.0, 4000, 10);
            spec.notes = "Дополнительный сложный тест со слайда: высокостепенная функция и очень плоское дно.";
            spec.includeInTopSummary = false;
            cases.push_back(spec);
        }

        return cases;
    }

    struct Range2D
    {
        double minX = 0.0;
        double maxX = 0.0;
        double minY = 0.0;
        double maxY = 0.0;
    };

    Range2D computeProjectedRange(const CaseRunBundle& bundle)
    {
        const int i = bundle.sectionPair.first;
        const int j = bundle.sectionPair.second;
        bool first = true;
        Range2D r{};

        auto feed = [&](const Vector& x)
            {
                if (static_cast<int>(x.size()) <= std::max(i, j)) return;
                const double px = x[i];
                const double py = x[j];
                if (first)
                {
                    r.minX = r.maxX = px;
                    r.minY = r.maxY = py;
                    first = false;
                }
                else
                {
                    r.minX = std::min(r.minX, px);
                    r.maxX = std::max(r.maxX, px);
                    r.minY = std::min(r.minY, py);
                    r.maxY = std::max(r.maxY, py);
                }
            };

        feed(bundle.spec.start);
        for (const auto& result : bundle.results)
        {
            for (const auto& row : result.history) feed(row.x);
            feed(result.finalPoint);
        }
        for (const auto& point : bundle.spec.function->knownMinimizers()) feed(point);
        if (!bundle.sectionAnchor.empty()) feed(bundle.sectionAnchor);

        if (first)
        {
            r = { -5.0, 5.0, -5.0, 5.0 };
        }

        const double dx = std::max(1e-3, r.maxX - r.minX);
        const double dy = std::max(1e-3, r.maxY - r.minY);
        const double mx = std::max(0.5, 0.15 * dx);
        const double my = std::max(0.5, 0.15 * dy);
        r.minX -= mx; r.maxX += mx; r.minY -= my; r.maxY += my;
        return r;
    }

    std::string buildGridCsv(const ObjectiveFunction& function, const Range2D& range, std::pair<int, int> sectionPair, const Vector& anchor, int gridSize)
    {
        std::ostringstream out;
        out << "x,y,f\n";
        const int dim = function.dimension();
        const double dx = (range.maxX - range.minX) / static_cast<double>(gridSize - 1);
        const double dy = (range.maxY - range.minY) / static_cast<double>(gridSize - 1);
        for (int iy = 0; iy < gridSize; ++iy)
        {
            const double y = range.minY + dy * iy;
            for (int ix = 0; ix < gridSize; ++ix)
            {
                const double x = range.minX + dx * ix;
                Vector point = anchor;
                if (static_cast<int>(point.size()) != dim) point = function.defaultSectionAnchor();
                if (static_cast<int>(point.size()) != dim) point = Vector(dim, 0.0);
                if (dim == 2)
                {
                    point = { x, y };
                }
                else
                {
                    point[sectionPair.first] = x;
                    point[sectionPair.second] = y;
                }
                out << std::setprecision(17) << x << ',' << y << ',' << function.evaluate(point) << '\n';
            }
        }
        return out.str();
    }

    std::string buildTrajectoriesCsv(const CaseRunBundle& bundle)
    {
        std::ostringstream out;
        out << "method,iteration,proj_x,proj_y,f,grad_norm,lambda,beta,note\n";
        const int i = bundle.sectionPair.first;
        const int j = bundle.sectionPair.second;
        for (const auto& result : bundle.results)
        {
            for (const auto& row : result.history)
            {
                out << '"' << jsonEscape(result.methodName) << '"' << ','
                    << row.iteration << ','
                    << std::setprecision(17) << row.x[i] << ',' << row.x[j] << ','
                    << row.fx << ',' << row.gradNorm << ','
                    << row.lambda << ',' << row.beta << ','
                    << '"' << jsonEscape(row.note) << '"' << '\n';
            }
        }
        return out.str();
    }

    std::string buildConvergenceCsv(const CaseRunBundle& bundle)
    {
        std::ostringstream out;
        out << "method,iteration,grad_norm,log10_grad_norm,f\n";
        for (const auto& result : bundle.results)
        {
            for (const auto& row : result.history)
            {
                const double safeGrad = std::max(row.gradNorm, 1e-300);
                out << '"' << jsonEscape(result.methodName) << '"' << ','
                    << row.iteration << ','
                    << std::setprecision(17) << row.gradNorm << ','
                    << std::log10(safeGrad) << ','
                    << row.fx << '\n';
            }
        }
        return out.str();
    }

    ComparisonTable buildComparisonFromResults(const ObjectiveFunction& function, const std::vector<OptimizationResult>& results)
    {
        ComparisonTable table;
        table.functionName = function.name();
        if (!function.knownMinimizers().empty()) table.referencePoint = function.knownMinimizers().front();
        for (const auto& result : results)
        {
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
            if (!table.referencePoint.empty()) row.distanceToReference = norm(sub(row.finalPoint, table.referencePoint));
            table.rows.push_back(row);
        }
        return table;
    }

    Vector chooseSectionAnchor(const CaseRunBundle& bundle)
    {
        for (const auto& result : bundle.results)
        {
            if (result.converged && !result.finalPoint.empty()) return result.finalPoint;
        }
        return bundle.spec.function->defaultSectionAnchor();
    }

    CaseRunBundle runCase(const CaseSpec& spec)
    {
        CaseRunBundle bundle;
        bundle.spec = spec;
        bundle.sectionPair = spec.function->defaultSectionPair();

        for (const auto method : { MethodKind::ConjugateGradientFR, MethodKind::ConjugateGradientPR, MethodKind::ModifiedNewton, MethodKind::BFGS })
        {
            bundle.results.push_back(Optimizer::run(method, *spec.function, spec.start, spec.options));
        }
        bundle.comparison = buildComparisonFromResults(*spec.function, bundle.results);
        bundle.sectionAnchor = chooseSectionAnchor(bundle);
        return bundle;
    }

    std::string buildCaseMetaJson(const CaseRunBundle& bundle)
    {
        std::ostringstream out;
        out << "{\n";
        out << "  \"slug\": \"" << jsonEscape(bundle.spec.slug) << "\",\n";
        out << "  \"title\": \"" << jsonEscape(bundle.spec.title) << "\",\n";
        out << "  \"group\": \"" << jsonEscape(bundle.spec.group) << "\",\n";
        out << "  \"functionId\": \"" << jsonEscape(bundle.spec.function->id()) << "\",\n";
        out << "  \"functionName\": \"" << jsonEscape(bundle.spec.function->name()) << "\",\n";
        out << "  \"description\": \"" << jsonEscape(bundle.spec.function->description()) << "\",\n";
        out << "  \"notes\": \"" << jsonEscape(bundle.spec.notes) << "\",\n";
        out << "  \"dimension\": " << bundle.spec.function->dimension() << ",\n";
        out << "  \"start\": " << vectorJson(bundle.spec.start) << ",\n";
        out << "  \"options\": " << optionsJson(bundle.spec.options) << ",\n";
        out << "  \"sectionPair\": [" << (bundle.sectionPair.first + 1) << ',' << (bundle.sectionPair.second + 1) << "],\n";
        out << "  \"sectionAnchor\": " << vectorJson(bundle.sectionAnchor) << ",\n";
        out << "  \"knownMinimizers\": [";
        const auto mins = bundle.spec.function->knownMinimizers();
        for (std::size_t i = 0; i < mins.size(); ++i)
        {
            if (i) out << ',';
            out << vectorJson(mins[i]);
        }
        out << "],\n";
        out << "  \"knownMinimumValue\": " << bundle.spec.function->knownMinimumValue() << ",\n";
        if (const auto* poly = dynamic_cast<const Polynomial10D*>(bundle.spec.function.get()))
        {
            out << "  \"expression\": \"" << jsonEscape(poly->expression()) << "\",\n";
        }
        else if (const auto* teacher = dynamic_cast<const ExplicitTeacherPolynomial*>(bundle.spec.function.get()))
        {
            out << "  \"expression\": \"" << jsonEscape(teacher->expression()) << "\",\n";
        }
        out << "  \"results\": [\n";
        for (std::size_t i = 0; i < bundle.results.size(); ++i)
        {
            const auto& r = bundle.results[i];
            out << "    {\"method\":\"" << jsonEscape(r.methodName)
                << "\",\"converged\":" << (r.converged ? "true" : "false")
                << ",\"iterations\":" << (static_cast<int>(r.history.size()) - 1)
                << ",\"finalPoint\":" << vectorJson(r.finalPoint)
                << ",\"finalValue\":" << r.finalValue
                << ",\"finalGradientNorm\":" << r.finalGradientNorm
                << ",\"functionEvaluations\":" << r.statistics.functionEvaluations
                << ",\"gradientEvaluations\":" << r.statistics.gradientEvaluations
                << ",\"hessianEvaluations\":" << r.statistics.hessianEvaluations
                << ",\"elapsedMilliseconds\":" << r.statistics.elapsedMilliseconds
                << ",\"message\":\"" << jsonEscape(r.message) << "\"}";
            if (i + 1 != bundle.results.size()) out << ',';
            out << '\n';
        }
        out << "  ]\n";
        out << "}\n";
        return out.str();
    }

    std::string buildTopSummaryCsv(const std::vector<CaseRunBundle>& bundles)
    {
        std::ostringstream out;
        out << "group,case_slug,case_title,function_id,method,converged,iterations,f_evals,grad_evals,hess_evals,elapsed_ms,final_value,final_grad_norm,final_point,distance_to_reference,start,epsilon,initial_step,restart\n";
        for (const auto& bundle : bundles)
        {
            for (const auto& row : bundle.comparison.rows)
            {
                const auto& result = *std::find_if(bundle.results.begin(), bundle.results.end(), [&](const OptimizationResult& r) { return r.methodName == row.methodName; });
                out << '"' << jsonEscape(bundle.spec.group) << '"' << ','
                    << '"' << jsonEscape(bundle.spec.slug) << '"' << ','
                    << '"' << jsonEscape(bundle.spec.title) << '"' << ','
                    << '"' << jsonEscape(bundle.spec.function->id()) << '"' << ','
                    << '"' << jsonEscape(row.methodName) << '"' << ','
                    << (row.converged ? "true" : "false") << ','
                    << row.iterations << ','
                    << row.functionEvaluations << ','
                    << row.gradientEvaluations << ','
                    << row.hessianEvaluations << ','
                    << std::setprecision(17) << result.statistics.elapsedMilliseconds << ','
                    << row.finalValue << ','
                    << row.finalGradientNorm << ','
                    << '"' << jsonEscape(vectorToString(row.finalPoint, 8)) << '"' << ','
                    << row.distanceToReference << ','
                    << '"' << jsonEscape(vectorToString(bundle.spec.start, 8)) << '"' << ','
                    << bundle.spec.options.epsilon << ','
                    << bundle.spec.options.initialStep << ','
                    << bundle.spec.options.restartFrequency << '\n';
            }
        }
        return out.str();
    }

    std::string buildManifestJson(const std::vector<CaseRunBundle>& bundles)
    {
        std::ostringstream out;
        out << "{\n  \"generatedAt\": \"" << jsonEscape(nowStamp()) << "\",\n";
        out << "  \"cases\": [\n";
        for (std::size_t i = 0; i < bundles.size(); ++i)
        {
            const auto& b = bundles[i];
            out << "    {\"slug\":\"" << jsonEscape(b.spec.slug)
                << "\",\"group\":\"" << jsonEscape(b.spec.group)
                << "\",\"title\":\"" << jsonEscape(b.spec.title)
                << "\",\"functionId\":\"" << jsonEscape(b.spec.function->id())
                << "\",\"path\":\"" << jsonEscape((b.spec.group + "/" + b.spec.slug)) << "\"}";
            if (i + 1 != bundles.size()) out << ',';
            out << '\n';
        }
        out << "  ]\n}\n";
        return out.str();
    }

    void exportCase(const fs::path& root, const CaseRunBundle& bundle)
    {
        const fs::path dir = root / bundle.spec.group / bundle.spec.slug;
        fs::create_directories(dir);

        writeText(dir / "meta.json", buildCaseMetaJson(bundle));
        writeText(dir / "comparison.csv", buildComparisonCsv(bundle.comparison));

        for (const auto& result : bundle.results)
        {
            writeText(dir / (methodSlug(result.method) + std::string("_iterations.csv")), buildIterationCsv(result));
        }

        const Range2D range = computeProjectedRange(bundle);
        writeText(dir / "surface_grid.csv", buildGridCsv(*bundle.spec.function, range, bundle.sectionPair, bundle.sectionAnchor, 81));
        writeText(dir / "trajectories_projected.csv", buildTrajectoriesCsv(bundle));
        writeText(dir / "convergence.csv", buildConvergenceCsv(bundle));
    }

    void exportReadme(const fs::path& root)
    {
        std::ostringstream out;
        out << "Результаты пакетного выполнения методов оптимизации.\n\n";
        out << "Что лежит в папках:\n";
        out << "- main/        : основные задачи (8 встроенных функций + полином 10D варианта 14)\n";
        out << "- Во всех кейсах прогоняются 4 метода: CG FR, CG PR, мод. Ньютон, BFGS\n";
        out << "- traps/       : сложные и проверочные задачи\n";
        out << "- summary.csv  : сводная таблица по всем кейсам и методам\n";
        out << "- manifest.json: карта файлов\n\n";
        out << "Графики можно восстановить по файлам surface_grid.csv, trajectories_projected.csv и convergence.csv.\n";
        writeText(root / "README.txt", out.str());
    }
}

int main(int argc, char* argv[])
{
    try
    {
        fs::path root = chooseOutputRoot(argc, argv);
        if (root.filename().empty()) root /= ("report_export_" + nowStamp());
        fs::create_directories(root);

        std::cout << "Экспорт в папку: " << root.string() << "\n";

        std::vector<CaseSpec> cases = buildMainCases();
        const auto traps = buildTrapCases();
        cases.insert(cases.end(), traps.begin(), traps.end());

        std::vector<CaseRunBundle> bundles;
        bundles.reserve(cases.size());

        for (const auto& spec : cases)
        {
            std::cout << "[RUN] " << spec.slug << " ... " << std::flush;
            auto bundle = runCase(spec);
            exportCase(root, bundle);
            bundles.push_back(std::move(bundle));
            std::cout << "ok\n";
        }

        writeText(root / "summary.csv", buildTopSummaryCsv(bundles));
        writeText(root / "manifest.json", buildManifestJson(bundles));
        exportReadme(root);

        std::cout << "\nЭкспорт завершён.\n";
        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "Ошибка: " << ex.what() << std::endl;
        return 1;
    }
}
