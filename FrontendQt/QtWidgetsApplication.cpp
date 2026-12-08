#include "QtWidgetsApplication.h"

#include <QBoxLayout>
#include <QFileDialog>
#include <QFormLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QLabel>
#include <QMessageBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTabWidget>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace
{
    QColor colorForMethod(opt::MethodKind method)
    {
        switch (method)
        {
        case opt::MethodKind::ConjugateGradientFR: return QColor(214, 48, 49);
        case opt::MethodKind::ConjugateGradientPR: return QColor(230, 126, 34);
        case opt::MethodKind::ModifiedNewton: return QColor(9, 132, 227);
        case opt::MethodKind::BFGS: return QColor(0, 184, 148);
        }
        return Qt::black;
    }

    QString labelForMethod(opt::MethodKind method)
    {
        return QString::fromStdString(opt::Optimizer::methodName(method));
    }

    opt::PlotBounds autoBoundsFromResults(const std::shared_ptr<opt::ObjectiveFunction>& function,
        const std::vector<opt::OptimizationResult>& results,
        const opt::Vector& start,
        int axisI,
        int axisJ)
    {
        opt::PlotBounds bounds = function ? function->defaultPlotBounds() : opt::PlotBounds{};
        if (!function || axisI == axisJ)
        {
            return bounds;
        }

        std::vector<double> xs;
        std::vector<double> ys;
        auto pushPoint = [&](const opt::Vector& p)
            {
                if (static_cast<int>(p.size()) > std::max(axisI, axisJ))
                {
                    xs.push_back(p[axisI]);
                    ys.push_back(p[axisJ]);
                }
            };

        pushPoint(start);
        for (const auto& minimum : function->knownMinimizers())
        {
            pushPoint(minimum);
        }
        for (const auto& result : results)
        {
            for (const auto& row : result.history)
            {
                pushPoint(row.x);
            }
        }

        if (xs.empty())
        {
            return bounds;
        }

        const auto [minXIt, maxXIt] = std::minmax_element(xs.begin(), xs.end());
        const auto [minYIt, maxYIt] = std::minmax_element(ys.begin(), ys.end());
        const double minX = *minXIt;
        const double maxX = *maxXIt;
        const double minY = *minYIt;
        const double maxY = *maxYIt;

        const double padX = std::max(0.8, 0.25 * std::max(maxX - minX, 1e-6));
        const double padY = std::max(0.8, 0.25 * std::max(maxY - minY, 1e-6));

        bounds.xMin = minX - padX;
        bounds.xMax = maxX + padX;
        bounds.yMin = minY - padY;
        bounds.yMax = maxY + padY;
        return bounds;
    }

    QString vectorPreview(const opt::Vector& x, int maxCount = 4)
    {
        QStringList parts;
        for (int i = 0; i < static_cast<int>(x.size()) && i < maxCount; ++i)
        {
            parts << QString::number(x[static_cast<std::size_t>(i)], 'g', 5);
        }
        if (static_cast<int>(x.size()) > maxCount)
        {
            parts << "...";
        }
        return "(" + parts.join(", ") + ")";
    }
}

QtWidgetsApplication::QtWidgetsApplication(QWidget* parent)
    : QMainWindow(parent)
{
    ui.setupUi(this);
    buildUi();
    populateFunctions();
    onFunctionChanged(0);
}

QtWidgetsApplication::~QtWidgetsApplication() {}

QString QtWidgetsApplication::buildWarningText(const opt::OptimizationResult& result, const QString& methodName) const
{
    QStringList issues;

    if (!result.converged)
    {
        issues << "не сошёлся";
    }

    if (result.lineSearchFailed)
    {
        issues << "line search failed";
    }

    if (result.numericalIssue)
    {
        issues << "численная ошибка";
    }

    QString reason = issues.isEmpty() ? "остановка по внутреннему условию" : issues.join(", ");
    const QString message = result.message.empty()
        ? QStringLiteral("—")
        : QString::fromStdString(result.message);

    return QString("%1: %2.\nСообщение: %3")
        .arg(methodName)
        .arg(reason)
        .arg(message);
}

void QtWidgetsApplication::showRunWarnings(const std::vector<opt::OptimizationResult>& results)
{
    if (results.empty())
    {
        statusBar()->showMessage("Нет результатов для отображения", 4000);
        return;
    }

    QStringList warnings;
    for (const auto& result : results)
    {
        const bool hasProblem = (!result.converged) || result.lineSearchFailed || result.numericalIssue;
        if (hasProblem)
        {
            warnings << buildWarningText(result, QString::fromStdString(result.methodName));
        }
    }

    if (!warnings.isEmpty())
    {
        QMessageBox::warning(
            this,
            "Предупреждение о сходимости",
            "Некоторые методы завершились с проблемами:\n\n" + warnings.join("\n\n"));
        statusBar()->showMessage("Есть методы с предупреждениями о сходимости", 8000);
    }
    else
    {
        statusBar()->showMessage("Все методы завершились корректно", 5000);
    }
}

void QtWidgetsApplication::buildUi()
{
    setWindowTitle("Многомерная нелинейная оптимизация");
    resize(1560, 940);

    auto* rootLayout = new QHBoxLayout(ui.centralWidget);
    rootLayout->setContentsMargins(10, 10, 10, 10);
    rootLayout->setSpacing(10);

    auto* leftPanel = new QWidget(ui.centralWidget);
    leftPanel->setMinimumWidth(390);
    auto* leftLayout = new QVBoxLayout(leftPanel);
    leftLayout->setSpacing(10);

    auto* quickHelp = new QLabel(
        "<b>Как работать:</b><br>"
        "1) выберите функцию<br>"
        "2) при необходимости поправьте x<sub>0</sub> и параметры<br>"
        "3) нажмите <b>Запустить выбранный</b> или <b>Запустить все методы</b><br>"
        "4) для полинома 10D график строится как 2D-сечение по выбранным осям.",
        leftPanel);
    quickHelp->setWordWrap(true);
    quickHelp->setTextFormat(Qt::RichText);
    leftLayout->addWidget(quickHelp);

    auto* taskGroup = new QGroupBox("Шаг 1. Задача", leftPanel);
    auto* taskLayout = new QFormLayout(taskGroup);
    taskLayout->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    functionCombo_ = new QComboBox(taskGroup);
    methodRunCombo_ = new QComboBox(taskGroup);
    methodRunCombo_->addItem(labelForMethod(opt::MethodKind::ConjugateGradientFR));
    methodRunCombo_->addItem(labelForMethod(opt::MethodKind::ConjugateGradientPR));
    methodRunCombo_->addItem(labelForMethod(opt::MethodKind::ModifiedNewton));
    methodRunCombo_->addItem(labelForMethod(opt::MethodKind::BFGS));
    taskLayout->addRow("Функция / задача:", functionCombo_);
    taskLayout->addRow("Запуск одного метода:", methodRunCombo_);
    leftLayout->addWidget(taskGroup);

    auto* paramGroup = new QGroupBox("Шаг 2. Старт и параметры", leftPanel);
    auto* paramLayout = new QFormLayout(paramGroup);
    paramLayout->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);

    startEdit_ = new QLineEdit(paramGroup);
    startEdit_->setPlaceholderText("Например: -2, 2  или  -1.5, -2.4, 2.5, 0, ...");

    epsilonSpin_ = new QDoubleSpinBox(paramGroup);
    epsilonSpin_->setDecimals(9);
    epsilonSpin_->setRange(1e-9, 1.0);
    epsilonSpin_->setValue(1e-6);
    epsilonSpin_->setSingleStep(1e-3);

    lambdaSpin_ = new QDoubleSpinBox(paramGroup);
    lambdaSpin_->setDecimals(4);
    lambdaSpin_->setRange(0.001, 10.0);
    lambdaSpin_->setValue(1.0);

    restartSpin_ = new QSpinBox(paramGroup);
    restartSpin_->setRange(0, 100);
    restartSpin_->setValue(2);

    maxIterSpin_ = new QSpinBox(paramGroup);
    maxIterSpin_->setRange(1, 20000);
    maxIterSpin_->setValue(1000);

    axisISpin_ = new QSpinBox(paramGroup);
    axisJSpin_ = new QSpinBox(paramGroup);
    axisISpin_->setRange(1, 10);
    axisJSpin_->setRange(1, 10);
    axisISpin_->setValue(1);
    axisJSpin_->setValue(2);

    paramLayout->addRow("Старт x0:", startEdit_);
    paramLayout->addRow("Точность epsilon:", epsilonSpin_);
    paramLayout->addRow("Начальный шаг lambda0:", lambdaSpin_);
    paramLayout->addRow("Рестарт CG (каждые n шагов):", restartSpin_);
    paramLayout->addRow("Максимум итераций:", maxIterSpin_);
    paramLayout->addRow("Ось сечения i:", axisISpin_);
    paramLayout->addRow("Ось сечения j:", axisJSpin_);
    leftLayout->addWidget(paramGroup);

    auto* polyGroup = new QGroupBox("Шаг 3. Пользовательский полином 10D", leftPanel);
    auto* polyLayout = new QVBoxLayout(polyGroup);
    auto* polyHint = new QLabel("Редактор нужен только для режима <b>Полином 10D</b>. Формат: 9.8*x1^2 - 1.3*x1*x4 + 0.043*x3^6", polyGroup);
    polyHint->setWordWrap(true);
    polyHint->setTextFormat(Qt::RichText);
    polynomialEdit_ = new QPlainTextEdit(polyGroup);
    polynomialEdit_->setPlaceholderText("Например: 9.8*x1^2 + 5.1*x2^2 - 1.3*x1*x4 + 0.043*x3^6");
    polynomialEdit_->setMinimumHeight(140);
    auto* polyButton = new QPushButton("Применить текст как новый полином", polyGroup);
    polyLayout->addWidget(polyHint);
    polyLayout->addWidget(polynomialEdit_);
    polyLayout->addWidget(polyButton);
    leftLayout->addWidget(polyGroup);

    auto* actionsGroup = new QGroupBox("Шаг 4. Запуск и экспорт", leftPanel);
    auto* actionsLayout = new QVBoxLayout(actionsGroup);
    auto* buttonsRow1 = new QHBoxLayout();
    auto* resetButton = new QPushButton("Сбросить x0", actionsGroup);
    auto* runSelectedButton = new QPushButton("Запустить выбранный", actionsGroup);
    auto* runAllButton = new QPushButton("Запустить все методы", actionsGroup);
    buttonsRow1->addWidget(resetButton);
    buttonsRow1->addWidget(runSelectedButton);
    buttonsRow1->addWidget(runAllButton);
    auto* buttonsRow2 = new QHBoxLayout();
    auto* exportCsvButton = new QPushButton("Экспорт таблиц в CSV", actionsGroup);
    auto* savePlotsButton = new QPushButton("Сохранить графики PNG", actionsGroup);
    buttonsRow2->addWidget(exportCsvButton);
    buttonsRow2->addWidget(savePlotsButton);
    actionsLayout->addLayout(buttonsRow1);
    actionsLayout->addLayout(buttonsRow2);
    leftLayout->addWidget(actionsGroup);

    auto* rightPanel = new QSplitter(Qt::Vertical, ui.centralWidget);
    auto* plotTabs = new QTabWidget(rightPanel);
    trajectoryPlot_ = new TrajectoryPlotWidget(plotTabs);
    convergencePlot_ = new ConvergencePlotWidget(plotTabs);
    plotTabs->addTab(trajectoryPlot_, "Изолинии и траектории");
    plotTabs->addTab(convergencePlot_, "График сходимости");

    auto* resultTabs = new QTabWidget(rightPanel);
    auto* tablePage = new QWidget(resultTabs);
    auto* tableLayout = new QVBoxLayout(tablePage);
    auto* methodLabel = new QLabel("Какой результат показывать в таблице итераций:", tablePage);
    methodViewCombo_ = new QComboBox(tablePage);
    tableLayout->addWidget(methodLabel);
    tableLayout->addWidget(methodViewCombo_);

    iterationTable_ = new QTableWidget(tablePage);
    iterationTable_->setColumnCount(7);
    iterationTable_->setHorizontalHeaderLabels({ "k", "x^k", "f(x^k)", "||grad||", "lambda", "beta", "note" });
    iterationTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    iterationTable_->verticalHeader()->setVisible(false);
    iterationTable_->setAlternatingRowColors(true);
    tableLayout->addWidget(iterationTable_);
    resultTabs->addTab(tablePage, "Таблица итераций");

    summaryTable_ = new QTableWidget(resultTabs);
    summaryTable_->setColumnCount(10);
    summaryTable_->setHorizontalHeaderLabels({ "Метод", "Итер.", "f evals", "grad evals", "hess evals", "Время, мс", "f(x*)", "||grad||", "|x-x_ref|", "x*" });
    summaryTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    summaryTable_->verticalHeader()->setVisible(false);
    summaryTable_->setAlternatingRowColors(true);
    resultTabs->addTab(summaryTable_, "Сводная таблица");

    rightPanel->addWidget(plotTabs);
    rightPanel->addWidget(resultTabs);
    rightPanel->setStretchFactor(0, 3);
    rightPanel->setStretchFactor(1, 2);

    rootLayout->addWidget(leftPanel);
    rootLayout->addWidget(rightPanel, 1);

    connect(functionCombo_, &QComboBox::currentIndexChanged, this, &QtWidgetsApplication::onFunctionChanged);
    connect(runAllButton, &QPushButton::clicked, this, &QtWidgetsApplication::onRunAll);
    connect(runSelectedButton, &QPushButton::clicked, this, &QtWidgetsApplication::onRunSelected);
    connect(methodViewCombo_, &QComboBox::currentIndexChanged, this, &QtWidgetsApplication::onMethodViewChanged);
    connect(polyButton, &QPushButton::clicked, this, &QtWidgetsApplication::onApplyPolynomial);
    connect(resetButton, &QPushButton::clicked, this, &QtWidgetsApplication::onResetStart);
    connect(exportCsvButton, &QPushButton::clicked, this, &QtWidgetsApplication::onExportCsv);
    connect(savePlotsButton, &QPushButton::clicked, this, &QtWidgetsApplication::onSavePlots);
    connect(axisISpin_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { refreshPlots(); });
    connect(axisJSpin_, qOverload<int>(&QSpinBox::valueChanged), this, [this](int) { refreshPlots(); });

    statusBar()->showMessage("Готово");
}

void QtWidgetsApplication::populateFunctions()
{
    builtinFunctions_ = opt::createAllBuiltinFunctions();
    variant14_ = opt::createVariant14Presets();
    currentPolynomial_ = std::make_shared<opt::Polynomial10D>(opt::Polynomial10D::createVariant14Default());
    polynomialEdit_->setPlainText(QString::fromStdString(dynamic_cast<opt::Polynomial10D&>(*currentPolynomial_).expression()));

    functionCombo_->clear();

    for (const auto& f : builtinFunctions_)
    {
        QString label = QString::fromStdString(f->name());
        for (const auto& preset : variant14_)
        {
            if (preset.function->id() == f->id())
            {
                label += QString(" [вариант 14, x0=%1]").arg(vectorPreview(preset.start));
                break;
            }
        }
        functionCombo_->addItem(label, QString::fromStdString(f->id()));
    }

    functionCombo_->addItem("Полином 10D [вариант 14 / пользовательский ввод]", "polynomial10d");
}

QString QtWidgetsApplication::currentFunctionKey() const
{
    return functionCombo_->currentData().toString();
}

std::shared_ptr<opt::ObjectiveFunction> QtWidgetsApplication::currentFunctionFromUi() const
{
    const QString key = currentFunctionKey();
    if (key == "polynomial10d")
    {
        return currentPolynomial_;
    }

    for (const auto& preset : variant14_)
    {
        if (QString::fromStdString(preset.function->id()) == key)
        {
            return preset.function;
        }
    }

    for (const auto& function : builtinFunctions_)
    {
        if (QString::fromStdString(function->id()) == key)
        {
            return function;
        }
    }

    return builtinFunctions_.front();
}

opt::Vector QtWidgetsApplication::parseStartVector(int dimension) const
{
    std::stringstream stream(startEdit_->text().toStdString());
    opt::Vector values;
    std::string token;
    while (std::getline(stream, token, ','))
    {
        if (!token.empty())
        {
            values.push_back(std::stod(token));
        }
    }

    if (values.size() < static_cast<std::size_t>(dimension))
    {
        values.resize(static_cast<std::size_t>(dimension), 0.0);
    }
    else if (values.size() > static_cast<std::size_t>(dimension))
    {
        values.resize(static_cast<std::size_t>(dimension));
    }
    return values;
}

void QtWidgetsApplication::setStartVector(const opt::Vector& start)
{
    QStringList parts;
    for (double value : start)
    {
        parts << QString::number(value, 'g', 10);
    }
    startEdit_->setText(parts.join(", "));
}

void QtWidgetsApplication::loadStartForCurrentFunction()
{
    const auto function = currentFunctionFromUi();
    if (!function)
    {
        return;
    }

    if (function->id() == "polynomial10d")
    {
        setStartVector(function->defaultStart());
        return;
    }

    for (const auto& preset : variant14_)
    {
        if (preset.function->id() == function->id())
        {
            setStartVector(preset.start);
            return;
        }
    }
    setStartVector(function->defaultStart());
}

opt::SolverOptions QtWidgetsApplication::collectOptions() const
{
    opt::SolverOptions options;
    options.epsilon = epsilonSpin_->value();
    options.initialStep = lambdaSpin_->value();
    options.restartFrequency = restartSpin_->value();
    options.maxIterations = maxIterSpin_->value();
    return options;
}

void QtWidgetsApplication::onFunctionChanged(int)
{
    loadStartForCurrentFunction();

    const auto function = currentFunctionFromUi();
    if (!function)
    {
        return;
    }

    if (function->isTwoDimensional())
    {
        axisISpin_->setRange(1, 2);
        axisJSpin_->setRange(1, 2);
    }
    else
    {
        axisISpin_->setRange(1, function->dimension());
        axisJSpin_->setRange(1, function->dimension());
    }

    const auto section = function->defaultSectionPair();
    axisISpin_->setValue(section.first + 1);
    axisJSpin_->setValue(section.second + 1);

    currentResults_.clear();
    methodViewCombo_->clear();
    iterationTable_->setRowCount(0);
    summaryTable_->setRowCount(0);
    refreshPlots();
    statusBar()->showMessage("Выбрана функция: " + functionCombo_->currentText(), 3000);
}

void QtWidgetsApplication::setResults(const std::vector<opt::OptimizationResult>& results)
{
    currentResults_ = results;
    methodViewCombo_->clear();
    for (const auto& result : currentResults_)
    {
        methodViewCombo_->addItem(QString::fromStdString(result.methodName));
    }
    updateIterationTable(0);
    updateSummaryTable();
    refreshPlots();
}

void QtWidgetsApplication::onRunAll()
{
    try
    {
        const auto function = currentFunctionFromUi();
        const auto start = parseStartVector(function->dimension());
        const auto options = collectOptions();

        std::vector<opt::OptimizationResult> results;
        results.push_back(opt::Optimizer::run(opt::MethodKind::ConjugateGradientFR, *function, start, options));
        results.push_back(opt::Optimizer::run(opt::MethodKind::ConjugateGradientPR, *function, start, options));
        results.push_back(opt::Optimizer::run(opt::MethodKind::ModifiedNewton, *function, start, options));
        results.push_back(opt::Optimizer::run(opt::MethodKind::BFGS, *function, start, options));

        setResults(results);
        showRunWarnings(results);
    }
    catch (const std::exception& ex)
    {
        QMessageBox::critical(this, "Ошибка запуска", ex.what());
        statusBar()->showMessage("Ошибка запуска метода", 5000);
    }
}

void QtWidgetsApplication::onRunSelected()
{
    try
    {
        const auto function = currentFunctionFromUi();
        const auto start = parseStartVector(function->dimension());
        const auto options = collectOptions();
        const auto method = static_cast<opt::MethodKind>(methodRunCombo_->currentIndex());
        const auto result = opt::Optimizer::run(method, *function, start, options);

        setResults({ result });
        showRunWarnings(std::vector<opt::OptimizationResult>{ result });
    }
    catch (const std::exception& ex)
    {
        QMessageBox::critical(this, "Ошибка запуска", ex.what());
        statusBar()->showMessage("Ошибка запуска метода", 5000);
    }
}

void QtWidgetsApplication::updateIterationTable(int index)
{
    if (index < 0 || index >= static_cast<int>(currentResults_.size()))
    {
        iterationTable_->setRowCount(0);
        return;
    }

    const auto& result = currentResults_[static_cast<std::size_t>(index)];
    iterationTable_->setRowCount(static_cast<int>(result.history.size()));
    for (int row = 0; row < static_cast<int>(result.history.size()); ++row)
    {
        const auto& item = result.history[static_cast<std::size_t>(row)];
        iterationTable_->setItem(row, 0, new QTableWidgetItem(QString::number(item.iteration)));
        iterationTable_->setItem(row, 1, new QTableWidgetItem(QString::fromStdString(opt::vectorToString(item.x, 6))));
        iterationTable_->setItem(row, 2, new QTableWidgetItem(QString::number(item.fx, 'g', 10)));
        iterationTable_->setItem(row, 3, new QTableWidgetItem(QString::number(item.gradNorm, 'g', 10)));
        iterationTable_->setItem(row, 4, new QTableWidgetItem(std::isnan(item.lambda) ? "—" : QString::number(item.lambda, 'g', 10)));
        iterationTable_->setItem(row, 5, new QTableWidgetItem(std::isnan(item.beta) ? "—" : QString::number(item.beta, 'g', 10)));
        iterationTable_->setItem(row, 6, new QTableWidgetItem(QString::fromStdString(item.note)));
    }
}

void QtWidgetsApplication::updateSummaryTable()
{
    const auto function = currentFunctionFromUi();
    opt::Vector reference;
    if (!function->knownMinimizers().empty())
    {
        reference = function->knownMinimizers().front();
    }

    summaryTable_->setRowCount(static_cast<int>(currentResults_.size()));
    for (int row = 0; row < static_cast<int>(currentResults_.size()); ++row)
    {
        const auto& result = currentResults_[static_cast<std::size_t>(row)];
        const double distance = reference.empty() ? std::numeric_limits<double>::quiet_NaN() : opt::norm(opt::sub(result.finalPoint, reference));
        summaryTable_->setItem(row, 0, new QTableWidgetItem(QString::fromStdString(result.methodName)));
        summaryTable_->setItem(row, 1, new QTableWidgetItem(QString::number(std::max<int>(0, static_cast<int>(result.history.size()) - 1))));
        summaryTable_->setItem(row, 2, new QTableWidgetItem(QString::number(result.statistics.functionEvaluations)));
        summaryTable_->setItem(row, 3, new QTableWidgetItem(QString::number(result.statistics.gradientEvaluations)));
        summaryTable_->setItem(row, 4, new QTableWidgetItem(QString::number(result.statistics.hessianEvaluations)));
        summaryTable_->setItem(row, 5, new QTableWidgetItem(QString::number(result.statistics.elapsedMilliseconds, 'f', 3)));
        summaryTable_->setItem(row, 6, new QTableWidgetItem(QString::number(result.finalValue, 'g', 10)));
        summaryTable_->setItem(row, 7, new QTableWidgetItem(QString::number(result.finalGradientNorm, 'g', 10)));
        summaryTable_->setItem(row, 8, new QTableWidgetItem(std::isnan(distance) ? "n/a" : QString::number(distance, 'g', 10)));
        summaryTable_->setItem(row, 9, new QTableWidgetItem(QString::fromStdString(opt::vectorToString(result.finalPoint, 6))));
    }
}

void QtWidgetsApplication::refreshPlots()
{
    TrajectoryPlotModel model;
    model.function = currentFunctionFromUi();
    if (!model.function)
    {
        trajectoryPlot_->setModel(model);
        convergencePlot_->setSeries({}, epsilonSpin_->value());
        return;
    }

    const int maxAxis = model.function->dimension();
    int axisI = std::clamp(axisISpin_->value() - 1, 0, std::max(0, maxAxis - 1));
    int axisJ = std::clamp(axisJSpin_->value() - 1, 0, std::max(0, maxAxis - 1));
    if (axisI == axisJ && maxAxis > 1)
    {
        axisJ = (axisI + 1) % maxAxis;
    }

    model.axisI = axisI;
    model.axisJ = axisJ;
    model.isSection = !model.function->isTwoDimensional();

    const auto start = parseStartVector(model.function->dimension());
    model.anchor = start;
    if (model.isSection && !currentResults_.empty())
    {
        auto best = std::min_element(currentResults_.begin(), currentResults_.end(),
            [](const auto& a, const auto& b) { return a.finalValue < b.finalValue; });
        model.anchor = best->finalPoint;
    }

    model.bounds = autoBoundsFromResults(model.function, currentResults_, start, axisI, axisJ);
    model.title = model.isSection ? QString("Сечение по x%1 и x%2").arg(axisI + 1).arg(axisJ + 1)
        : QString("Изолинии функции %1").arg(QString::fromStdString(model.function->name()));
    model.subtitle = model.isSection
        ? QString("Остальные переменные фиксированы в опорной точке %1").arg(vectorPreview(model.anchor))
        : QString("Старт: %1").arg(vectorPreview(start));

    std::vector<PlotSeries> plotSeries;
    for (const auto& result : currentResults_)
    {
        plotSeries.push_back({ QString::fromStdString(result.methodName), colorForMethod(result.method), result });
    }
    model.series = plotSeries;

    trajectoryPlot_->setModel(model);
    convergencePlot_->setSeries(plotSeries, epsilonSpin_->value());
}

void QtWidgetsApplication::onMethodViewChanged(int index)
{
    updateIterationTable(index);
}

void QtWidgetsApplication::onApplyPolynomial()
{
    try
    {
        opt::Vector start(10, 0.0);
        const auto typed = parseStartVector(10);
        for (std::size_t i = 0; i < start.size(); ++i)
        {
            start[i] = typed[i];
        }
        currentPolynomial_ = std::make_shared<opt::Polynomial10D>(opt::Polynomial10D::parse(polynomialEdit_->toPlainText().toStdString(), start));
        functionCombo_->setCurrentIndex(functionCombo_->findData("polynomial10d"));
        onFunctionChanged(functionCombo_->currentIndex());
        statusBar()->showMessage("Полином успешно применён", 4000);
    }
    catch (const std::exception& ex)
    {
        QMessageBox::critical(this, "Ошибка в полиноме", ex.what());
        statusBar()->showMessage("Ошибка в полиноме", 5000);
    }
}

void QtWidgetsApplication::onResetStart()
{
    loadStartForCurrentFunction();
    refreshPlots();
    statusBar()->showMessage("Стартовая точка сброшена", 3000);
}

void QtWidgetsApplication::onExportCsv()
{
    if (currentResults_.empty())
    {
        QMessageBox::information(this, "Экспорт", "Сначала запустите хотя бы один метод.");
        statusBar()->showMessage("Нет результатов для экспорта", 3000);
        return;
    }

    const QString fileName = QFileDialog::getSaveFileName(this, "Сохранить CSV", QString(), "CSV files (*.csv)");
    if (fileName.isEmpty())
    {
        return;
    }

    std::ofstream file(fileName.toStdString(), std::ios::binary);
    if (!file)
    {
        QMessageBox::critical(this, "Экспорт", "Не удалось открыть файл.");
        statusBar()->showMessage("Не удалось открыть CSV-файл", 5000);
        return;
    }

    for (const auto& result : currentResults_)
    {
        file << opt::buildIterationCsv(result) << "\n";
    }
    QMessageBox::information(this, "Экспорт", "CSV сохранён.");
    statusBar()->showMessage("CSV сохранён", 4000);
}

void QtWidgetsApplication::onSavePlots()
{
    const QString path = QFileDialog::getSaveFileName(this, "Сохранить траекторию", QString(), "PNG files (*.png)");
    if (path.isEmpty())
    {
        return;
    }
    trajectoryPlot_->grab().save(path);
    const QString convergencePath = path.left(path.lastIndexOf('.')) + "_convergence.png";
    convergencePlot_->grab().save(convergencePath);
    QMessageBox::information(this, "PNG", "Графики сохранены.");
    statusBar()->showMessage("PNG-графики сохранены", 4000);
}