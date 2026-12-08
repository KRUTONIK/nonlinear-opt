#pragma once

#include <QtWidgets/QMainWindow>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTableWidget>
#include <QTextEdit>

#include "ui_QtWidgetsApplication.h"
#include "PlotWidgets.h"
#include "OptLab/CsvExport.h"
#include "OptLab/VariantFactory.h"

class QtWidgetsApplication : public QMainWindow
{
    Q_OBJECT

public:
    QtWidgetsApplication(QWidget* parent = nullptr);
    ~QtWidgetsApplication();

private slots:
    void onFunctionChanged(int index);
    void onRunAll();
    void onRunSelected();
    void onMethodViewChanged(int index);
    void onApplyPolynomial();
    void onResetStart();
    void onExportCsv();
    void onSavePlots();

private:
    void buildUi();
    void populateFunctions();
    void loadStartForCurrentFunction();
    std::shared_ptr<opt::ObjectiveFunction> currentFunctionFromUi() const;
    opt::Vector parseStartVector(int dimension) const;
    void setStartVector(const opt::Vector& start);
    opt::SolverOptions collectOptions() const;
    void setResults(const std::vector<opt::OptimizationResult>& results);
    void updateIterationTable(int index);
    void updateSummaryTable();
    void refreshPlots();
    QString currentFunctionKey() const;

    void showRunWarnings(const std::vector<opt::OptimizationResult>& results);
    QString buildWarningText(const opt::OptimizationResult& result, const QString& methodName) const;

    Ui::QtWidgetsApplicationClass ui;

    QComboBox* functionCombo_ = nullptr;
    QComboBox* methodRunCombo_ = nullptr;
    QComboBox* methodViewCombo_ = nullptr;
    QLineEdit* startEdit_ = nullptr;
    QDoubleSpinBox* epsilonSpin_ = nullptr;
    QDoubleSpinBox* lambdaSpin_ = nullptr;
    QSpinBox* restartSpin_ = nullptr;
    QSpinBox* maxIterSpin_ = nullptr;
    QSpinBox* axisISpin_ = nullptr;
    QSpinBox* axisJSpin_ = nullptr;
    QPlainTextEdit* polynomialEdit_ = nullptr;
    QTextEdit* infoText_ = nullptr;
    QTableWidget* iterationTable_ = nullptr;
    QTableWidget* summaryTable_ = nullptr;
    TrajectoryPlotWidget* trajectoryPlot_ = nullptr;
    ConvergencePlotWidget* convergencePlot_ = nullptr;

    std::vector<std::shared_ptr<opt::ObjectiveFunction>> builtinFunctions_;
    std::vector<opt::VariantFunctionPreset> variant14_;
    std::vector<opt::OptimizationResult> currentResults_;
    std::shared_ptr<opt::ObjectiveFunction> currentPolynomial_;
};