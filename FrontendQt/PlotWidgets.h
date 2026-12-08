#pragma once

#include <QWidget>
#include <QColor>
#include <QString>
#include <vector>
#include <set>
#include <memory>

#include "OptLab/ObjectiveFunctions.h"
#include "OptLab/OptimizationMethods.h"

struct PlotSeries
{
    QString name;
    QColor color;
    opt::OptimizationResult result;
};

struct TrajectoryPlotModel
{
    std::shared_ptr<opt::ObjectiveFunction> function;
    opt::PlotBounds bounds;
    std::vector<PlotSeries> series;
    bool isSection = false;
    int axisI = 0;
    int axisJ = 1;
    opt::Vector anchor;
    QString title;
    QString subtitle;
};

class TrajectoryPlotWidget : public QWidget
{
    Q_OBJECT
public:
    explicit TrajectoryPlotWidget(QWidget* parent = nullptr);
    void setModel(const TrajectoryPlotModel& model);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    double evaluateAt(double u, double v) const;
    QPointF worldToScreen(double x, double y, const QRectF& area) const;
    void drawAxes(QPainter& painter, const QRectF& area) const;
    void drawContours(QPainter& painter, const QRectF& area) const;
    void drawLegend(QPainter& painter, const QRectF& area) const;
    void drawEmptyState(QPainter& painter, const QRectF& area, const QString& message) const;

    TrajectoryPlotModel model_;
};

class ConvergencePlotWidget : public QWidget
{
    Q_OBJECT
public:
    explicit ConvergencePlotWidget(QWidget* parent = nullptr);
    void setSeries(const std::vector<PlotSeries>& series, double epsilon);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    void drawAxesLabels(QPainter& painter, const QRectF& area) const;
    void drawLegend(QPainter& painter, const QRectF& area) const;

    std::vector<PlotSeries> series_;
    double epsilon_ = 1e-3;
};
