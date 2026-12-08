#include "PlotWidgets.h"

#include <QPainter>
#include <QPaintEvent>
#include <QPolygonF>
#include <algorithm>
#include <cmath>
#include <limits>

namespace
{
    QPointF interpolatePoint(double level, double x1, double y1, double z1, double x2, double y2, double z2)
    {
        const double denom = (z2 - z1);
        const double t = std::abs(denom) < 1e-12 ? 0.5 : (level - z1) / denom;
        return QPointF(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t);
    }

    double quantile(std::vector<double> values, double q)
    {
        if (values.empty())
        {
            return 0.0;
        }
        std::sort(values.begin(), values.end());
        const auto idx = static_cast<std::size_t>(std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1));
        return values[idx];
    }

    QColor blendColor(const QColor& a, const QColor& b, double t)
    {
        t = std::clamp(t, 0.0, 1.0);
        return QColor(
            static_cast<int>(a.red() + (b.red() - a.red()) * t),
            static_cast<int>(a.green() + (b.green() - a.green()) * t),
            static_cast<int>(a.blue() + (b.blue() - a.blue()) * t));
    }
}

TrajectoryPlotWidget::TrajectoryPlotWidget(QWidget* parent)
    : QWidget(parent)
{
    setMinimumHeight(320);
    setAutoFillBackground(true);
}

void TrajectoryPlotWidget::setModel(const TrajectoryPlotModel& model)
{
    model_ = model;
    update();
}

double TrajectoryPlotWidget::evaluateAt(double u, double v) const
{
    if (!model_.function)
    {
        return 0.0;
    }

    opt::Vector point = model_.anchor;
    if (point.empty())
    {
        point = model_.function->defaultSectionAnchor();
    }

    if (model_.function->isTwoDimensional())
    {
        point = {u, v};
    }
    else
    {
        if (point.size() != static_cast<std::size_t>(model_.function->dimension()))
        {
            point = opt::Vector(model_.function->dimension(), 0.0);
        }
        point[model_.axisI] = u;
        point[model_.axisJ] = v;
    }
    return model_.function->evaluate(point);
}

QPointF TrajectoryPlotWidget::worldToScreen(double x, double y, const QRectF& area) const
{
    const auto& b = model_.bounds;
    const double sx = area.left() + (x - b.xMin) / std::max(b.xMax - b.xMin, 1e-9) * area.width();
    const double sy = area.bottom() - (y - b.yMin) / std::max(b.yMax - b.yMin, 1e-9) * area.height();
    return QPointF(sx, sy);
}

void TrajectoryPlotWidget::drawEmptyState(QPainter& painter, const QRectF& area, const QString& message) const
{
    painter.setPen(QColor(90, 90, 90));
    painter.drawRect(area);
    painter.drawText(area, Qt::AlignCenter | Qt::TextWordWrap, message);
}

void TrajectoryPlotWidget::drawAxes(QPainter& painter, const QRectF& area) const
{
    painter.setPen(QPen(QColor(170, 170, 170), 1));
    if (model_.bounds.xMin <= 0.0 && model_.bounds.xMax >= 0.0)
    {
        const QPointF p1 = worldToScreen(0.0, model_.bounds.yMin, area);
        const QPointF p2 = worldToScreen(0.0, model_.bounds.yMax, area);
        painter.drawLine(p1, p2);
    }
    if (model_.bounds.yMin <= 0.0 && model_.bounds.yMax >= 0.0)
    {
        const QPointF p1 = worldToScreen(model_.bounds.xMin, 0.0, area);
        const QPointF p2 = worldToScreen(model_.bounds.xMax, 0.0, area);
        painter.drawLine(p1, p2);
    }

    painter.setPen(Qt::black);
    painter.drawRect(area);

    const QString xLabel = QString("x%1").arg(model_.axisI + 1);
    const QString yLabel = QString("x%1").arg(model_.axisJ + 1);
    painter.drawText(area.bottomRight() + QPointF(-34.0, 22.0), xLabel);
    painter.save();
    painter.translate(area.topLeft() + QPointF(-38.0, 36.0));
    painter.rotate(-90.0);
    painter.drawText(QPointF(0.0, 0.0), yLabel);
    painter.restore();
}

void TrajectoryPlotWidget::drawContours(QPainter& painter, const QRectF& area) const
{
    if (!model_.function)
    {
        return;
    }

    constexpr int gridSize = 70;
    std::vector<double> values(static_cast<std::size_t>(gridSize * gridSize), 0.0);
    std::vector<double> finiteValues;
    finiteValues.reserve(values.size());

    for (int iy = 0; iy < gridSize; ++iy)
    {
        const double y = model_.bounds.yMin + (model_.bounds.yMax - model_.bounds.yMin) * iy / (gridSize - 1);
        for (int ix = 0; ix < gridSize; ++ix)
        {
            const double x = model_.bounds.xMin + (model_.bounds.xMax - model_.bounds.xMin) * ix / (gridSize - 1);
            double value = evaluateAt(x, y);
            if (!std::isfinite(value))
            {
                value = 0.0;
            }
            values[static_cast<std::size_t>(iy * gridSize + ix)] = value;
            finiteValues.push_back(value);
        }
    }

    if (finiteValues.empty())
    {
        return;
    }

    const double low = quantile(finiteValues, 0.05);
    const double high = quantile(finiteValues, 0.80);
    if (!(high > low))
    {
        return;
    }

    for (int iy = 0; iy < gridSize - 1; ++iy)
    {
        for (int ix = 0; ix < gridSize - 1; ++ix)
        {
            const double x0 = model_.bounds.xMin + (model_.bounds.xMax - model_.bounds.xMin) * ix / (gridSize - 1);
            const double x1 = model_.bounds.xMin + (model_.bounds.xMax - model_.bounds.xMin) * (ix + 1) / (gridSize - 1);
            const double y0 = model_.bounds.yMin + (model_.bounds.yMax - model_.bounds.yMin) * iy / (gridSize - 1);
            const double y1 = model_.bounds.yMin + (model_.bounds.yMax - model_.bounds.yMin) * (iy + 1) / (gridSize - 1);
            const double z = values[static_cast<std::size_t>(iy * gridSize + ix)];
            const double clipped = std::clamp(z, low, high);
            const double t = (clipped - low) / (high - low);
            const QColor cellColor = blendColor(QColor(247, 250, 255), QColor(209, 224, 248), t);
            painter.fillRect(QRectF(worldToScreen(x0, y1, area), worldToScreen(x1, y0, area)), cellColor);
        }
    }

    std::vector<double> levels;
    for (int i = 1; i <= 10; ++i)
    {
        levels.push_back(low + (high - low) * i / 11.0);
    }

    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setPen(QPen(QColor(110, 130, 170), 1));

    for (double level : levels)
    {
        for (int iy = 0; iy < gridSize - 1; ++iy)
        {
            for (int ix = 0; ix < gridSize - 1; ++ix)
            {
                const double x0 = model_.bounds.xMin + (model_.bounds.xMax - model_.bounds.xMin) * ix / (gridSize - 1);
                const double x1 = model_.bounds.xMin + (model_.bounds.xMax - model_.bounds.xMin) * (ix + 1) / (gridSize - 1);
                const double y0 = model_.bounds.yMin + (model_.bounds.yMax - model_.bounds.yMin) * iy / (gridSize - 1);
                const double y1 = model_.bounds.yMin + (model_.bounds.yMax - model_.bounds.yMin) * (iy + 1) / (gridSize - 1);

                const double z00 = values[static_cast<std::size_t>(iy * gridSize + ix)];
                const double z10 = values[static_cast<std::size_t>(iy * gridSize + ix + 1)];
                const double z11 = values[static_cast<std::size_t>((iy + 1) * gridSize + ix + 1)];
                const double z01 = values[static_cast<std::size_t>((iy + 1) * gridSize + ix)];

                QVector<QPointF> points;
                auto testEdge = [&](double xa, double ya, double za, double xb, double yb, double zb)
                {
                    if ((za <= level && zb > level) || (za > level && zb <= level))
                    {
                        points.push_back(interpolatePoint(level, xa, ya, za, xb, yb, zb));
                    }
                };

                testEdge(x0, y0, z00, x1, y0, z10);
                testEdge(x1, y0, z10, x1, y1, z11);
                testEdge(x1, y1, z11, x0, y1, z01);
                testEdge(x0, y1, z01, x0, y0, z00);

                if (points.size() == 2)
                {
                    painter.drawLine(worldToScreen(points[0].x(), points[0].y(), area),
                                     worldToScreen(points[1].x(), points[1].y(), area));
                }
                else if (points.size() == 4)
                {
                    painter.drawLine(worldToScreen(points[0].x(), points[0].y(), area),
                                     worldToScreen(points[1].x(), points[1].y(), area));
                    painter.drawLine(worldToScreen(points[2].x(), points[2].y(), area),
                                     worldToScreen(points[3].x(), points[3].y(), area));
                }
            }
        }
    }
}

void TrajectoryPlotWidget::drawLegend(QPainter& painter, const QRectF& area) const
{
    const bool hasSubtitle = !model_.subtitle.trimmed().isEmpty();

    const qreal legendWidth = 330.0;
    const qreal legendHeight =
        120.0 +
        (hasSubtitle ? 22.0 : 0.0) +                           // блок обозначений
        static_cast<qreal>(model_.series.size()) * 26.0;

    const QRectF legendRect(
        area.right() - legendWidth - 8.0,
        area.top() + 10.0,
        legendWidth,
        legendHeight
    );

    painter.setPen(QPen(QColor(120, 120, 120), 1));
    painter.setBrush(QColor(255, 255, 255, 238));
    painter.drawRoundedRect(legendRect, 10.0, 10.0);

    // Заголовок
    painter.setPen(Qt::black);
    painter.setFont(QFont("Segoe UI", 9, QFont::Bold));
    painter.drawText(
        QRectF(legendRect.left() + 10.0, legendRect.top() + 6.0, legendRect.width() - 20.0, 18.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        model_.title.isEmpty() ? QStringLiteral("Легенда") : model_.title
    );

    qreal y = legendRect.top() + 26.0;

    // Подзаголовок
    if (hasSubtitle)
    {
        painter.setPen(QColor(80, 80, 80));
        painter.setFont(QFont("Segoe UI", 8));
        painter.drawText(
            QRectF(legendRect.left() + 10.0, y, legendRect.width() - 20.0, 18.0),
            Qt::AlignLeft | Qt::AlignVCenter,
            model_.subtitle
        );
        y += 22.0;
    }

    // Раздел "обозначения"
    painter.setPen(QColor(60, 60, 60));
    painter.setFont(QFont("Segoe UI", 8, QFont::Bold));
    painter.drawText(QRectF(legendRect.left() + 10.0, y, 120.0, 16.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Обозначения"));
    y += 18.0;

    painter.setFont(QFont("Segoe UI", 8));

    // Старт
    painter.setPen(QPen(Qt::black, 1.2));
    painter.setBrush(Qt::white);
    painter.drawRect(QRectF(legendRect.left() + 12.0, y + 2.0, 9.0, 9.0));
    painter.setPen(QColor(50, 50, 50));
    painter.drawText(QRectF(legendRect.left() + 30.0, y - 2.0, 180.0, 16.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("стартовая точка"));
    y += 18.0;

    // Найденный минимум
    painter.setPen(QPen(QColor(40, 40, 40), 1.2));
    painter.setBrush(QColor(40, 40, 40));
    painter.drawEllipse(QPointF(legendRect.left() + 16.5, y + 6.5), 4.5, 4.5);
    painter.setPen(QColor(50, 50, 50));
    painter.drawText(QRectF(legendRect.left() + 30.0, y - 2.0, 180.0, 16.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("найденный минимум"));
    y += 18.0;

    // Точный минимум
    painter.setPen(QPen(QColor(123, 31, 162), 1.4));
    painter.drawLine(QPointF(legendRect.left() + 12.0, y + 6.0), QPointF(legendRect.left() + 21.0, y + 6.0));
    painter.drawLine(QPointF(legendRect.left() + 16.5, y + 1.5), QPointF(legendRect.left() + 16.5, y + 10.5));
    painter.drawLine(QPointF(legendRect.left() + 13.3, y + 2.8), QPointF(legendRect.left() + 19.7, y + 9.2));
    painter.drawLine(QPointF(legendRect.left() + 19.7, y + 2.8), QPointF(legendRect.left() + 13.3, y + 9.2));
    painter.setPen(QColor(50, 50, 50));
    painter.drawText(QRectF(legendRect.left() + 30.0, y - 2.0, 180.0, 16.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("известный минимум"));
    y += 24.0;

    // Раздел "методы"
    painter.setPen(QColor(60, 60, 60));
    painter.setFont(QFont("Segoe UI", 8, QFont::Bold));
    painter.drawText(QRectF(legendRect.left() + 10.0, y, 120.0, 16.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Методы"));
    y += 18.0;

    painter.setFont(QFont("Segoe UI", 8));

    for (const auto& item : model_.series)
    {
        painter.setPen(QPen(item.color, 2.2));
        painter.drawLine(QPointF(legendRect.left() + 12.0, y + 7.0),
            QPointF(legendRect.left() + 38.0, y + 7.0));

        painter.setBrush(item.color);
        painter.setPen(QPen(item.color, 1.4));
        painter.drawEllipse(QPointF(legendRect.left() + 38.0, y + 7.0), 4.2, 4.2);

        const int iters = std::max<int>(0, static_cast<int>(item.result.history.size()) - 1);
        const QString text = QString("%1 — %2 ит., %3 мс")
            .arg(item.name)
            .arg(iters)
            .arg(item.result.statistics.elapsedMilliseconds, 0, 'f', 3);

        painter.setPen(Qt::black);
        painter.drawText(QRectF(legendRect.left() + 48.0, y - 2.0, legendRect.width() - 58.0, 18.0),
            Qt::AlignLeft | Qt::AlignVCenter,
            text);

        y += 24.0;
    }
}

void ConvergencePlotWidget::drawAxesLabels(QPainter& painter, const QRectF& area) const
{
    painter.setPen(Qt::black);
    painter.setFont(QFont("Segoe UI", 9));

    // Подпись оси X
    const QRectF xLabelRect(area.left(), area.bottom() + 10.0, area.width(), 24.0);
    painter.drawText(
        xLabelRect,
        Qt::AlignHCenter | Qt::AlignTop,
        QStringLiteral("Итерация k"));

    // Подпись оси Y
    painter.save();
    painter.translate(area.left() - 48.0, area.center().y());
    painter.rotate(-90.0);
    painter.drawText(
        QRectF(-area.height() * 0.5, -12.0, area.height(), 24.0),
        Qt::AlignCenter,
        QStringLiteral("log10 ||∇f(x_k)||"));
    painter.restore();
}

void ConvergencePlotWidget::drawLegend(QPainter& painter, const QRectF& area) const
{
    const qreal legendWidth = 250.0;
    const qreal legendHeight = 54.0 + static_cast<qreal>(series_.size()) * 24.0;

    const QRectF legendRect(
        area.right() + 12.0,
        area.top() + 8.0,
        legendWidth,
        legendHeight);

    painter.setPen(QPen(QColor(120, 120, 120), 1));
    painter.setBrush(QColor(255, 255, 255, 238));
    painter.drawRoundedRect(legendRect, 10.0, 10.0);

    painter.setPen(Qt::black);
    painter.setFont(QFont("Segoe UI", 9, QFont::Bold));
    painter.drawText(
        QRectF(legendRect.left() + 10.0, legendRect.top() + 6.0, legendRect.width() - 20.0, 18.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("Легенда"));

    qreal y = legendRect.top() + 30.0;

    // Линия epsilon
    painter.setPen(QPen(QColor(160, 160, 160), 1.2, Qt::DashLine));
    painter.drawLine(
        QPointF(legendRect.left() + 12.0, y + 7.0),
        QPointF(legendRect.left() + 38.0, y + 7.0));

    painter.setPen(Qt::black);
    painter.setFont(QFont("Segoe UI", 8));
    painter.drawText(
        QRectF(legendRect.left() + 48.0, y - 2.0, legendRect.width() - 58.0, 18.0),
        Qt::AlignLeft | Qt::AlignVCenter,
        QStringLiteral("порог ε = %1").arg(epsilon_, 0, 'g', 6));

    y += 24.0;

    for (const auto& s : series_)
    {
        painter.setPen(QPen(s.color, 2.4));
        painter.drawLine(
            QPointF(legendRect.left() + 12.0, y + 7.0),
            QPointF(legendRect.left() + 38.0, y + 7.0));

        const int iters = std::max<int>(0, static_cast<int>(s.result.history.size()) - 1);
        const QString text = QString("%1 — %2 ит., %3 мс")
            .arg(s.name)
            .arg(iters)
            .arg(s.result.statistics.elapsedMilliseconds, 0, 'f', 3);

        painter.setPen(Qt::black);
        painter.drawText(
            QRectF(legendRect.left() + 48.0, y - 2.0, legendRect.width() - 58.0, 18.0),
            Qt::AlignLeft | Qt::AlignVCenter,
            text);

        y += 24.0;
    }
}

void TrajectoryPlotWidget::paintEvent(QPaintEvent* event)
{
    QWidget::paintEvent(event);
    QPainter painter(this);
    painter.fillRect(rect(), QColor(248, 248, 248));
    painter.setRenderHint(QPainter::Antialiasing, true);

    const QRectF area = rect().adjusted(60.0, 20.0, -20.0, -50.0);
    if (area.width() <= 10.0 || area.height() <= 10.0)
    {
        return;
    }

    if (!model_.function)
    {
        drawEmptyState(painter, area, QStringLiteral("Выберите функцию и запустите метод."));
        return;
    }

    if (model_.axisI == model_.axisJ)
    {
        drawEmptyState(painter, area, QStringLiteral("Для графика нужно выбрать разные оси сечения i и j."));
        return;
    }

    drawContours(painter, area);
    drawAxes(painter, area);

    painter.setClipRect(area.adjusted(-5.0, -5.0, 5.0, 5.0));
    for (const auto& s : model_.series)
    {
        if (s.result.history.empty())
        {
            continue;
        }

        QPolygonF polyline;
        for (const auto& row : s.result.history)
        {
            if (static_cast<int>(row.x.size()) <= std::max(model_.axisI, model_.axisJ))
            {
                continue;
            }
            const double u = row.x[model_.axisI];
            const double v = row.x[model_.axisJ];
            polyline << worldToScreen(u, v, area);
        }

        if (polyline.isEmpty())
        {
            continue;
        }

        painter.setPen(QPen(s.color, 2.5));
        painter.drawPolyline(polyline);

        painter.setBrush(Qt::white);
        painter.setPen(QPen(s.color, 2));
        painter.drawRect(QRectF(polyline.first() - QPointF(4.0, 4.0), QSizeF(8.0, 8.0)));
        painter.setBrush(s.color);
        painter.drawEllipse(polyline.last(), 5.0, 5.0);
    }

    if (model_.function)
    {
        painter.setPen(QPen(QColor(123, 31, 162), 1.5));
        painter.setBrush(Qt::NoBrush);

        for (const auto& minimum : model_.function->knownMinimizers())
        {
            if (static_cast<int>(minimum.size()) <= std::max(model_.axisI, model_.axisJ))
            {
                continue;
            }

            const QPointF p = worldToScreen(minimum[model_.axisI], minimum[model_.axisJ], area);

            painter.drawLine(p + QPointF(-6.0, 0.0), p + QPointF(6.0, 0.0));
            painter.drawLine(p + QPointF(0.0, -6.0), p + QPointF(0.0, 6.0));
            painter.drawLine(p + QPointF(-4.5, -4.5), p + QPointF(4.5, 4.5));
            painter.drawLine(p + QPointF(4.5, -4.5), p + QPointF(-4.5, 4.5));
        }
    }

    painter.setClipping(false);
    drawLegend(painter, area);
}

ConvergencePlotWidget::ConvergencePlotWidget(QWidget* parent)
    : QWidget(parent)
{
    setMinimumHeight(220);
}

void ConvergencePlotWidget::setSeries(const std::vector<PlotSeries>& series, double epsilon)
{
    series_ = series;
    epsilon_ = epsilon;
    update();
}

void ConvergencePlotWidget::paintEvent(QPaintEvent* event)
{
    QWidget::paintEvent(event);
    QPainter painter(this);
    painter.fillRect(rect(), QColor(248, 248, 248));
    painter.setRenderHint(QPainter::Antialiasing, true);

    constexpr qreal legendWidth = 250.0;
    const QRectF area = rect().adjusted(70.0, 20.0, -(legendWidth + 24.0), -55.0);

    painter.setPen(Qt::black);
    painter.drawRect(area);

    if (series_.empty())
    {
        painter.drawText(area, Qt::AlignCenter, QStringLiteral("Нет данных для графика сходимости"));
        drawAxesLabels(painter, area);
        return;
    }

    const double safeEpsilon = std::max(epsilon_, 1e-16);

    int maxIter = 1;
    double minY = std::log10(safeEpsilon) - 1.0;
    double maxY = minY + 6.0;

    for (const auto& s : series_)
    {
        maxIter = std::max<int>(maxIter, static_cast<int>(s.result.history.size()) - 1);
        for (const auto& row : s.result.history)
        {
            const double value = std::log10(std::max(row.gradNorm, 1e-16));
            minY = std::min(minY, value);
            maxY = std::max(maxY, value);
        }
    }

    auto mapPoint = [&](double iter, double value)
        {
            const double x = area.left() + (maxIter == 0 ? 0.0 : iter / maxIter) * area.width();
            const double y = area.bottom() - (value - minY) / std::max(maxY - minY, 1e-6) * area.height();
            return QPointF(x, y);
        };

    // Линия порога epsilon
    const double epsY = std::log10(safeEpsilon);
    painter.setPen(QPen(QColor(160, 160, 160), 1.0, Qt::DashLine));
    painter.drawLine(mapPoint(0.0, epsY), mapPoint(maxIter, epsY));

    // Кривые сходимости
    painter.save();
    painter.setClipRect(area.adjusted(-2.0, -2.0, 2.0, 2.0));

    for (const auto& s : series_)
    {
        QPolygonF polyline;
        for (const auto& row : s.result.history)
        {
            polyline << mapPoint(row.iteration, std::log10(std::max(row.gradNorm, 1e-16)));
        }

        if (polyline.isEmpty())
        {
            continue;
        }

        painter.setPen(QPen(s.color, 2.5));
        painter.drawPolyline(polyline);
    }

    painter.restore();

    drawAxesLabels(painter, area);
    drawLegend(painter, area);
}