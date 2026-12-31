#include <algorithm>
#include <cmath>
#include <vector>
// Separating-axis gap for the vehicle rectangle and each quadrilateral.
// Project actual vertices, including imperfect rectangles from CARLA.
struct Point {
    double x, y;
};
static double dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
static Point unit(Point a, Point b) {
    double x = b.x - a.x, y = b.y - a.y, l = std::sqrt(x * x + y * y);
    return {x / l, y / l};
}
static double sep(Point axis, const Point *a, const Point *b) {
    double lo = dot(axis, a[0]), hi = lo, L = dot(axis, b[0]), H = L;
    for (int i = 1; i < 4; i++) {
        double u = dot(axis, a[i]), v = dot(axis, b[i]);
        lo = std::min(lo, u);
        hi = std::max(hi, u);
        L = std::min(L, v);
        H = std::max(H, v);
    }
    return std::max(lo - H, L - hi);
}
extern "C" void gaps(int n, const double *p, const Point *body, int m, const Point *obs,
                     double *out) {
    std::vector<Point> axes(2 * m);
    for (int j = 0; j < m; j++) {
        auto b = obs + 4 * j;
        axes[2 * j] = unit(b[0], b[1]);
        axes[2 * j + 1] = unit(b[1], b[2]);
        out[j] = INFINITY;
    }
    for (int i = 0; i < n; i++, p += 3) {
        double c = std::cos(p[2]), s = std::sin(p[2]);
        Point a[4];
        for (int z = 0; z < 4; z++)
            a[z] = {body[z].x * c - body[z].y * s + p[0], body[z].x * s + body[z].y * c + p[1]};
        for (int j = 0; j < m; j++) {
            auto b = obs + 4 * j;
            // Further axes can only increase this gap. Skip the pose once it
            // cannot lower the minimum recorded for this obstacle.
            double d = sep({c, s}, a, b);
            if (d >= out[j])
                continue;
            d = std::max(d, sep({-s, c}, a, b));
            if (d >= out[j])
                continue;
            d = std::max(d, sep(axes[2 * j], a, b));
            if (d < out[j])
                out[j] = std::min(out[j], std::max(d, sep(axes[2 * j + 1], a, b)));
        }
    }
}
