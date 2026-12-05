// Strict first-order 4D Fast Marching for OLG-0 (axis stencils, theta periodic).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

struct Node { float t; int32_t idx; };
struct Cmp { bool operator()(const Node& a, const Node& b) const { return a.t > b.t; } };

int main(int argc, char** argv) {
    if (argc != 14) return 2;
    const std::string cost_path = argv[1], src_path = argv[2], out_path = argv[3];
    const int Y = std::stoi(argv[4]), X = std::stoi(argv[5]);
    const int S = std::stoi(argv[6]), A = std::stoi(argv[7]);
    const double hx = std::stod(argv[8]), hy = std::stod(argv[9]);
    const double hs = std::stod(argv[10]), ha = std::stod(argv[11]);
    const double stop = std::stod(argv[12]);
    (void)std::stoi(argv[13]);
    const size_t n = static_cast<size_t>(Y) * X * S * A;
    std::vector<float> cost(n);
    std::ifstream cf(cost_path, std::ios::binary);
    if (!cf) return 3;
    cf.read(reinterpret_cast<char*>(cost.data()), n * sizeof(float));
    if (!cf) return 4;
    std::ifstream sf(src_path, std::ios::binary);
    if (!sf) return 5;
    std::vector<int32_t> src;
    int32_t q[4];
    while (sf.read(reinterpret_cast<char*>(q), 4 * sizeof(int32_t)))
        for (int k = 0; k < 4; ++k) src.push_back(q[k]);
    const size_t ns = src.size() / 4;
    if (!ns) return 6;
    std::vector<float> T(n, std::numeric_limits<float>::infinity());
    std::vector<uint8_t> state(n, 0);
    std::priority_queue<Node, std::vector<Node>, Cmp> heap;
    auto lin = [&](int y, int x, int s, int a) -> size_t {
        return (((static_cast<size_t>(y) * X + x) * S + s) * A + a);
    };
    for (size_t j = 0; j < ns; ++j) {
        const size_t li = lin(src[4*j], src[4*j+1], src[4*j+2], src[4*j+3]);
        if (T[li] > 0.0f) { T[li] = 0.0f; state[li] = 1; heap.push({0.0f, static_cast<int32_t>(li)}); }
    }
    const double hs_arr[4] = {hx, hy, hs, ha};
    const int dims[4] = {Y, X, S, A};
    auto update = [&](int y, int x, int s, int a, float c) -> float {
        // Solve |grad T| = c with first-order upwind differences:
        // sum_k ((T - T_k)/(c*h_k))^2 = 1.
        const int coord[4] = {y, x, s, a};
        double vals[4] = {0,0,0,0};
        bool active[4] = {false,false,false,false};
        for (int k = 0; k < 4; ++k) {
            double v = std::numeric_limits<double>::infinity();
            for (int sign = -1; sign <= 1; sign += 2) {
                int cc = coord[k] + sign;
                if (k == 3) cc = (cc + A) % A;
                else if (cc < 0 || cc >= dims[k]) continue;
                int nb[4] = {y,x,s,a}; nb[k] = cc;
                const size_t li = lin(nb[0],nb[1],nb[2],nb[3]);
                if (state[li] == 2 && std::isfinite(T[li]))
                    v = std::min(v, static_cast<double>(T[li]));
            }
            if (std::isfinite(v)) { active[k] = true; vals[k] = v; }
        }
        std::vector<std::pair<double,int>> ordered;
        for (int k = 0; k < 4; ++k)
            if (active[k]) ordered.push_back({vals[k], k});
        if (ordered.empty()) return std::numeric_limits<float>::infinity();
        std::sort(ordered.begin(), ordered.end());
        const double invc = std::max(static_cast<double>(c), 1e-6);
        double cur = ordered[0].first + invc * hs_arr[ordered[0].second];
        for (size_t j = 1; j < ordered.size(); ++j) {
            const double vj = ordered[j].first;
            if (cur <= vj + 1e-12) break;
            double aa = 0, bb = 0, cc = -1.0;
            for (size_t q = 0; q <= j; ++q) {
                const double w = invc / hs_arr[ordered[q].second];
                aa += w * w;
                bb += w * w * ordered[q].first;
                cc += w * w * ordered[q].first * ordered[q].first;
            }
            const double disc = bb * bb - aa * cc;
            if (disc < 0) break;
            const double root = (bb + std::sqrt(disc)) / aa;
            if (root + 1e-12 < vj) break;
            cur = root;
        }
        return static_cast<float>(cur);
    };
    const int d4[8][4] = {{1,0,0,0},{-1,0,0,0},{0,1,0,0},{0,-1,0,0},
                          {0,0,1,0},{0,0,-1,0},{0,0,0,1},{0,0,0,-1}};
    while (!heap.empty()) {
        const Node popped = heap.top(); heap.pop();
        const size_t li = static_cast<size_t>(popped.idx);
        if (state[li] == 2 || popped.t > T[li] + 1e-7f) continue;
        if (popped.t > stop) break;
        state[li] = 2;
        const int a = li % A, s = (li / A) % S;
        const int x = (li / (static_cast<size_t>(A) * S)) % X;
        const int y = li / (static_cast<size_t>(A) * S * X);
        for (int d = 0; d < 8; ++d) {
            int nb[4] = {y + d4[d][0], x + d4[d][1], s + d4[d][2], a + d4[d][3]};
            if (nb[3] < 0) nb[3] += A; if (nb[3] >= A) nb[3] -= A;
            if (nb[0] < 0 || nb[0] >= Y || nb[1] < 0 || nb[1] >= X ||
                nb[2] < 0 || nb[2] >= S) continue;
            const size_t ni = lin(nb[0],nb[1],nb[2],nb[3]);
            if (state[ni] == 2) continue;
            float cand = update(nb[0],nb[1],nb[2],nb[3], cost[ni]);
            if (!std::isfinite(cand)) continue;
            if (cand < T[ni]) { T[ni] = cand; state[ni] = 1; heap.push({cand, static_cast<int32_t>(ni)}); }
        }
    }
    std::ofstream of(out_path, std::ios::binary);
    if (!of) return 7;
    of.write(reinterpret_cast<const char*>(T.data()), n * sizeof(float));
    return of ? 0 : 8;
}
