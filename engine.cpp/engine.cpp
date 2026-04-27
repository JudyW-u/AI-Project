#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <queue>
#include <random>
#include <chrono>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace std;

using Mask = uint64_t;
namespace fs = std::filesystem;

struct FastConfig {
    bool enabled = false;
    bool aggressive = false;
    int min_keep_score = 2;
    int max_candidates_per_round = 48;
    int beam_width = 0;
    int time_budget_ms = 0;
};

struct ProblemData {
    int m = 0;
    int n = 0;
    int k = 0;
    int j_val = 0;
    int s_val = 0;
    vector<int> sample_n;
};

struct SelectionResult {
    vector<Mask> final_masks;
    vector<int> selected_indices;
};

struct Node {
    double score;
    int cover_count;
    int version;
    int idx;
};

int get_next_run_index(int m, int n, int k, int j_val, int s_val) {
    string prefix = to_string(m) + "-" + to_string(n) + "-" + to_string(k) + "-" +
                    to_string(j_val) + "-" + to_string(s_val) + "-";
    int max_run = 0;

    for (const auto& entry : fs::directory_iterator(fs::current_path())) {
        if (!entry.is_regular_file()) continue;
        string name = entry.path().filename().string();
        if (name.size() < prefix.size() + 6) continue;
        if (name.rfind(prefix, 0) != 0) continue;
        if (name.substr(name.size() - 4) != ".txt") continue;

        size_t p1 = name.find('-', prefix.size());
        if (p1 == string::npos) continue;
        string run_str = name.substr(prefix.size(), p1 - prefix.size());
        bool all_digit = !run_str.empty() && all_of(run_str.begin(), run_str.end(), ::isdigit);
        if (!all_digit) continue;
        max_run = max(max_run, stoi(run_str));
    }
    return max_run + 1;
}

void getCombinationsBitmask(int n, int k, vector<Mask>& result) {
    if (k < 0 || k > n) return;
    if (k == 0) {
        result.push_back(0);
        return;
    }
    if (k == n) {
        result.push_back((Mask(1) << n) - 1);
        return;
    }

    Mask comb = (Mask(1) << k) - 1;
    const Mask limit = Mask(1) << n;
    while (comb < limit) {
        result.push_back(comb);
        Mask x = comb & -comb;
        Mask y = comb + x;
        comb = (((comb & ~y) / x) >> 1) | y;
    }
}

bool parseArgs(int argc, char* argv[], ProblemData& data) {
    if (argc < 7) {
        cout << "错误: 参数不足！" << endl;
        return false;
    }

    data.m = stoi(argv[1]);
    data.n = stoi(argv[2]);
    data.k = stoi(argv[3]);
    data.j_val = stoi(argv[4]);
    data.s_val = stoi(argv[5]);
    string custom_samples_str = argv[6];

    if (data.m <= 0 || data.n <= 0 || data.k <= 0 || data.j_val <= 0 || data.s_val <= 0) {
        cout << "错误: m,n,k,j,s 必须为正整数" << endl;
        return false;
    }
    if (data.n > 63) {
        cout << "错误: 当前实现仅支持 1 <= n <= 63（64 位位图）" << endl;
        return false;
    }
    if (data.n > data.m || data.k > data.n || data.j_val > data.k || data.s_val > data.j_val) {
        cout << "错误: 参数关系必须满足 n<=m, k<=n, j<=k, s<=j" << endl;
        return false;
    }

    stringstream ss(custom_samples_str);
    string item;
    while (getline(ss, item, ',')) {
        data.sample_n.push_back(stoi(item));
    }
    if ((int)data.sample_n.size() != data.n) {
        cout << "错误: 样本数量与 n 不一致" << endl;
        return false;
    }
    return true;
}

void buildCoverage(const vector<Mask>& all_k_masks,
                   const vector<Mask>& all_j_masks,
                   int s_val,
                   vector<vector<int> >& k_covers,
                   vector<vector<int>>& j_covered_by,
                   vector<double>& j_weight,
                   vector<vector<uint64_t> >& k_cover_bits) {
    int total_k = (int)all_k_masks.size();
    int total_j = (int)all_j_masks.size();
    vector<int> j_degree(total_j, 0);
    k_cover_bits.assign(total_k, {});
    int word_count = (total_j + 63) / 64;

    int num_threads = (int)thread::hardware_concurrency();
    if (num_threads <= 0) num_threads = 4;
    int auto_thread_cap = 4;
    if (total_k > 50000 || total_j > 50000) auto_thread_cap = 2;
    else if (total_k > 20000 || total_j > 20000) auto_thread_cap = 3;
    num_threads = min(num_threads, auto_thread_cap);
    num_threads = min(num_threads, max(1, total_k));
    cout << "增量加速模式启动，检测到 " << num_threads << " 个 CPU 核心可用（已自动限流）..." << endl;

    vector<vector<vector<int>>> local_k_covers(num_threads);
    vector<thread> workers;
    workers.reserve(num_threads);

    auto worker = [&](int tid, int begin, int end) {
        auto& lk = local_k_covers[tid];
        lk.resize(end - begin);
        const Mask* j_ptr = all_j_masks.data();
        for (int i = begin; i < end; ++i) {
            Mask k_mask = all_k_masks[i];
            auto& bucket = lk[i - begin];
            auto& bits = k_cover_bits[i];
            bits.assign(word_count, 0);
            for (int x = 0; x < total_j; ++x) {
                if (__builtin_popcountll(k_mask & j_ptr[x]) >= s_val) {
                    bucket.push_back(x);
                    bits[x >> 6] |= (uint64_t(1) << (x & 63));
                }
            }
        }
    };

    int chunk = (total_k + num_threads - 1) / num_threads;
    for (int t = 0; t < num_threads; ++t) {
        int begin = t * chunk;
        int end = min(total_k, begin + chunk);
        if (begin >= end) continue;
        workers.emplace_back(worker, t, begin, end);
    }
    for (auto& th : workers) th.join();

    for (int t = 0; t < num_threads; ++t) {
        int begin = t * chunk;
        int end = min(total_k, begin + chunk);
        if (begin >= end) continue;
        for (int i = begin; i < end; ++i) {
            auto& src = local_k_covers[t][i - begin];
            auto& dst = k_covers[i];
            dst.reserve(src.size());
            dst.insert(dst.end(), src.begin(), src.end());
        }
    }

    for (int i = 0; i < total_k; ++i) {
        for (int x : k_covers[i]) ++j_degree[x];
    }
    for (int x = 0; x < total_j; ++x) {
        if (j_degree[x] > 0) j_weight[x] = 1.0 / j_degree[x];
    }
    for (int i = 0; i < total_k; ++i) {
        for (int x : k_covers[i]) j_covered_by[x].push_back(i);
    }
}

void dominancePrune(vector<Mask>& all_k_masks,
                    vector<vector<int>>& k_covers,
                    vector<vector<int>>& j_covered_by,
                    vector<vector<uint64_t>>& k_cover_bits,
                    vector<int>& k_score,
                    vector<double>& k_weighted_score,
                    vector<int>& k_version,
                    int total_j) {
    int total_k = (int)all_k_masks.size();
    vector<char> dominated(total_k, 0);
    vector<int> order(total_k);
    for (int i = 0; i < total_k; ++i) order[i] = i;
    sort(order.begin(), order.end(), [&](int a, int b) {
        if (k_score[a] != k_score[b]) return k_score[a] > k_score[b];
        if (k_weighted_score[a] != k_weighted_score[b]) return k_weighted_score[a] > k_weighted_score[b];
        return a < b;
    });

    vector<vector<int>> layers;
    int prev_score = -1;
    for (int idx : order) {
        if (k_score[idx] != prev_score) {
            layers.push_back({});
            prev_score = k_score[idx];
        }
        layers.back().push_back(idx);
    }

    for (size_t li = 0; li < layers.size(); ++li) {
        for (int i : layers[li]) {
            if (dominated[i]) continue;
            for (size_t lj = 0; lj <= li; ++lj) {
                for (int j : layers[lj]) {
                    if (i == j || dominated[j]) continue;
                    if (k_score[j] < k_score[i]) continue;
                    if (k_weighted_score[j] < k_weighted_score[i]) continue;

                    bool subset = true;
                    const auto& bits_i = k_cover_bits[i];
                    const auto& bits_j = k_cover_bits[j];
                    for (size_t w = 0; w < bits_i.size(); ++w) {
                        if ((bits_i[w] & ~bits_j[w]) != 0) {
                            subset = false;
                            break;
                        }
                    }
                    if (subset) {
                        dominated[i] = 1;
                        break;
                    }
                }
                if (dominated[i]) break;
            }
        }
    }

    vector<int> keep_indices;
    keep_indices.reserve(total_k);
    for (int i = 0; i < total_k; ++i) {
        if (!dominated[i]) keep_indices.push_back(i);
    }

    if ((int)keep_indices.size() == total_k) return;

    vector<vector<int>> new_k_covers;
    vector<vector<int>> new_j_covered_by(total_j);
    vector<Mask> new_all_k_masks;
    vector<double> new_k_weighted_score;
    vector<int> new_k_score;
    vector<int> new_k_version;
    new_k_covers.reserve(keep_indices.size());
    new_all_k_masks.reserve(keep_indices.size());
    new_k_weighted_score.reserve(keep_indices.size());
    new_k_score.reserve(keep_indices.size());
    new_k_version.reserve(keep_indices.size());

    for (int idx : keep_indices) {
        new_all_k_masks.push_back(all_k_masks[idx]);
        new_k_covers.push_back(std::move(k_covers[idx]));
        new_k_score.push_back(k_score[idx]);
        new_k_weighted_score.push_back(k_weighted_score[idx]);
        new_k_version.push_back(0);
    }

    all_k_masks.swap(new_all_k_masks);
    k_covers.swap(new_k_covers);
    k_score.swap(new_k_score);
    k_weighted_score.swap(new_k_weighted_score);
    k_version.swap(new_k_version);
    j_covered_by.swap(new_j_covered_by);
    for (int i = 0; i < (int)all_k_masks.size(); ++i) {
        for (int x : k_covers[i]) j_covered_by[x].push_back(i);
    }

    cout << "支配剪枝完成，保留候选数: " << all_k_masks.size() << endl;
}

static vector<int> computeProxyScores(const vector<vector<int>>& k_covers, int total_j, int sample_limit) {
    vector<int> proxy(k_covers.size(), 0);
    int limit = min(total_j, sample_limit);
    for (size_t i = 0; i < k_covers.size(); ++i) {
        int score = 0;
        for (int x : k_covers[i]) {
            if (x < limit) ++score;
        }
        proxy[i] = score;
    }
    return proxy;
}

SelectionResult greedySelect(vector<Mask>& all_k_masks,
                             vector<vector<int> >& k_covers,
                             vector<vector<int> >& j_covered_by,
                             vector<double>& j_weight,
                             vector<vector<uint64_t> >& k_cover_bits,
                             int total_j,
                             const FastConfig& fast_cfg);
static SelectionResult greedy664Select(const vector<Mask>& all_k_masks,
                                       const vector<vector<int> >& k_covers,
                                       const vector<vector<int> >& j_covered_by,
                                       const vector<vector<uint64_t> >& k_cover_bits,
                                       int total_j);
static int uncoveredGainBits(const vector<uint64_t>& uncovered_bits,
                             const vector<uint64_t>& cover_bits);
static bool pairCompressSelected(vector<int>& selected_indices,
                                 const vector<vector<int>>& k_covers,
                                 const vector<vector<int>>& j_covered_by,
                                 const vector<vector<uint64_t>>& k_cover_bits,
                                 int total_j);

SelectionResult greedyMinCover(const vector<Mask>& all_k_masks,
                               const vector<vector<int>>& k_covers,
                               int total_j) {
    int total_k = (int)all_k_masks.size();
    vector<char> covered(total_j, 0);
    vector<int> selected;
    int covered_count = 0;

    while (covered_count < total_j) {
        int best_idx = -1;
        int best_gain = -1;
        int best_cover_size = -1;
        for (int i = 0; i < total_k; ++i) {
            int gain = 0;
            for (int x : k_covers[i]) if (!covered[x]) ++gain;
            if (gain <= 0) continue;
            int cover_size = (int)k_covers[i].size();
            if (gain > best_gain || (gain == best_gain && cover_size > best_cover_size) ||
                (gain == best_gain && cover_size == best_cover_size && i < best_idx)) {
                best_gain = gain;
                best_cover_size = cover_size;
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        selected.push_back(best_idx);
        for (int x : k_covers[best_idx]) {
            if (!covered[x]) {
                covered[x] = 1;
                ++covered_count;
            }
        }
    }

    vector<Mask> masks;
    masks.reserve(selected.size());
    for (int idx : selected) masks.push_back(all_k_masks[idx]);
    return {std::move(masks), std::move(selected)};
}

SelectionResult greedySelect(vector<Mask>& all_k_masks,
                             vector<vector<int> >& k_covers,
                             vector<vector<int> >& j_covered_by,
                             vector<double>& j_weight,
                             vector<vector<uint64_t> >& k_cover_bits,
                             int total_j,
                             const FastConfig& fast_cfg) {
    int total_k = (int)all_k_masks.size();
    vector<Mask> final_results_masks;
    vector<int> selected_k_indices;
    vector<char> covered(total_j, 0);
    vector<char> selected_mark(total_k, 0);
    int covered_count = 0;

    vector<int> j_global_freq(total_j, 0);
    for (int i = 0; i < total_k; ++i) {
        for (int x : k_covers[i]) ++j_global_freq[x];
    }

    while (covered_count < total_j) {
        int best_idx = -1;
        int best_gain = -1;
        double best_bonus = -1e100;
        int pivot_j = -1;
        int pivot_freq = INT32_MAX;
        for (int x = 0; x < total_j; ++x) {
            if (covered[x]) continue;
            if (j_global_freq[x] < pivot_freq) {
                pivot_freq = j_global_freq[x];
                pivot_j = x;
                if (pivot_freq <= 1) break;
            }
        }

        auto try_candidate = [&](int i) {
            if (selected_mark[i]) return;
            int gain = 0;
            double rare = 0.0;
            double overlap_penalty = 0.0;
            for (int x : k_covers[i]) {
                if (!covered[x]) {
                    ++gain;
                    rare += 1.0 / max(1, j_global_freq[x]);
                } else {
                    overlap_penalty += 0.2;
                }
            }
            if (gain <= 0) return;
            double bonus = rare - overlap_penalty;
            if (gain > best_gain || (gain == best_gain && bonus > best_bonus)) {
                best_gain = gain;
                best_bonus = bonus;
                best_idx = i;
            }
        };

        const bool use_pivot_candidates = fast_cfg.enabled && pivot_j >= 0;
        if (use_pivot_candidates) {
            for (int i : j_covered_by[pivot_j]) try_candidate(i);
            if (best_idx < 0) {
                for (int i = 0; i < total_k; ++i) try_candidate(i);
            }
        } else {
            for (int i = 0; i < total_k; ++i) try_candidate(i);
        }
        if (best_idx < 0) break;
        selected_mark[best_idx] = 1;
        final_results_masks.push_back(all_k_masks[best_idx]);
        selected_k_indices.push_back(best_idx);
        for (int x : k_covers[best_idx]) {
            if (!covered[x]) {
                covered[x] = 1;
                ++covered_count;
            }
        }
    }

    SelectionResult result;
    result.final_masks = final_results_masks;
    result.selected_indices = selected_k_indices;
    return result;
}

static SelectionResult greedy664Select(const vector<Mask>& all_k_masks,
                                       const vector<vector<int> >& k_covers,
                                       const vector<vector<int> >& j_covered_by,
                                       const vector<vector<uint64_t> >& k_cover_bits,
                                       int total_j) {
    const int total_k = (int)all_k_masks.size();
    vector<array<Mask, 15> > block_four_masks(total_k);
    for (int idx = 0; idx < total_k; ++idx) {
        Mask mask = all_k_masks[idx];
        array<Mask, 6> bits{};
        int bit_count = 0;
        while (mask) {
            Mask bit = mask & -mask;
            bits[bit_count++] = bit;
            mask ^= bit;
        }
        int out_pos = 0;
        for (int a = 0; a < 6; ++a) {
            for (int b = a + 1; b < 6; ++b) {
                Mask submask = 0;
                for (int c = 0; c < 6; ++c) {
                    if (c != a && c != b) submask |= bits[c];
                }
                block_four_masks[idx][out_pos++] = submask;
            }
        }
    }

    vector<char> covered(total_j, 0);
    vector<char> selected_mark(total_k, 0);
    vector<uint64_t> uncovered_bits((total_j + 63) / 64, ~uint64_t(0));
    if (total_j % 64 != 0) {
        uncovered_bits.back() = (uint64_t(1) << (total_j % 64)) - 1;
    }
    unordered_map<Mask, int> four_use;
    four_use.reserve(total_k * 4);

    vector<int> selected_indices;
    vector<Mask> final_masks;
    int covered_count = 0;

    while (covered_count < total_j) {
        int pivot_j = -1;
        int pivot_degree = INT32_MAX;
        for (int x = 0; x < total_j; ++x) {
            if (covered[x]) continue;
            int degree = (int)j_covered_by[x].size();
            if (degree < pivot_degree) {
                pivot_degree = degree;
                pivot_j = x;
                if (degree <= 1) break;
            }
        }
        if (pivot_j < 0) break;

        int best_idx = -1;
        int best_gain = -1;
        int best_reuse = INT32_MAX;
        for (int cand : j_covered_by[pivot_j]) {
            if (selected_mark[cand]) continue;
            int gain = uncoveredGainBits(uncovered_bits, k_cover_bits[cand]);
            if (gain <= 0) continue;

            int reuse_penalty = 0;
            for (Mask submask : block_four_masks[cand]) {
                auto it = four_use.find(submask);
                if (it != four_use.end()) reuse_penalty += it->second;
            }

            if (gain > best_gain ||
                (gain == best_gain && reuse_penalty < best_reuse) ||
                (gain == best_gain && reuse_penalty == best_reuse && cand < best_idx)) {
                best_gain = gain;
                best_reuse = reuse_penalty;
                best_idx = cand;
            }
        }
        if (best_idx < 0) break;

        selected_mark[best_idx] = 1;
        selected_indices.push_back(best_idx);
        final_masks.push_back(all_k_masks[best_idx]);
        for (Mask submask : block_four_masks[best_idx]) ++four_use[submask];
        for (int x : k_covers[best_idx]) {
            if (!covered[x]) {
                covered[x] = 1;
                uncovered_bits[x >> 6] &= ~(uint64_t(1) << (x & 63));
                ++covered_count;
            }
        }
    }

    return {std::move(final_masks), std::move(selected_indices)};
}

static SelectionResult randomizedGreedyMultiStart(const vector<Mask>& all_k_masks,
                                                  const vector<vector<int> >& k_covers,
                                                  const vector<vector<int> >& j_covered_by,
                                                  const vector<vector<uint64_t> >& k_cover_bits,
                                                  int total_j,
                                                  int time_budget_ms,
                                                  uint32_t seed) {
    if (time_budget_ms <= 0 || total_j <= 0 || all_k_masks.empty()) return { {}, {} };

    mt19937 rng(seed);
    const auto deadline = chrono::steady_clock::now() + chrono::milliseconds(time_budget_ms);
    const int total_k = (int)all_k_masks.size();
    const int word_count = (total_j + 63) / 64;
    vector<uint64_t> full_bits(word_count, ~uint64_t(0));
    if (total_j % 64 != 0) full_bits.back() = (uint64_t(1) << (total_j % 64)) - 1;

    SelectionResult best_result;
    int best_size = INT32_MAX;
    vector<int> pivot_candidates;
    vector<pair<int, int> > scored_candidates;

    while (chrono::steady_clock::now() < deadline) {
        vector<char> covered(total_j, 0);
        vector<char> selected_mark(total_k, 0);
        vector<uint64_t> uncovered_bits = full_bits;
        vector<int> selected_indices;
        int covered_count = 0;
        bool failed = false;

        while (covered_count < total_j) {
            pivot_candidates.clear();
            int start = uniform_int_distribution<int>(0, total_j - 1)(rng);
            int best_degree = INT32_MAX;
            for (int offset = 0; offset < total_j; ++offset) {
                int x = (start + offset) % total_j;
                if (covered[x]) continue;
                int degree = (int)j_covered_by[x].size();
                if (degree < best_degree) {
                    best_degree = degree;
                    pivot_candidates.clear();
                    pivot_candidates.push_back(x);
                } else if (degree == best_degree && (int)pivot_candidates.size() < 8) {
                    pivot_candidates.push_back(x);
                }
                if (offset >= 255 && !pivot_candidates.empty()) break;
            }
            if (pivot_candidates.empty()) {
                failed = true;
                break;
            }

            int pivot_j = pivot_candidates[uniform_int_distribution<int>(0, (int)pivot_candidates.size() - 1)(rng)];
            scored_candidates.clear();
            int best_gain = 0;
            for (int cand : j_covered_by[pivot_j]) {
                if (selected_mark[cand]) continue;
                int gain = uncoveredGainBits(uncovered_bits, k_cover_bits[cand]);
                if (gain <= 0) continue;
                scored_candidates.push_back({gain, cand});
                if (gain > best_gain) best_gain = gain;
            }
            if (scored_candidates.empty()) {
                failed = true;
                break;
            }

            sort(scored_candidates.begin(), scored_candidates.end(), [&](const pair<int, int>& a, const pair<int, int>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

            int rcl_size = 0;
            for (const auto& item : scored_candidates) {
                if (item.first + 2 < best_gain) break;
                ++rcl_size;
                if (rcl_size >= 12) break;
            }
            if (rcl_size <= 0) rcl_size = min(4, (int)scored_candidates.size());
            int chosen_pos = uniform_int_distribution<int>(0, rcl_size - 1)(rng);
            int chosen = scored_candidates[chosen_pos].second;

            selected_mark[chosen] = 1;
            selected_indices.push_back(chosen);
            for (int x : k_covers[chosen]) {
                if (!covered[x]) {
                    covered[x] = 1;
                    uncovered_bits[x >> 6] &= ~(uint64_t(1) << (x & 63));
                    ++covered_count;
                }
            }

            if ((int)selected_indices.size() >= best_size) {
                failed = true;
                break;
            }
        }

        if (failed || covered_count < total_j) continue;

        pairCompressSelected(selected_indices, k_covers, j_covered_by, k_cover_bits, total_j);
        sort(selected_indices.begin(), selected_indices.end());
        selected_indices.erase(unique(selected_indices.begin(), selected_indices.end()), selected_indices.end());

        if ((int)selected_indices.size() < best_size) {
            best_size = (int)selected_indices.size();
            best_result.selected_indices = selected_indices;
        }
    }

    if (!best_result.selected_indices.empty()) {
        best_result.final_masks.reserve(best_result.selected_indices.size());
        for (int idx : best_result.selected_indices) best_result.final_masks.push_back(all_k_masks[idx]);
    }
    return best_result;
}

static bool coversAllJ(const vector<vector<int>>& k_covers,
                       const vector<int>& selected_indices,
                       int total_j) {
    vector<int> cover_times(total_j, 0);
    for (int idx : selected_indices) {
        for (int x : k_covers[idx]) ++cover_times[x];
    }
    for (int x = 0; x < total_j; ++x) {
        if (cover_times[x] <= 0) return false;
    }
    return true;
}

struct ExactSearchState {
    int total_j = 0;
    int best_size = 0;
    int word_count = 0;
    vector<int> best_indices;
    vector<char> covered;
    vector<uint64_t> uncovered_words;
    unordered_map<string, int> failed_states;
    const vector<vector<uint64_t> >* cover_words = nullptr;
    const vector<int>* j_degree = nullptr;
    chrono::steady_clock::time_point deadline = chrono::steady_clock::time_point::max();
    bool timed_out = false;
};

static int exactGainBits(const vector<uint64_t>& uncovered_words,
                         const vector<uint64_t>& cover_words) {
    int gain = 0;
    for (size_t w = 0; w < uncovered_words.size(); ++w) {
        gain += __builtin_popcountll(uncovered_words[w] & cover_words[w]);
    }
    return gain;
}

static string buildExactStateKey(const vector<uint64_t>& uncovered_words) {
    string key;
    key.resize(uncovered_words.size() * sizeof(uint64_t), '\0');
    if (!uncovered_words.empty()) {
        memcpy(key.data(), uncovered_words.data(), uncovered_words.size() * sizeof(uint64_t));
    }
    return key;
}

static bool exactDfs(const vector<vector<int>>& k_covers,
                     const vector<vector<int>>& j_covered_by,
                     ExactSearchState& state,
                     vector<int>& current,
                     int covered_count) {
    if (chrono::steady_clock::now() >= state.deadline) {
        state.timed_out = true;
        return false;
    }
    if (covered_count >= state.total_j) {
        state.best_size = (int)current.size();
        state.best_indices = current;
        return true;
    }
    int remaining_slots = state.best_size - (int)current.size();
    if (remaining_slots <= 0) return false;

    string memo_key = buildExactStateKey(state.uncovered_words);
    auto memo_it = state.failed_states.find(memo_key);
    if (memo_it != state.failed_states.end() && memo_it->second >= remaining_slots) {
        return false;
    }

    int chosen_j = -1;
    int min_coverers = INT32_MAX;
    for (int j = 0; j < state.total_j; ++j) {
        if (state.covered[j]) continue;
        int cnt = (*state.j_degree)[j];
        if (cnt == 0) return false;
        if (cnt < min_coverers) {
            min_coverers = cnt;
            chosen_j = j;
            if (cnt == 1) break;
        }
    }
    if (chosen_j < 0) return false;

    int remaining = state.total_j - covered_count;
    int global_max_gain = 0;
    for (size_t idx = 0; idx < k_covers.size(); ++idx) {
        int gain = exactGainBits(state.uncovered_words, (*state.cover_words)[idx]);
        if (gain > global_max_gain) global_max_gain = gain;
    }
    if (global_max_gain <= 0) {
        state.failed_states[memo_key] = max(state.failed_states[memo_key], remaining_slots);
        return false;
    }
    if (remaining > remaining_slots * global_max_gain) {
        state.failed_states[memo_key] = max(state.failed_states[memo_key], remaining_slots);
        return false;
    }

    vector<pair<int, int> > candidates;
    for (size_t p = 0; p < j_covered_by[chosen_j].size(); ++p) {
        int idx = j_covered_by[chosen_j][p];
        int gain = exactGainBits(state.uncovered_words, (*state.cover_words)[idx]);
        if (gain > 0) {
            candidates.push_back({idx, gain});
        }
    }
    sort(candidates.begin(), candidates.end(), [&](const pair<int, int>& a, const pair<int, int>& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });

    for (size_t ci = 0; ci < candidates.size(); ++ci) {
        int idx = candidates[ci].first;
        int gain = candidates[ci].second;
        if (gain <= 0) continue;
        current.push_back(idx);
        vector<int> newly;
        for (size_t i = 0; i < k_covers[idx].size(); ++i) {
            int j = k_covers[idx][i];
            if (!state.covered[j]) {
                state.covered[j] = 1;
                newly.push_back(j);
                state.uncovered_words[j >> 6] &= ~(uint64_t(1) << (j & 63));
                ++covered_count;
            }
        }
        if (exactDfs(k_covers, j_covered_by, state, current, covered_count)) return true;
        for (size_t i = 0; i < newly.size(); ++i) {
            int j = newly[i];
            state.covered[j] = 0;
            state.uncovered_words[j >> 6] |= (uint64_t(1) << (j & 63));
        }
        covered_count -= (int)newly.size();
        current.pop_back();
    }
    state.failed_states[memo_key] = max(state.failed_states[memo_key], remaining_slots);
    return false;
}

static int schoenheimLowerBound(int v, int k, int t) {
    if (t <= 0) return 1;
    if (t == 1) return (v + k - 1) / k;
    if (v <= k) return 1;
    long long child = schoenheimLowerBound(v - 1, k - 1, t - 1);
    return (int)((1LL * v * child + k - 1) / k);
}

static long long binomInt(int n, int r) {
    if (r < 0 || r > n) return 0;
    if (r == 0 || r == n) return 1;
    r = min(r, n - r);
    long long value = 1;
    for (int i = 1; i <= r; ++i) {
        value = value * (n - r + i) / i;
    }
    return value;
}

static int genericCoverageLowerBound(int n, int k, int j_val, int s_val) {
    long long total_j = binomInt(n, j_val);
    long long cover_per_block = 0;
    for (int t = s_val; t <= min(k, j_val); ++t) {
        cover_per_block += binomInt(k, t) * binomInt(n - k, j_val - t);
    }
    if (cover_per_block <= 0) return 1;
    return (int)((total_j + cover_per_block - 1) / cover_per_block);
}

static SelectionResult exactRefineSmall(const vector<Mask>& all_k_masks,
                                        const vector<vector<int>>& k_covers,
                                        const vector<vector<int>>& j_covered_by,
                                        const vector<vector<uint64_t>>& k_cover_bits,
                                        int total_j,
                                        int upper_bound,
                                        int lower_bound_hint,
                                        int time_budget_ms) {
    if (all_k_masks.empty() || total_j <= 0 || upper_bound <= 0) return { {}, {} };

    vector<int> order(all_k_masks.size());
    for (int i = 0; i < (int)all_k_masks.size(); ++i) order[i] = i;
    sort(order.begin(), order.end(), [&](int a, int b) {
        if (k_covers[a].size() != k_covers[b].size()) return k_covers[a].size() > k_covers[b].size();
        return a < b;
    });

    vector<vector<int> > sorted_covers;
    vector<vector<uint64_t> > sorted_cover_bits;
    vector<Mask> sorted_masks;
    vector<int> sorted_origin;
    sorted_covers.reserve(all_k_masks.size());
    sorted_cover_bits.reserve(all_k_masks.size());
    sorted_masks.reserve(all_k_masks.size());
    sorted_origin.reserve(all_k_masks.size());
    for (size_t i = 0; i < order.size(); ++i) {
        int idx = order[i];
        sorted_covers.push_back(k_covers[idx]);
        sorted_cover_bits.push_back(k_cover_bits[idx]);
        sorted_masks.push_back(all_k_masks[idx]);
        sorted_origin.push_back(idx);
    }

    vector<vector<int> > sorted_j_covered_by(total_j);
    vector<int> sorted_j_degree(total_j, 0);
    for (size_t idx = 0; idx < sorted_covers.size(); ++idx) {
        for (size_t p = 0; p < sorted_covers[idx].size(); ++p) {
            int j = sorted_covers[idx][p];
            sorted_j_covered_by[j].push_back((int)idx);
            ++sorted_j_degree[j];
        }
    }

    int max_cover = 1;
    for (size_t i = 0; i < sorted_covers.size(); ++i) {
        if ((int)sorted_covers[i].size() > max_cover) max_cover = (int)sorted_covers[i].size();
    }
    int lower_bound = max(1, (total_j + max_cover - 1) / max_cover);
    lower_bound = max(lower_bound, lower_bound_hint);

    SelectionResult best_result;
    int lo = lower_bound;
    int hi = upper_bound;
    auto deadline = chrono::steady_clock::now() + chrono::milliseconds(max(1, time_budget_ms));

    while (lo <= hi) {
        if (chrono::steady_clock::now() >= deadline) break;
        int target = lo + (hi - lo) / 2;
        ExactSearchState state;
        state.total_j = total_j;
        state.best_size = target;
        state.word_count = (total_j + 63) / 64;
        state.covered.assign(total_j, 0);
        state.uncovered_words.assign(state.word_count, ~uint64_t(0));
        if (total_j % 64 != 0) {
            state.uncovered_words.back() = (uint64_t(1) << (total_j % 64)) - 1;
        }
        state.failed_states.clear();
        state.cover_words = &sorted_cover_bits;
        state.j_degree = &sorted_j_degree;
        state.deadline = deadline;
        state.timed_out = false;
        vector<int> current;
        if (exactDfs(sorted_covers, sorted_j_covered_by, state, current, 0) && !state.best_indices.empty()) {
            vector<Mask> masks;
            vector<int> selected;
            masks.reserve(state.best_indices.size());
            selected.reserve(state.best_indices.size());
            for (size_t i = 0; i < state.best_indices.size(); ++i) {
                int p = state.best_indices[i];
                selected.push_back(sorted_origin[p]);
                masks.push_back(sorted_masks[p]);
            }
            best_result = {std::move(masks), std::move(selected)};
            hi = (int)best_result.final_masks.size() - 1;
        } else {
            if (state.timed_out) break;
            lo = target + 1;
        }
    }
    return best_result;
}

static bool exactTightCoverDfs(const vector<vector<int>>& k_covers,
                               const vector<vector<int>>& j_covered_by,
                               vector<char>& covered,
                               vector<int>& selected_indices,
                               int total_j,
                               int cover_size,
                               int covered_count) {
    if (covered_count >= total_j) return true;
    if ((total_j - covered_count) % cover_size != 0) return false;

    vector<int> best_candidates;
    size_t best_candidate_count = size_t(-1);
    for (int j = 0; j < total_j; ++j) {
        if (covered[j]) continue;
        vector<int> candidates;
        for (int idx : j_covered_by[j]) {
            bool valid = true;
            for (int target : k_covers[idx]) {
                if (covered[target]) {
                    valid = false;
                    break;
                }
            }
            if (valid) candidates.push_back(idx);
        }
        if (candidates.empty()) return false;
        if (candidates.size() < best_candidate_count) {
            best_candidate_count = candidates.size();
            best_candidates.swap(candidates);
            if (best_candidate_count <= 1) break;
        }
    }

    for (int idx : best_candidates) {
        selected_indices.push_back(idx);
        for (int target : k_covers[idx]) covered[target] = 1;
        if (exactTightCoverDfs(
                k_covers,
                j_covered_by,
                covered,
                selected_indices,
                total_j,
                cover_size,
                covered_count + cover_size)) {
            return true;
        }
        for (int target : k_covers[idx]) covered[target] = 0;
        selected_indices.pop_back();
    }
    return false;
}

static SelectionResult exactTightCoverSearch(const vector<Mask>& all_k_masks,
                                             const vector<vector<int>>& k_covers,
                                             const vector<vector<int>>& j_covered_by,
                                             int total_j,
                                             int cover_size) {
    if (all_k_masks.empty() || total_j <= 0 || cover_size <= 0) return { {}, {} };

    vector<char> covered(total_j, 0);
    vector<int> selected_indices;
    if (!exactTightCoverDfs(
            k_covers,
            j_covered_by,
            covered,
            selected_indices,
            total_j,
            cover_size,
            0)) {
        return { {}, {} };
    }

    vector<Mask> final_masks;
    final_masks.reserve(selected_indices.size());
    for (int idx : selected_indices) final_masks.push_back(all_k_masks[idx]);
    return {std::move(final_masks), std::move(selected_indices)};
}

static int firstSetBit(const vector<uint64_t>& bits) {
    for (size_t w = 0; w < bits.size(); ++w) {
        if (bits[w] != 0) return int(w * 64 + __builtin_ctzll(bits[w]));
    }
    return -1;
}

static bool isSubsetBits(const vector<uint64_t>& need, const vector<uint64_t>& cover_bits) {
    for (size_t w = 0; w < need.size(); ++w) {
        if ((need[w] & ~cover_bits[w]) != 0) return false;
    }
    return true;
}

static int bitCountVec(const vector<uint64_t>& bits) {
    int total = 0;
    for (uint64_t word : bits) total += __builtin_popcountll(word);
    return total;
}

static void computeSelectedCriticalStats(const vector<int>& selected_indices,
                                         const vector<vector<int>>& k_covers,
                                         int total_j,
                                         vector<int>& cover_count,
                                         vector<vector<uint64_t>>& critical_bits,
                                         vector<int>& critical_count) {
    int word_count = (total_j + 63) / 64;
    cover_count.assign(total_j, 0);
    for (int idx : selected_indices) {
        for (int x : k_covers[idx]) ++cover_count[x];
    }

    critical_bits.assign(selected_indices.size(), vector<uint64_t>(word_count, 0));
    critical_count.assign(selected_indices.size(), 0);
    for (size_t pos = 0; pos < selected_indices.size(); ++pos) {
        int idx = selected_indices[pos];
        auto& bits = critical_bits[pos];
        int cnt = 0;
        for (int x : k_covers[idx]) {
            if (cover_count[x] == 1) {
                bits[x >> 6] |= (uint64_t(1) << (x & 63));
                ++cnt;
            }
        }
        critical_count[pos] = cnt;
    }
}

static int totalCriticalCount(const vector<int>& critical_count) {
    int total = 0;
    for (int value : critical_count) total += value;
    return total;
}

static bool pairCompressSelected(vector<int>& selected_indices,
                                 const vector<vector<int>>& k_covers,
                                 const vector<vector<int>>& j_covered_by,
                                 const vector<vector<uint64_t>>& k_cover_bits,
                                 int total_j) {
    if (selected_indices.size() < 2) return false;
    bool any_improved = false;
    int total_k = (int)k_cover_bits.size();

    while (true) {
        vector<int> cover_count;
        vector<vector<uint64_t>> critical_bits;
        vector<int> critical_count;
        computeSelectedCriticalStats(selected_indices, k_covers, total_j, cover_count, critical_bits, critical_count);

        vector<char> selected_mark(total_k, 0);
        for (int idx : selected_indices) selected_mark[idx] = 1;

        bool improved_this_round = false;
        for (size_t a_pos = 0; a_pos < selected_indices.size() && !improved_this_round; ++a_pos) {
            int a_idx = selected_indices[a_pos];
            for (size_t b_pos = a_pos + 1; b_pos < selected_indices.size() && !improved_this_round; ++b_pos) {
                int b_idx = selected_indices[b_pos];
                vector<uint64_t> need(critical_bits[a_pos].size(), 0);
                for (int x : k_covers[a_idx]) {
                    int loss = 1;
                    if ((k_cover_bits[b_idx][x >> 6] >> (x & 63)) & 1ULL) ++loss;
                    if (cover_count[x] <= loss) {
                        need[x >> 6] |= (uint64_t(1) << (x & 63));
                    }
                }
                for (int x : k_covers[b_idx]) {
                    int loss = 1;
                    if ((k_cover_bits[a_idx][x >> 6] >> (x & 63)) & 1ULL) ++loss;
                    if (cover_count[x] <= loss) {
                        need[x >> 6] |= (uint64_t(1) << (x & 63));
                    }
                }

                int pivot_j = firstSetBit(need);
                if (pivot_j < 0) {
                    vector<int> trial = selected_indices;
                    trial.erase(remove(trial.begin(), trial.end(), a_idx), trial.end());
                    trial.erase(remove(trial.begin(), trial.end(), b_idx), trial.end());
                    selected_indices.swap(trial);
                    improved_this_round = true;
                    any_improved = true;
                    break;
                }

                for (int cand : j_covered_by[pivot_j]) {
                    if (selected_mark[cand] && cand != a_idx && cand != b_idx) continue;
                    if (!isSubsetBits(need, k_cover_bits[cand])) continue;

                    vector<int> trial;
                    trial.reserve(selected_indices.size() - 1);
                    for (int idx : selected_indices) {
                        if (idx != a_idx && idx != b_idx) trial.push_back(idx);
                    }
                    if (find(trial.begin(), trial.end(), cand) == trial.end()) trial.push_back(cand);
                    selected_indices.swap(trial);
                    improved_this_round = true;
                    any_improved = true;
                    break;
                }
            }
        }

        if (!improved_this_round) break;
    }

    return any_improved;
}

static bool tripleCompressSelected(vector<int>& selected_indices,
                                   const vector<vector<int>>& k_covers,
                                   const vector<vector<int>>& j_covered_by,
                                   const vector<vector<uint64_t>>& k_cover_bits,
                                   int total_j) {
    if (selected_indices.size() < 3) return false;
    bool any_improved = false;
    int total_k = (int)k_cover_bits.size();

    while (true) {
        vector<int> cover_count;
        vector<vector<uint64_t> > critical_bits;
        vector<int> critical_count;
        computeSelectedCriticalStats(selected_indices, k_covers, total_j, cover_count, critical_bits, critical_count);

        vector<int> order(selected_indices.size());
        for (int i = 0; i < (int)selected_indices.size(); ++i) order[i] = i;
        sort(order.begin(), order.end(), [&](int a, int b) {
            if (critical_count[a] != critical_count[b]) return critical_count[a] < critical_count[b];
            return selected_indices[a] < selected_indices[b];
        });

        vector<char> selected_mark(total_k, 0);
        for (int idx : selected_indices) selected_mark[idx] = 1;

        int pool_size = min((int)order.size(), selected_indices.size() <= 40 ? 14 : 18);
        bool improved_this_round = false;
        vector<int> loss_count(total_j, 0);
        vector<int> touched;
        vector<int> need_targets;
        vector<pair<int, int> > cand1_scores;
        vector<int> remaining_targets;

        for (int ai = 0; ai < pool_size && !improved_this_round; ++ai) {
            int a_idx = selected_indices[order[ai]];
            for (int bi = ai + 1; bi < pool_size && !improved_this_round; ++bi) {
                int b_idx = selected_indices[order[bi]];
                for (int ci = bi + 1; ci < pool_size && !improved_this_round; ++ci) {
                    int c_idx = selected_indices[order[ci]];
                    touched.clear();
                    need_targets.clear();
                    for (int idx : {a_idx, b_idx, c_idx}) {
                        for (int x : k_covers[idx]) {
                            if (loss_count[x]++ == 0) touched.push_back(x);
                        }
                    }
                    for (int x : touched) {
                        if (cover_count[x] <= loss_count[x]) need_targets.push_back(x);
                        loss_count[x] = 0;
                    }

                    if (need_targets.empty()) {
                        vector<int> trial;
                        trial.reserve(selected_indices.size() - 3);
                        for (int idx : selected_indices) {
                            if (idx != a_idx && idx != b_idx && idx != c_idx) trial.push_back(idx);
                        }
                        selected_indices.swap(trial);
                        improved_this_round = true;
                        any_improved = true;
                        break;
                    }

                    int pivot_j = need_targets[0];
                    cand1_scores.clear();
                    for (int cand1 : j_covered_by[pivot_j]) {
                        if (selected_mark[cand1]) continue;
                        int gain = 0;
                        for (int x : need_targets) {
                            if ((k_cover_bits[cand1][x >> 6] >> (x & 63)) & 1ULL) ++gain;
                        }
                        if (gain > 0) cand1_scores.push_back({gain, cand1});
                    }
                    sort(cand1_scores.begin(), cand1_scores.end(), [&](const pair<int, int>& lhs, const pair<int, int>& rhs) {
                        if (lhs.first != rhs.first) return lhs.first > rhs.first;
                        return lhs.second < rhs.second;
                    });

                    int cand1_limit = min(32, (int)cand1_scores.size());
                    for (int cand_pos = 0; cand_pos < cand1_limit && !improved_this_round; ++cand_pos) {
                        int cand1 = cand1_scores[cand_pos].second;
                        remaining_targets.clear();
                        for (int x : need_targets) {
                            if (((k_cover_bits[cand1][x >> 6] >> (x & 63)) & 1ULL) == 0) {
                                remaining_targets.push_back(x);
                            }
                        }

                        vector<int> trial;
                        trial.reserve(selected_indices.size() - 2);
                        for (int idx : selected_indices) {
                            if (idx != a_idx && idx != b_idx && idx != c_idx) trial.push_back(idx);
                        }

                        if (remaining_targets.empty()) {
                            trial.push_back(cand1);
                            selected_indices.swap(trial);
                            improved_this_round = true;
                            any_improved = true;
                            break;
                        }

                        int pivot2 = remaining_targets[0];
                        for (int cand2 : j_covered_by[pivot2]) {
                            if (selected_mark[cand2] || cand2 == cand1) continue;
                            bool ok = true;
                            for (int x : remaining_targets) {
                                if (((k_cover_bits[cand2][x >> 6] >> (x & 63)) & 1ULL) == 0) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (!ok) continue;

                            trial.push_back(cand1);
                            trial.push_back(cand2);
                            selected_indices.swap(trial);
                            improved_this_round = true;
                            any_improved = true;
                            break;
                        }
                    }
                }
            }
        }

        if (!improved_this_round) break;
    }

    return any_improved;
}

static bool localSwapImprove(vector<int>& selected_indices,
                             const vector<vector<int>>& k_covers,
                             const vector<vector<int>>& j_covered_by,
                             const vector<vector<uint64_t>>& k_cover_bits,
                             int total_j,
                             int time_budget_ms) {
    if (selected_indices.empty() || time_budget_ms <= 0) return false;

    const auto deadline = chrono::steady_clock::now() + chrono::milliseconds(time_budget_ms);
    bool improved_any = false;
    int total_k = (int)k_cover_bits.size();
    int per_block_trial_limit = selected_indices.size() <= 80 ? 48 : 24;
    int global_trial_limit = selected_indices.size() <= 80 ? 512 : 256;

    while (chrono::steady_clock::now() < deadline) {
        vector<int> cover_count;
        vector<vector<uint64_t>> critical_bits;
        vector<int> critical_count;
        computeSelectedCriticalStats(selected_indices, k_covers, total_j, cover_count, critical_bits, critical_count);
        int current_score = totalCriticalCount(critical_count);

        vector<int> order(selected_indices.size());
        for (int i = 0; i < (int)selected_indices.size(); ++i) order[i] = i;
        sort(order.begin(), order.end(), [&](int a, int b) {
            if (critical_count[a] != critical_count[b]) return critical_count[a] < critical_count[b];
            return selected_indices[a] < selected_indices[b];
        });

        vector<char> selected_mark(total_k, 0);
        for (int idx : selected_indices) selected_mark[idx] = 1;

        bool changed = false;
        int candidate_trials = 0;
        for (int pos_index : order) {
            if (chrono::steady_clock::now() >= deadline) break;
            if (critical_count[pos_index] <= 0) continue;

            int old_idx = selected_indices[pos_index];
            int pivot_j = firstSetBit(critical_bits[pos_index]);
            if (pivot_j < 0) continue;

            int tried_for_block = 0;
            for (int cand : j_covered_by[pivot_j]) {
                if (chrono::steady_clock::now() >= deadline) break;
                if (selected_mark[cand]) continue;
                if (!isSubsetBits(critical_bits[pos_index], k_cover_bits[cand])) continue;

                vector<int> trial = selected_indices;
                trial[pos_index] = cand;
                sort(trial.begin(), trial.end());
                trial.erase(unique(trial.begin(), trial.end()), trial.end());
                if ((int)trial.size() != (int)selected_indices.size()) continue;

                pairCompressSelected(trial, k_covers, j_covered_by, k_cover_bits, total_j);

                vector<int> trial_cover_count;
                vector<vector<uint64_t>> trial_critical_bits;
                vector<int> trial_critical_count;
                computeSelectedCriticalStats(trial, k_covers, total_j, trial_cover_count, trial_critical_bits, trial_critical_count);
                int trial_score = totalCriticalCount(trial_critical_count);

                ++candidate_trials;
                ++tried_for_block;
                if ((int)trial.size() < (int)selected_indices.size() ||
                    ((int)trial.size() == (int)selected_indices.size() && trial_score < current_score)) {
                    selected_indices.swap(trial);
                    improved_any = true;
                    changed = true;
                    break;
                }
                if (tried_for_block >= per_block_trial_limit || candidate_trials >= global_trial_limit) break;
            }
            if (changed) break;
        }

        if (!changed) break;
    }

    return improved_any;
}

static int uncoveredGainBits(const vector<uint64_t>& uncovered_bits,
                             const vector<uint64_t>& cover_bits) {
    int gain = 0;
    for (size_t w = 0; w < uncovered_bits.size(); ++w) {
        gain += __builtin_popcountll(uncovered_bits[w] & cover_bits[w]);
    }
    return gain;
}

static bool ruinRebuildImprove(vector<int>& selected_indices,
                               const vector<vector<int>>& k_covers,
                               const vector<vector<int>>& j_covered_by,
                               const vector<vector<uint64_t>>& k_cover_bits,
                               int total_j,
                               int time_budget_ms) {
    if (selected_indices.empty() || time_budget_ms <= 0) return false;

    mt19937 rng(123456789u);
    int total_k = (int)k_cover_bits.size();
    int word_count = (total_j + 63) / 64;
    vector<uint64_t> full_bits(word_count, ~uint64_t(0));
    if (total_j % 64 != 0) full_bits.back() = (uint64_t(1) << (total_j % 64)) - 1;

    vector<int> best = selected_indices;
    vector<int> initial = selected_indices;
    const auto deadline = chrono::steady_clock::now() + chrono::milliseconds(time_budget_ms);
    int stagnant_rounds = 0;
    int max_stagnant_rounds = max(8, min(20, total_j / 120));
    int best_score = INT32_MAX;
    {
        vector<int> cover_count;
        vector<vector<uint64_t> > critical_bits;
        vector<int> critical_count;
        computeSelectedCriticalStats(best, k_covers, total_j, cover_count, critical_bits, critical_count);
        best_score = totalCriticalCount(critical_count);
    }

    while (chrono::steady_clock::now() < deadline && stagnant_rounds < max_stagnant_rounds) {
        vector<int> cover_count;
        vector<vector<uint64_t>> critical_bits;
        vector<int> critical_count;
        computeSelectedCriticalStats(best, k_covers, total_j, cover_count, critical_bits, critical_count);

        vector<int> order(best.size());
        for (int i = 0; i < (int)best.size(); ++i) order[i] = i;
        sort(order.begin(), order.end(), [&](int a, int b) {
            if (critical_count[a] != critical_count[b]) return critical_count[a] < critical_count[b];
            return best[a] < best[b];
        });

        int remove_count = (best.size() > 280) ? 18 : (best.size() > 260 ? 12 : 8);
        int pool_size = min((int)order.size(), remove_count * 3);
        if (pool_size <= 0) break;

        vector<int> chosen_pos(order.begin(), order.begin() + pool_size);
        shuffle(chosen_pos.begin(), chosen_pos.end(), rng);
        chosen_pos.resize(min(remove_count, (int)chosen_pos.size()));
        vector<char> remove_mark(best.size(), 0);
        for (int pos : chosen_pos) remove_mark[pos] = 1;

        vector<int> trial;
        trial.reserve(best.size());
        vector<char> selected_mark(total_k, 0);
        vector<uint64_t> uncovered_bits = full_bits;
        for (size_t pos = 0; pos < best.size(); ++pos) {
            if (remove_mark[pos]) continue;
            int idx = best[pos];
            trial.push_back(idx);
            selected_mark[idx] = 1;
            for (int w = 0; w < word_count; ++w) uncovered_bits[w] &= ~k_cover_bits[idx][w];
        }

        while (chrono::steady_clock::now() < deadline) {
            int pivot_j = firstSetBit(uncovered_bits);
            if (pivot_j < 0) break;

            int best_gain = 0;
            vector<int> best_candidates;
            for (int cand : j_covered_by[pivot_j]) {
                if (selected_mark[cand]) continue;
                int gain = uncoveredGainBits(uncovered_bits, k_cover_bits[cand]);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_candidates.clear();
                    best_candidates.push_back(cand);
                } else if (gain == best_gain && gain > 0 && (int)best_candidates.size() < 16) {
                    best_candidates.push_back(cand);
                }
            }
            if (best_gain <= 0 || best_candidates.empty()) break;

            uniform_int_distribution<int> pick_dist(0, (int)best_candidates.size() - 1);
            int chosen = best_candidates[pick_dist(rng)];
            selected_mark[chosen] = 1;
            trial.push_back(chosen);
            for (int w = 0; w < word_count; ++w) uncovered_bits[w] &= ~k_cover_bits[chosen][w];
        }

        if (firstSetBit(uncovered_bits) >= 0) continue;

        pairCompressSelected(trial, k_covers, j_covered_by, k_cover_bits, total_j);
        sort(trial.begin(), trial.end());
        trial.erase(unique(trial.begin(), trial.end()), trial.end());

        vector<int> trial_cover_count;
        vector<vector<uint64_t> > trial_critical_bits;
        vector<int> trial_critical_count;
        computeSelectedCriticalStats(trial, k_covers, total_j, trial_cover_count, trial_critical_bits, trial_critical_count);
        int trial_score = totalCriticalCount(trial_critical_count);

        if (trial.size() < best.size() ||
            (trial.size() == best.size() && trial_score < best_score)) {
            best.swap(trial);
            best_score = trial_score;
            stagnant_rounds = 0;
        } else {
            ++stagnant_rounds;
        }
    }

    if (best != initial) {
        selected_indices.swap(best);
        return true;
    }
    return false;
}

static void syncResultMasks(SelectionResult& result, const vector<Mask>& all_k_masks) {
    result.final_masks.clear();
    result.final_masks.reserve(result.selected_indices.size());
    for (int idx : result.selected_indices) result.final_masks.push_back(all_k_masks[idx]);
}

void cleanupRedundancy(vector<Mask>& final_results_masks,
                       vector<int>& selected_k_indices,
                       const vector<vector<int>>& k_covers,
                       int total_j) {
    if (selected_k_indices.empty()) return;

    bool changed = true;
    while (changed && selected_k_indices.size() > 1) {
        changed = false;
        for (size_t i = 0; i < selected_k_indices.size(); ++i) {
            vector<int> trial_indices = selected_k_indices;
            vector<Mask> trial_masks = final_results_masks;
            trial_indices.erase(trial_indices.begin() + (long)i);
            trial_masks.erase(trial_masks.begin() + (long)i);
            if (!trial_indices.empty() && coversAllJ(k_covers, trial_indices, total_j)) {
                selected_k_indices.swap(trial_indices);
                final_results_masks.swap(trial_masks);
                changed = true;
                break;
            }
        }
    }
}

static bool verifyFinalCoverage(const vector<int>& selected_indices,
                                const vector<vector<int>>& k_covers,
                                int total_j) {
    return coversAllJ(k_covers, selected_indices, total_j);
}

bool writeOutput(const vector<Mask>& final_results_masks,
                 const vector<int>& sample_n,
                 int m, int n, int k, int j_val, int s_val) {
    int y = (int)final_results_masks.size();
    int run_index = get_next_run_index(m, n, k, j_val, s_val);
    string filename = to_string(m) + "-" + to_string(n) + "-" + to_string(k) + "-" +
                      to_string(j_val) + "-" + to_string(s_val) + "-" + to_string(run_index) +
                      "-" + to_string(y) + ".txt";

    ofstream outfile(filename);
    if (!outfile.is_open()) return false;

    for (int i = 0; i < y; ++i) {
        outfile << i + 1 << ". ";
        Mask mask = final_results_masks[i];
        bool first = true;
        for (int bit = 0; bit < n; ++bit) {
            if (mask & (Mask(1) << bit)) {
                if (!first) outfile << ",";
                outfile << sample_n[bit];
                first = false;
            }
        }
        outfile << "\n";
    }
    return true;
}

int main(int argc, char* argv[]) {
    ProblemData data;
    if (!parseArgs(argc, argv, data)) return 1;

    vector<Mask> all_k_masks;
    vector<Mask> all_j_masks;
    getCombinationsBitmask(data.n, data.k, all_k_masks);
    getCombinationsBitmask(data.n, data.j_val, all_j_masks);

    int total_k = (int)all_k_masks.size();
    int total_j = (int)all_j_masks.size();
    if (total_k == 0 || total_j == 0) {
        cout << "错误: 组合生成失败，请检查参数" << endl;
        return 1;
    }

    vector<vector<int>> k_covers(total_k);
    vector<vector<int>> j_covered_by(total_j);
    vector<double> j_weight(total_j, 1.0);
    vector<vector<uint64_t>> k_cover_bits;
    buildCoverage(all_k_masks, all_j_masks, data.s_val, k_covers, j_covered_by, j_weight, k_cover_bits);

    vector<int> k_score(total_k, 0);
    vector<double> k_weighted_score(total_k, 0.0);
    vector<int> k_version(total_k, 0);
    for (int i = 0; i < total_k; ++i) {
        k_score[i] = (int)k_covers[i].size();
        double sum_w = 0.0;
        for (int x : k_covers[i]) sum_w += j_weight[x];
        k_weighted_score[i] = sum_w;
    }

    dominancePrune(all_k_masks, k_covers, j_covered_by, k_cover_bits, k_score, k_weighted_score, k_version, total_j);

    FastConfig fast_cfg;
    int scale_score = total_k + total_j;
    if (data.n <= 13) {
        fast_cfg.enabled = false;
        fast_cfg.aggressive = false;
        fast_cfg.min_keep_score = 1;
        fast_cfg.max_candidates_per_round = 0;
        fast_cfg.beam_width = 0;
        fast_cfg.time_budget_ms = 0;
    } else {
        fast_cfg.enabled = (scale_score > 50000);
        fast_cfg.aggressive = (scale_score > 180000);
        fast_cfg.min_keep_score = fast_cfg.enabled ? max(2, total_j / 2000) : 1;
        if (fast_cfg.aggressive) {
            fast_cfg.min_keep_score = max(fast_cfg.min_keep_score, max(4, total_j / 1000));
            fast_cfg.max_candidates_per_round = 12;
            fast_cfg.beam_width = 250;
            fast_cfg.time_budget_ms = 15000;
        } else if (fast_cfg.enabled) {
            fast_cfg.max_candidates_per_round = 24;
            fast_cfg.beam_width = 1000;
            fast_cfg.time_budget_ms = 30000;
        }
    }

    int exact_lower_bound_hint = genericCoverageLowerBound(data.n, data.k, data.j_val, data.s_val);
    if (data.s_val == data.j_val) {
        exact_lower_bound_hint = max(exact_lower_bound_hint, schoenheimLowerBound(data.n, data.k, data.j_val));
    }
    int acceptable_bound = (exact_lower_bound_hint * 110 + 99) / 100;

    SelectionResult result;
    bool solved_by_exact_tight_cover = false;
    int current_total_k = (int)k_covers.size();
    int cover_size = k_covers.empty() ? 0 : (int)k_covers[0].size();
    bool uniform_cover_size = cover_size > 0;
    for (int i = 1; i < current_total_k && uniform_cover_size; ++i) {
        if ((int)k_covers[i].size() != cover_size) uniform_cover_size = false;
    }
    bool should_try_exact_tight_cover =
        data.n <= 13 &&
        data.s_val == data.j_val &&
        uniform_cover_size &&
        cover_size > 0 &&
        total_j % cover_size == 0 &&
        exact_lower_bound_hint * cover_size == total_j &&
        total_j <= 5000 &&
        current_total_k <= 5000;
    if (should_try_exact_tight_cover) {
        result = exactTightCoverSearch(all_k_masks, k_covers, j_covered_by, total_j, cover_size);
        solved_by_exact_tight_cover = !result.final_masks.empty();
    }

    if (!solved_by_exact_tight_cover) {
        if (data.k == 6 && data.j_val == 6 && data.s_val == 4) {
            result = greedy664Select(all_k_masks, k_covers, j_covered_by, k_cover_bits, total_j);
        } else {
            result = greedySelect(all_k_masks, k_covers, j_covered_by, j_weight, k_cover_bits, total_j, fast_cfg);
        }
    }
    cleanupRedundancy(result.final_masks, result.selected_indices, k_covers, total_j);

    if (!solved_by_exact_tight_cover && data.k == 6 && data.j_val == 6 && data.s_val == 4) {
        int random_search_budget_ms = 0;
        if (data.n <= 15) random_search_budget_ms = 1500;
        else if (data.n <= 18) random_search_budget_ms = 6000;
        else if (data.n <= 20) random_search_budget_ms = 12000;
        else random_search_budget_ms = 20000;

        SelectionResult randomized_result = randomizedGreedyMultiStart(
            all_k_masks,
            k_covers,
            j_covered_by,
            k_cover_bits,
            total_j,
            random_search_budget_ms,
            (uint32_t)(data.n * 1000 + data.k * 100 + data.j_val * 10 + data.s_val)
        );
        if (!randomized_result.final_masks.empty() &&
            randomized_result.final_masks.size() < result.final_masks.size()) {
            result = std::move(randomized_result);
        }
    }

    vector<int> baseline_indices = result.selected_indices;
    vector<Mask> baseline_masks = result.final_masks;

    if (!solved_by_exact_tight_cover) {
        int local_search_budget_ms = 0;
        if (data.n <= 11) local_search_budget_ms = 1200;
        else if (data.n <= 13) local_search_budget_ms = 2500;
        else if (data.k == 6 && data.j_val == 6 && data.s_val == 4) {
            if (data.n <= 15) local_search_budget_ms = 8000;
            else if (data.n <= 18) local_search_budget_ms = 15000;
            else if (data.n <= 20) local_search_budget_ms = 25000;
            else local_search_budget_ms = 35000;
        }
        bool enable_family_local_search = local_search_budget_ms > 0;

        bool pair_improved = pairCompressSelected(result.selected_indices, k_covers, j_covered_by, k_cover_bits, total_j);
        bool triple_improved = false;
        if (data.k == 6 && data.j_val == 6 && data.s_val == 4) {
            triple_improved = tripleCompressSelected(
                result.selected_indices,
                k_covers,
                j_covered_by,
                k_cover_bits,
                total_j
            );
        }
        bool ruin_improved = false;
        if (enable_family_local_search) {
            ruin_improved = ruinRebuildImprove(
                result.selected_indices,
                k_covers,
                j_covered_by,
                k_cover_bits,
                total_j,
                local_search_budget_ms
            );
        }
        bool swap_improved = localSwapImprove(
            result.selected_indices,
            k_covers,
            j_covered_by,
            k_cover_bits,
            total_j,
            enable_family_local_search ? max(2000, local_search_budget_ms / 2) : 0
        );
        if (pair_improved || triple_improved || ruin_improved || swap_improved) {
            syncResultMasks(result, all_k_masks);
            cleanupRedundancy(result.final_masks, result.selected_indices, k_covers, total_j);
        } else {
            syncResultMasks(result, all_k_masks);
        }
        if (!coversAllJ(k_covers, result.selected_indices, total_j)) {
            result.selected_indices = std::move(baseline_indices);
            result.final_masks = std::move(baseline_masks);
        }
    } else {
        syncResultMasks(result, all_k_masks);
    }

    // The 6-6-4 family already goes through dedicated construction and
    // improvement passes above. Running exact refinement here can spend a
    // very long time trying to prove a tighter bound without improving the
    // practical answer, especially for n=12.
    bool skip_exact_refine = (data.k == 6 && data.j_val == 6 && data.s_val == 4);
    int exact_refine_budget_ms = 0;
    if (data.n <= 11) exact_refine_budget_ms = 800;
    else if (data.n <= 13) exact_refine_budget_ms = 1500;
    if (!solved_by_exact_tight_cover &&
        !skip_exact_refine &&
        data.n <= 13 &&
        exact_refine_budget_ms > 0 &&
        (exact_lower_bound_hint <= 1 ||
         ((int)result.selected_indices.size() > acceptable_bound &&
          (int)result.selected_indices.size() <= acceptable_bound + 5))) {
        SelectionResult exact_result = exactRefineSmall(
            all_k_masks,
            k_covers,
            j_covered_by,
            k_cover_bits,
            total_j,
            (int)result.final_masks.size(),
            exact_lower_bound_hint,
            exact_refine_budget_ms
        );
        if (!exact_result.final_masks.empty() && exact_result.final_masks.size() <= result.final_masks.size()) {
            result = std::move(exact_result);
        }
    }

    if (!verifyFinalCoverage(result.selected_indices, k_covers, total_j)) {
        cout << "错误: 最终结果未完整覆盖所有 j 子集，已判定为无效结果" << endl;
        return 1;
    }

    if (!writeOutput(result.final_masks, data.sample_n, data.m, data.n, data.k, data.j_val, data.s_val)) {
        cout << "错误: 文件写入失败" << endl;
        return 1;
    }
    return 0;
}
