#include "bytetrack_lite.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

enum class TrackState {
    kNew = 0,
    kTracked = 1,
    kLost = 2,
    kRemoved = 3,
};

using Vec4 = std::array<float, 4>;
using Vec8 = std::array<float, 8>;
using Mat4 = std::array<std::array<float, 4>, 4>;
using Mat8 = std::array<std::array<float, 8>, 8>;

struct Tlwh {
    float x;
    float y;
    float w;
    float h;
};

struct DetectionCandidate {
    Tlwh tlwh;
    float score;
    int det_index;
};

struct MatchResult {
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_rows;
    std::vector<int> unmatched_cols;
};

struct IdCounter {
    static constexpr int kNoId = -1;
    int next_id;

    explicit IdCounter(int start = 0) : next_id(start) {}

    int new_id() { return next_id++; }
    void reset(int start = 0) { next_id = start; }
};

static Mat8 make_identity8() {
    Mat8 m{};
    for (int i = 0; i < 8; ++i) {
        m[i][i] = 1.0f;
    }
    return m;
}

class KalmanFilter {
public:
    KalmanFilter() {
        motion_mat_ = make_identity8();
        for (int i = 0; i < 4; ++i) {
            motion_mat_[i][4 + i] = 1.0f;
        }
    }

    void initiate(const Vec4& measurement, Vec8* mean, Mat8* covariance) const {
        *mean = {measurement[0], measurement[1], measurement[2], measurement[3], 0.0f, 0.0f, 0.0f, 0.0f};
        const float h = std::max(1.0f, measurement[3]);
        const std::array<float, 8> std = {
            2.0f * std_weight_position_ * h,
            2.0f * std_weight_position_ * h,
            1e-2f,
            2.0f * std_weight_position_ * h,
            10.0f * std_weight_velocity_ * h,
            10.0f * std_weight_velocity_ * h,
            1e-5f,
            10.0f * std_weight_velocity_ * h,
        };
        *covariance = {};
        for (int i = 0; i < 8; ++i) {
            (*covariance)[i][i] = std[i] * std[i];
        }
    }

    void predict(Vec8* mean, Mat8* covariance) const {
        const float h = std::max(1.0f, (*mean)[3]);
        const std::array<float, 8> std = {
            std_weight_position_ * h,
            std_weight_position_ * h,
            1e-2f,
            std_weight_position_ * h,
            std_weight_velocity_ * h,
            std_weight_velocity_ * h,
            1e-5f,
            std_weight_velocity_ * h,
        };

        Vec8 predicted{};
        for (int i = 0; i < 8; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < 8; ++j) {
                sum += motion_mat_[i][j] * (*mean)[j];
            }
            predicted[i] = sum;
        }

        Mat8 fp{};
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    sum += motion_mat_[i][k] * (*covariance)[k][j];
                }
                fp[i][j] = sum;
            }
        }

        Mat8 next_cov{};
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    sum += fp[i][k] * motion_mat_[j][k];
                }
                next_cov[i][j] = sum;
            }
            next_cov[i][i] += std[i] * std[i];
        }

        *mean = predicted;
        *covariance = next_cov;
    }

    void update(Vec8* mean, Mat8* covariance, const Vec4& measurement) const {
        Vec4 projected_mean{};
        Mat4 projected_cov{};
        project(*mean, *covariance, &projected_mean, &projected_cov);

        Mat4 projected_cov_inv{};
        if (!invert_4x4(projected_cov, &projected_cov_inv)) {
            return;
        }

        float kalman_gain[8][4]{};
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += (*covariance)[i][k] * projected_cov_inv[k][j];
                }
                kalman_gain[i][j] = sum;
            }
        }

        Vec4 innovation{};
        for (int i = 0; i < 4; ++i) {
            innovation[i] = measurement[i] - projected_mean[i];
        }

        for (int i = 0; i < 8; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                sum += kalman_gain[i][j] * innovation[j];
            }
            (*mean)[i] += sum;
        }

        Mat8 new_cov = *covariance;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                float sum = 0.0f;
                for (int m = 0; m < 4; ++m) {
                    for (int n = 0; n < 4; ++n) {
                        sum += kalman_gain[i][m] * projected_cov[m][n] * kalman_gain[j][n];
                    }
                }
                new_cov[i][j] -= sum;
            }
        }
        *covariance = new_cov;
    }

private:
    void project(const Vec8& mean, const Mat8& covariance, Vec4* projected_mean, Mat4* projected_cov) const {
        for (int i = 0; i < 4; ++i) {
            (*projected_mean)[i] = mean[i];
        }
        *projected_cov = {};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                (*projected_cov)[i][j] = covariance[i][j];
            }
        }

        const float h = std::max(1.0f, mean[3]);
        const std::array<float, 4> std = {
            std_weight_position_ * h,
            std_weight_position_ * h,
            1e-1f,
            std_weight_position_ * h,
        };
        for (int i = 0; i < 4; ++i) {
            (*projected_cov)[i][i] += std[i] * std[i];
        }
    }

    static bool invert_4x4(const Mat4& src, Mat4* dst) {
        float aug[4][8]{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                aug[i][j] = src[i][j];
                aug[i][4 + j] = (i == j) ? 1.0f : 0.0f;
            }
        }

        for (int col = 0; col < 4; ++col) {
            int pivot = col;
            for (int row = col + 1; row < 4; ++row) {
                if (std::fabs(aug[row][col]) > std::fabs(aug[pivot][col])) {
                    pivot = row;
                }
            }
            if (std::fabs(aug[pivot][col]) < 1e-6f) {
                return false;
            }
            if (pivot != col) {
                for (int k = 0; k < 8; ++k) {
                    std::swap(aug[col][k], aug[pivot][k]);
                }
            }
            const float denom = aug[col][col];
            for (int k = 0; k < 8; ++k) {
                aug[col][k] /= denom;
            }
            for (int row = 0; row < 4; ++row) {
                if (row == col) {
                    continue;
                }
                const float factor = aug[row][col];
                for (int k = 0; k < 8; ++k) {
                    aug[row][k] -= factor * aug[col][k];
                }
            }
        }

        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                (*dst)[i][j] = aug[i][4 + j];
            }
        }
        return true;
    }

    Mat8 motion_mat_{};
    float std_weight_position_ = 1.0f / 20.0f;
    float std_weight_velocity_ = 1.0f / 160.0f;
};

struct STrack {
    TrackState state = TrackState::kNew;
    bool is_activated = false;
    int start_frame = 0;
    int frame_id = 0;

    Tlwh initial_tlwh{0.0f, 0.0f, 0.0f, 0.0f};
    Tlwh tlwh{0.0f, 0.0f, 0.0f, 0.0f};
    float score = 0.0f;
    int tracklet_len = 0;
    int minimum_consecutive_frames = 1;

    int internal_track_id = IdCounter::kNoId;
    int external_track_id = IdCounter::kNoId;

    Vec8 mean{};
    Mat8 covariance{};
    bool has_kalman = false;

    void predict(const KalmanFilter& kalman_filter) {
        if (!has_kalman) {
            return;
        }
        Vec8 mean_state = mean;
        if (state != TrackState::kTracked) {
            mean_state[7] = 0.0f;
        }
        kalman_filter.predict(&mean_state, &covariance);
        mean = mean_state;
        update_tlwh_from_mean();
    }

    void activate(const KalmanFilter& kalman_filter,
                  int current_frame_id,
                  IdCounter* internal_counter,
                  IdCounter* external_counter) {
        internal_track_id = internal_counter->new_id();
        kalman_filter.initiate(tlwh_to_xyah(initial_tlwh), &mean, &covariance);
        has_kalman = true;
        update_tlwh_from_mean();

        tracklet_len = 0;
        state = TrackState::kTracked;
        if (current_frame_id == 1) {
            is_activated = true;
        }
        if (minimum_consecutive_frames == 1) {
            external_track_id = external_counter->new_id();
        }
        frame_id = current_frame_id;
        start_frame = current_frame_id;
    }

    void re_activate(const STrack& new_track,
                    int current_frame_id,
                    IdCounter* external_counter,
                    const KalmanFilter& kalman_filter) {
        if (!has_kalman) {
            return;
        }
        Vec4 measurement = tlwh_to_xyah(new_track.tlwh_view());
        kalman_filter.update(&mean, &covariance, measurement);
        update_tlwh_from_mean();
        tracklet_len = 0;
        state = TrackState::kTracked;
        is_activated = true;
        frame_id = current_frame_id;
        score = new_track.score;
        if (external_track_id == IdCounter::kNoId) {
            external_track_id = external_counter->new_id();
        }
    }

    void update(const STrack& new_track,
                int current_frame_id,
                IdCounter* external_counter,
                const KalmanFilter& kalman_filter) {
        if (!has_kalman) {
            return;
        }
        frame_id = current_frame_id;
        tracklet_len += 1;
        Vec4 measurement = tlwh_to_xyah(new_track.tlwh_view());
        kalman_filter.update(&mean, &covariance, measurement);
        update_tlwh_from_mean();
        state = TrackState::kTracked;
        if (tracklet_len == minimum_consecutive_frames) {
            is_activated = true;
            if (external_track_id == IdCounter::kNoId) {
                external_track_id = external_counter->new_id();
            }
        }
        score = new_track.score;
    }

    Tlwh tlwh_view() const {
        if (!has_kalman) {
            return initial_tlwh;
        }
        return tlwh;
    }

    std::array<float, 4> tlbr() const {
        const Tlwh box = tlwh_view();
        return {box.x, box.y, box.x + box.w, box.y + box.h};
    }

    void mark_lost() { state = TrackState::kLost; }
    void mark_removed() { state = TrackState::kRemoved; }

    static Vec4 tlwh_to_xyah(const Tlwh& src) {
        const float safe_h = std::max(1e-6f, src.h);
        return Vec4{src.x + src.w * 0.5f, src.y + src.h * 0.5f, src.w / safe_h, safe_h};
    }

    static Tlwh tlbr_to_tlwh(float x1, float y1, float x2, float y2) {
        return Tlwh{x1, y1, std::max(0.0f, x2 - x1), std::max(0.0f, y2 - y1)};
    }

    void update_tlwh_from_mean() {
        const float h = std::max(0.0f, mean[3]);
        const float w = std::max(0.0f, mean[2] * h);
        tlwh = Tlwh{mean[0] - w * 0.5f, mean[1] - h * 0.5f, w, h};
    }
};

static STrack make_detection_track(const object_detect_result& det,
                                   int det_index,
                                   int minimum_consecutive_frames) {
    const float x1 = static_cast<float>(det.box.left);
    const float y1 = static_cast<float>(det.box.top);
    const float x2 = static_cast<float>(det.box.right);
    const float y2 = static_cast<float>(det.box.bottom);
    STrack track;
    track.initial_tlwh = STrack::tlbr_to_tlwh(x1, y1, x2, y2);
    track.tlwh = track.initial_tlwh;
    track.score = det.prop;
    track.minimum_consecutive_frames = minimum_consecutive_frames;
    track.internal_track_id = det_index;
    return track;
}

static float iou_tlbr(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    const float xx1 = std::max(a[0], b[0]);
    const float yy1 = std::max(a[1], b[1]);
    const float xx2 = std::min(a[2], b[2]);
    const float yy2 = std::min(a[3], b[3]);
    const float w = std::max(0.0f, xx2 - xx1);
    const float h = std::max(0.0f, yy2 - yy1);
    const float inter = w * h;
    const float area_a = std::max(0.0f, a[2] - a[0]) * std::max(0.0f, a[3] - a[1]);
    const float area_b = std::max(0.0f, b[2] - b[0]) * std::max(0.0f, b[3] - b[1]);
    const float denom = area_a + area_b - inter;
    if (denom <= 1e-6f) {
        return 0.0f;
    }
    return inter / denom;
}

static std::vector<std::vector<float>> iou_distance(const std::vector<STrack>& tracks,
                                                    const std::vector<STrack>& detections) {
    std::vector<std::vector<float>> cost(tracks.size(), std::vector<float>(detections.size(), 1.0f));
    for (size_t i = 0; i < tracks.size(); ++i) {
        const auto a = tracks[i].tlbr();
        for (size_t j = 0; j < detections.size(); ++j) {
            cost[i][j] = 1.0f - iou_tlbr(a, detections[j].tlbr());
        }
    }
    return cost;
}

static std::vector<std::vector<float>> fuse_score(const std::vector<std::vector<float>>& cost_matrix,
                                                  const std::vector<STrack>& detections) {
    if (cost_matrix.empty()) {
        return cost_matrix;
    }
    std::vector<std::vector<float>> fused = cost_matrix;
    for (size_t i = 0; i < fused.size(); ++i) {
        for (size_t j = 0; j < fused[i].size(); ++j) {
            const float iou_sim = 1.0f - fused[i][j];
            fused[i][j] = 1.0f - iou_sim * detections[j].score;
        }
    }
    return fused;
}

static std::vector<int> hungarian_solve(const std::vector<std::vector<float>>& cost) {
    const int rows = static_cast<int>(cost.size());
    const int cols = rows > 0 ? static_cast<int>(cost[0].size()) : 0;
    const int n = std::max(rows, cols);
    const float pad_cost = 1.0f;

    std::vector<std::vector<float>> a(n + 1, std::vector<float>(n + 1, pad_cost));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            a[i + 1][j + 1] = cost[i][j];
        }
    }

    std::vector<float> u(n + 1, 0.0f), v(n + 1, 0.0f);
    std::vector<int> p(n + 1, 0), way(n + 1, 0);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<float> minv(n + 1, std::numeric_limits<float>::infinity());
        std::vector<char> used(n + 1, false);
        do {
            used[j0] = true;
            const int i0 = p[j0];
            int j1 = 0;
            float delta = std::numeric_limits<float>::infinity();
            for (int j = 1; j <= n; ++j) {
                if (used[j]) {
                    continue;
                }
                const float cur = a[i0][j] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> assignment(rows, -1);
    for (int j = 1; j <= n; ++j) {
        if (p[j] > 0 && p[j] <= rows && j <= cols) {
            assignment[p[j] - 1] = j - 1;
        }
    }
    return assignment;
}

static MatchResult linear_assignment(const std::vector<std::vector<float>>& cost_matrix,
                                     int rows,
                                     int cols,
                                     float thresh) {
    MatchResult out;
    if (rows == 0 || cols == 0) {
        for (int i = 0; i < rows; ++i) out.unmatched_rows.push_back(i);
        for (int j = 0; j < cols; ++j) out.unmatched_cols.push_back(j);
        return out;
    }

    std::vector<std::vector<float>> clipped = cost_matrix;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (clipped[i][j] > thresh) {
                clipped[i][j] = thresh + 1e-4f;
            }
        }
    }

    const std::vector<int> assignment = hungarian_solve(clipped);
    std::vector<char> used_cols(cols, false);
    for (int i = 0; i < rows; ++i) {
        const int col = assignment[i];
        if (col >= 0 && col < cols && cost_matrix[i][col] <= thresh) {
            out.matches.emplace_back(i, col);
            used_cols[col] = true;
        } else {
            out.unmatched_rows.push_back(i);
        }
    }
    for (int j = 0; j < cols; ++j) {
        if (!used_cols[j]) {
            out.unmatched_cols.push_back(j);
        }
    }
    return out;
}

static std::vector<STrack> joint_tracks(const std::vector<STrack>& a, const std::vector<STrack>& b) {
    std::vector<STrack> out;
    out.reserve(a.size() + b.size());
    std::unordered_set<int> seen;
    for (const auto& track : a) {
        out.push_back(track);
        seen.insert(track.internal_track_id);
    }
    for (const auto& track : b) {
        if (seen.insert(track.internal_track_id).second) {
            out.push_back(track);
        }
    }
    return out;
}

static std::vector<STrack> sub_tracks(const std::vector<STrack>& a, const std::vector<STrack>& b) {
    std::unordered_set<int> remove_ids;
    for (const auto& track : b) {
        remove_ids.insert(track.internal_track_id);
    }
    std::vector<STrack> out;
    out.reserve(a.size());
    for (const auto& track : a) {
        if (remove_ids.find(track.internal_track_id) == remove_ids.end()) {
            out.push_back(track);
        }
    }
    return out;
}

static std::pair<std::vector<STrack>, std::vector<STrack>> remove_duplicate_tracks(const std::vector<STrack>& tracks_a,
                                                                                    const std::vector<STrack>& tracks_b) {
    if (tracks_a.empty() || tracks_b.empty()) {
        return {tracks_a, tracks_b};
    }
    std::vector<int> dup_a;
    std::vector<int> dup_b;
    for (size_t i = 0; i < tracks_a.size(); ++i) {
        for (size_t j = 0; j < tracks_b.size(); ++j) {
            const float cost = 1.0f - iou_tlbr(tracks_a[i].tlbr(), tracks_b[j].tlbr());
            if (cost < 0.15f) {
                const int age_a = tracks_a[i].frame_id - tracks_a[i].start_frame;
                const int age_b = tracks_b[j].frame_id - tracks_b[j].start_frame;
                if (age_a > age_b) {
                    dup_b.push_back(static_cast<int>(j));
                } else {
                    dup_a.push_back(static_cast<int>(i));
                }
            }
        }
    }
    std::unordered_set<int> dup_a_set(dup_a.begin(), dup_a.end());
    std::unordered_set<int> dup_b_set(dup_b.begin(), dup_b.end());
    std::vector<STrack> out_a;
    std::vector<STrack> out_b;
    for (size_t i = 0; i < tracks_a.size(); ++i) {
        if (dup_a_set.find(static_cast<int>(i)) == dup_a_set.end()) {
            out_a.push_back(tracks_a[i]);
        }
    }
    for (size_t i = 0; i < tracks_b.size(); ++i) {
        if (dup_b_set.find(static_cast<int>(i)) == dup_b_set.end()) {
            out_b.push_back(tracks_b[i]);
        }
    }
    return {out_a, out_b};
}

}  // namespace

struct ByteTrackLite::Impl {
    float track_activation_threshold = 0.25f;
    float minimum_matching_threshold = 0.8f;
    int max_time_lost = 30;
    int minimum_consecutive_frames = 1;
    int frame_id = 0;

    KalmanFilter kalman_filter;
    KalmanFilter shared_kalman;
    IdCounter internal_id_counter;
    IdCounter external_id_counter{1};
    std::vector<STrack> tracked_tracks;
    std::vector<STrack> lost_tracks;
    std::vector<STrack> removed_tracks;

    float det_thresh() const { return track_activation_threshold + 0.1f; }

    void update_results(object_detect_result_list* results,
                        int det_idx,
                        const STrack& track) const {
        if (!results || det_idx < 0 || det_idx >= results->count) {
            return;
        }
        results->results[det_idx].tracker_id =
            track.is_activated ? track.external_track_id : -1;
    }

    void update(object_detect_result_list* results) {
        if (!results) {
            return;
        }
        ++frame_id;
        for (int i = 0; i < results->count; ++i) {
            results->results[i].tracker_id = -1;
        }

        std::vector<STrack> detections;
        std::vector<STrack> detections_second;
        detections.reserve(results->count);
        detections_second.reserve(results->count);

        for (int i = 0; i < results->count; ++i) {
            const object_detect_result& det = results->results[i];
            if (det.prop > track_activation_threshold) {
                detections.push_back(make_detection_track(det, i, minimum_consecutive_frames));
            } else if (det.prop > 0.1f && det.prop < track_activation_threshold) {
                detections_second.push_back(make_detection_track(det, i, minimum_consecutive_frames));
            }
        }

        std::vector<STrack> activated_tracks;
        std::vector<STrack> refind_tracks;
        std::vector<STrack> lost_now;
        std::vector<STrack> removed_now;

        std::vector<STrack> unconfirmed;
        std::vector<STrack> tracked_confirmed;
        for (const auto& track : tracked_tracks) {
            if (!track.is_activated) {
                unconfirmed.push_back(track);
            } else {
                tracked_confirmed.push_back(track);
            }
        }

        std::vector<STrack> strack_pool = joint_tracks(tracked_confirmed, lost_tracks);
        for (auto& track : strack_pool) {
            track.predict(shared_kalman);
        }

        std::vector<std::vector<float>> dists = fuse_score(iou_distance(strack_pool, detections), detections);
        MatchResult first_match = linear_assignment(
            dists,
            static_cast<int>(strack_pool.size()),
            static_cast<int>(detections.size()),
            minimum_matching_threshold);

        for (const auto& match : first_match.matches) {
            STrack track = strack_pool[match.first];
            const STrack& det = detections[match.second];
            if (track.state == TrackState::kTracked) {
                track.update(det, frame_id, &external_id_counter, kalman_filter);
                activated_tracks.push_back(track);
            } else {
                track.re_activate(det, frame_id, &external_id_counter, kalman_filter);
                refind_tracks.push_back(track);
            }
            update_results(results, det.internal_track_id, track);
        }

        std::vector<STrack> r_tracked_stracks;
        for (int idx : first_match.unmatched_rows) {
            if (idx >= 0 && idx < static_cast<int>(strack_pool.size()) && strack_pool[idx].state == TrackState::kTracked) {
                r_tracked_stracks.push_back(strack_pool[idx]);
            }
        }

        MatchResult second_match = linear_assignment(
            iou_distance(r_tracked_stracks, detections_second),
            static_cast<int>(r_tracked_stracks.size()),
            static_cast<int>(detections_second.size()),
            0.5f);

        for (const auto& match : second_match.matches) {
            STrack track = r_tracked_stracks[match.first];
            const STrack& det = detections_second[match.second];
            if (track.state == TrackState::kTracked) {
                track.update(det, frame_id, &external_id_counter, kalman_filter);
                activated_tracks.push_back(track);
            } else {
                track.re_activate(det, frame_id, &external_id_counter, kalman_filter);
                refind_tracks.push_back(track);
            }
            update_results(results, det.internal_track_id, track);
        }

        for (int idx : second_match.unmatched_rows) {
            if (idx >= 0 && idx < static_cast<int>(r_tracked_stracks.size())) {
                STrack track = r_tracked_stracks[idx];
                if (track.state != TrackState::kLost) {
                    track.mark_lost();
                    lost_now.push_back(track);
                }
            }
        }

        std::vector<STrack> unmatched_detections;
        for (int idx : first_match.unmatched_cols) {
            if (idx >= 0 && idx < static_cast<int>(detections.size())) {
                unmatched_detections.push_back(detections[idx]);
            }
        }

        MatchResult unconfirmed_match = linear_assignment(
            fuse_score(iou_distance(unconfirmed, unmatched_detections), unmatched_detections),
            static_cast<int>(unconfirmed.size()),
            static_cast<int>(unmatched_detections.size()),
            0.7f);

        for (const auto& match : unconfirmed_match.matches) {
            STrack track = unconfirmed[match.first];
            const STrack& det = unmatched_detections[match.second];
            track.update(det, frame_id, &external_id_counter, kalman_filter);
            activated_tracks.push_back(track);
            update_results(results, det.internal_track_id, track);
        }

        for (int idx : unconfirmed_match.unmatched_rows) {
            if (idx >= 0 && idx < static_cast<int>(unconfirmed.size())) {
                STrack track = unconfirmed[idx];
                track.mark_removed();
                removed_now.push_back(track);
            }
        }

        for (int idx : unconfirmed_match.unmatched_cols) {
            if (idx < 0 || idx >= static_cast<int>(unmatched_detections.size())) {
                continue;
            }
            STrack track = unmatched_detections[idx];
            const int det_idx = track.internal_track_id;
            if (track.score < det_thresh()) {
                continue;
            }
            track.activate(kalman_filter, frame_id, &internal_id_counter, &external_id_counter);
            activated_tracks.push_back(track);
            update_results(results, det_idx, track);
        }

        for (auto& track : lost_tracks) {
            if (frame_id - track.frame_id > max_time_lost) {
                track.mark_removed();
                removed_now.push_back(track);
            }
        }

        std::vector<STrack> current_tracked;
        for (const auto& track : tracked_tracks) {
            if (track.state == TrackState::kTracked) {
                current_tracked.push_back(track);
            }
        }
        current_tracked = sub_tracks(current_tracked, activated_tracks);
        current_tracked = sub_tracks(current_tracked, refind_tracks);
        current_tracked = sub_tracks(current_tracked, lost_now);
        current_tracked = sub_tracks(current_tracked, removed_now);
        tracked_tracks = joint_tracks(current_tracked, activated_tracks);
        tracked_tracks = joint_tracks(tracked_tracks, refind_tracks);
        lost_tracks = sub_tracks(lost_tracks, tracked_tracks);
        lost_tracks.insert(lost_tracks.end(), lost_now.begin(), lost_now.end());
        lost_tracks = sub_tracks(lost_tracks, removed_tracks);
        removed_tracks.insert(removed_tracks.end(), removed_now.begin(), removed_now.end());
        if (removed_tracks.size() > 1000) {
            removed_tracks.erase(removed_tracks.begin(), removed_tracks.end() - 1000);
        }

        auto dedup = remove_duplicate_tracks(tracked_tracks, lost_tracks);
        tracked_tracks = std::move(dedup.first);
        lost_tracks = std::move(dedup.second);
    }
};

ByteTrackLite::ByteTrackLite() : impl_(new Impl()) {}

ByteTrackLite::~ByteTrackLite() = default;

void ByteTrackLite::update(object_detect_result_list* results) {
    impl_->update(results);
}
