#pragma once
#include <deque>
#include <string>
#include <functional>
#include <cstddef>

// Real-time dimensional data processor
// - Ring buffer for sliding-window smoothing
// - Tolerance band alerting
// - CSV logging

namespace RealTime {

enum class Status { OK, WARNING, FAULT };

struct Measurement {
    float   raw_mm;
    float   smoothed_mm;
    Status  status;
    int     sample_id;
};

using AlertCallback = std::function<void(const Measurement&)>;

class Processor {
public:
    explicit Processor(size_t window_size   = 8,
                       float  nominal_mm    = 50.0f,
                       float  warn_band_mm  = 0.5f,
                       float  fault_band_mm = 1.5f);

    // Feed a new raw measurement; returns annotated result
    Measurement process(float raw_mm);

    // Register callback fired on WARNING or FAULT
    void on_alert(AlertCallback cb) { alert_cb_ = cb; }

    // Dump CSV header
    static std::string csv_header();

    // Dump a measurement as CSV row
    static std::string to_csv(const Measurement& m);

    int sample_count() const { return sample_id_; }

private:
    std::deque<float> buffer_;
    size_t            window_size_;
    float             nominal_mm_;
    float             warn_band_;
    float             fault_band_;
    int               sample_id_ = 0;
    AlertCallback     alert_cb_;

    float sliding_average() const;
    Status classify(float smoothed_mm) const;
};

std::string status_str(Status s);

} // namespace RealTime
