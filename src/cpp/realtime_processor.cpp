#include "realtime_processor.h"
#include <numeric>
#include <sstream>
#include <iomanip>
#include <cmath>

namespace RealTime {

Processor::Processor(size_t window_size, float nominal_mm,
                     float warn_band_mm, float fault_band_mm)
    : window_size_(window_size)
    , nominal_mm_(nominal_mm)
    , warn_band_(warn_band_mm)
    , fault_band_(fault_band_mm) {}

Measurement Processor::process(float raw_mm) {
    buffer_.push_back(raw_mm);
    if (buffer_.size() > window_size_)
        buffer_.pop_front();

    float smoothed = sliding_average();
    Status st      = classify(smoothed);

    Measurement m{ raw_mm, smoothed, st, ++sample_id_ };

    if (st != Status::OK && alert_cb_)
        alert_cb_(m);

    return m;
}

float Processor::sliding_average() const {
    float sum = 0.0f;
    for (float v : buffer_) sum += v;
    return sum / static_cast<float>(buffer_.size());
}

Status Processor::classify(float smoothed_mm) const {
    float delta = std::abs(smoothed_mm - nominal_mm_);
    if (delta > fault_band_) return Status::FAULT;
    if (delta > warn_band_)  return Status::WARNING;
    return Status::OK;
}

std::string status_str(Status s) {
    switch (s) {
        case Status::OK:      return "OK";
        case Status::WARNING: return "WARNING";
        case Status::FAULT:   return "FAULT";
    }
    return "UNKNOWN";
}

std::string Processor::csv_header() {
    return "sample_id,raw_mm,smoothed_mm,status";
}

std::string Processor::to_csv(const Measurement& m) {
    std::ostringstream oss;
    oss << m.sample_id << ','
        << std::fixed << std::setprecision(3) << m.raw_mm << ','
        << std::fixed << std::setprecision(3) << m.smoothed_mm << ','
        << status_str(m.status);
    return oss.str();
}

} // namespace RealTime
