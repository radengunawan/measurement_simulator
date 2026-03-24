#include "rs485_simulator.h"
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <cmath>

namespace RS485 {

// ── CRC16 Modbus ──────────────────────────────────────────────────────────────
uint16_t crc16(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]);
        for (int j = 0; j < 8; ++j) {
            if (crc & 0x0001) crc = (crc >> 1) ^ 0xA001;
            else              crc >>= 1;
        }
    }
    return crc;
}

// ── Build read request frame ──────────────────────────────────────────────────
Frame build_read_request(uint8_t device_id, uint16_t reg_addr, uint16_t reg_count) {
    Frame f;
    f.bytes = {
        device_id,
        FUNC_READ_HOLD,
        static_cast<uint8_t>(reg_addr  >> 8),
        static_cast<uint8_t>(reg_addr  & 0xFF),
        static_cast<uint8_t>(reg_count >> 8),
        static_cast<uint8_t>(reg_count & 0xFF)
    };
    uint16_t crc = crc16(f.bytes.data(), f.bytes.size());
    f.bytes.push_back(static_cast<uint8_t>(crc & 0xFF));
    f.bytes.push_back(static_cast<uint8_t>(crc >> 8));
    f.valid = true;
    return f;
}

// ── Simulate sensor response ──────────────────────────────────────────────────
// Encodes physical mm value → uint16 (0.01 mm resolution), wraps in Modbus response
Frame simulate_sensor_response(float true_value_mm, bool inject_fault) {
    static std::mt19937 rng(42);
    static std::normal_distribution<float> noise(0.0f, 0.05f); // ±0.05 mm noise

    float measured = true_value_mm + noise(rng);
    if (inject_fault) {
        // Inject a spike: ±2–4 mm outlier
        std::uniform_real_distribution<float> spike(2.0f, 4.0f);
        measured += (rng() % 2 == 0 ? 1 : -1) * spike(rng);
    }

    uint16_t raw = static_cast<uint16_t>(std::round(measured * 100.0f)); // 0.01mm units

    Frame f;
    f.bytes = {
        DEVICE_ID,
        FUNC_READ_HOLD,
        0x02,                                         // byte count = 2
        static_cast<uint8_t>(raw >> 8),
        static_cast<uint8_t>(raw & 0xFF)
    };
    uint16_t crc = crc16(f.bytes.data(), f.bytes.size());
    f.bytes.push_back(static_cast<uint8_t>(crc & 0xFF));
    f.bytes.push_back(static_cast<uint8_t>(crc >> 8));
    f.valid = true;
    return f;
}

// ── Decode response frame ─────────────────────────────────────────────────────
uint16_t decode_response(const Frame& frame) {
    if (frame.bytes.size() < 7)
        throw std::runtime_error("Frame too short");

    // Verify CRC
    uint16_t received_crc = frame.bytes[frame.bytes.size()-2]
                          | (frame.bytes[frame.bytes.size()-1] << 8);
    uint16_t computed_crc = crc16(frame.bytes.data(), frame.bytes.size()-2);
    if (received_crc != computed_crc)
        throw std::runtime_error("CRC mismatch");

    return (static_cast<uint16_t>(frame.bytes[3]) << 8) | frame.bytes[4];
}

// ── Unit conversion ───────────────────────────────────────────────────────────
float raw_to_mm(uint16_t raw) {
    return static_cast<float>(raw) / 100.0f;
}

// ── Hex dump ──────────────────────────────────────────────────────────────────
std::string frame_to_hex(const Frame& frame) {
    std::ostringstream oss;
    for (size_t i = 0; i < frame.bytes.size(); ++i) {
        if (i) oss << ' ';
        oss << std::uppercase << std::hex
            << std::setw(2) << std::setfill('0')
            << static_cast<int>(frame.bytes[i]);
    }
    return oss.str();
}

} // namespace RS485
