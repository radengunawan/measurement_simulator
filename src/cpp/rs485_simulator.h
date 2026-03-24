#pragma once
#include <cstdint>
#include <vector>
#include <string>
#include <random>

// Simulates RS485 Modbus RTU framing for a dimensional sensor
// Frame format: [Device ID][Function][Reg Hi][Reg Lo][Count Hi][Count Lo][CRC Lo][CRC Hi]

namespace RS485 {

constexpr uint8_t DEVICE_ID       = 0x01;
constexpr uint8_t FUNC_READ_HOLD  = 0x03;   // Read Holding Registers
constexpr uint8_t FUNC_WRITE_HOLD = 0x06;   // Write Single Register
constexpr float   NOMINAL_MM      = 50.0f;  // Nominal bar diameter (mm)
constexpr float   TOLERANCE_MM    = 0.5f;   // ±0.5 mm tolerance band

struct Frame {
    std::vector<uint8_t> bytes;
    bool valid = false;
};

// Encode a read request frame (Modbus RTU)
Frame build_read_request(uint8_t device_id, uint16_t reg_addr, uint16_t reg_count);

// Decode a response frame → returns raw register value
uint16_t decode_response(const Frame& frame);

// Simulate a sensor response: raw uint16 = diameter in units of 0.01 mm
Frame simulate_sensor_response(float true_value_mm, bool inject_fault = false);

// Convert raw register value → physical mm
float raw_to_mm(uint16_t raw);

// CRC16 (Modbus)
uint16_t crc16(const uint8_t* data, size_t len);

// Pretty-print a frame as hex string
std::string frame_to_hex(const Frame& frame);

} // namespace RS485
