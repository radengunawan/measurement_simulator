#include <iostream>
#include <fstream>
#include <thread>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <random>
#include "rs485_simulator.h"
#include "realtime_processor.h"

// ─────────────────────────────────────────────────────────────────────────────
// Entry point: simulates a full RS485 sensor loop at 10 Hz for 60 seconds,
// feeding measurements into the real-time processor and logging to CSV.
// ─────────────────────────────────────────────────────────────────────────────

int main() {
    using namespace RS485;
    using namespace RealTime;
    using namespace std::chrono_literals;

    std::cout << "=== Steel Mill Dimensional Measurement System ===\n";
    std::cout << "Sensor: RS485 Modbus RTU  |  Nominal: 50.00 mm  |  Rate: 10 Hz\n\n";

    // Setup processor
    Processor proc(/*window=*/8, /*nominal=*/50.0f, /*warn=*/0.5f, /*fault=*/1.5f);
    proc.on_alert([](const Measurement& m) {
        std::cerr << "[ALERT] Sample " << m.sample_id
                  << "  smoothed=" << m.smoothed_mm << " mm"
                  << "  → " << status_str(m.status) << " !\n";
    });

    // CSV log
    std::ofstream log("sensor_log.csv");
    log << Processor::csv_header() << '\n';

    // Simulate slow drift + occasional fault injection
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> drift_dist(-0.002f, 0.002f);
    std::uniform_int_distribution<int>    fault_chance(0, 99);

    float true_value = 50.0f;
    constexpr int TOTAL_SAMPLES = 200; // 200 samples @ 10 Hz = 20 s demo

    for (int i = 0; i < TOTAL_SAMPLES; ++i) {
        // Slow random drift
        true_value += drift_dist(rng);
        true_value  = std::clamp(true_value, 48.0f, 52.0f);

        bool inject_fault = (fault_chance(rng) < 3); // ~3% fault rate

        // Build TX request frame
        Frame tx = build_read_request(DEVICE_ID, 0x0000, 0x0001);
        std::cout << "[RS485] TX: " << frame_to_hex(tx) << '\n';

        // Simulate RX response from sensor
        Frame rx = simulate_sensor_response(true_value, inject_fault);
        std::cout << "[RS485] RX: " << frame_to_hex(rx) << '\n';

        // Decode
        uint16_t raw_reg = decode_response(rx);
        float    raw_mm  = raw_to_mm(raw_reg);

        // Process
        Measurement m = proc.process(raw_mm);

        std::cout << "[PROC]  #" << std::setw(4) << m.sample_id
                  << "  raw=" << std::fixed << std::setprecision(2) << m.raw_mm
                  << " mm  smoothed=" << m.smoothed_mm
                  << " mm  [" << status_str(m.status) << "]\n\n";

        log << Processor::to_csv(m) << '\n';

        std::this_thread::sleep_for(100ms); // 10 Hz
    }

    log.close();
    std::cout << "\n[DONE] Logged " << proc.sample_count()
              << " samples to sensor_log.csv\n";
    return 0;
}
