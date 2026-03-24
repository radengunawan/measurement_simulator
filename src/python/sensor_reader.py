"""
sensor_reader.py
────────────────
Simulates reading dimensional sensor data over ETN/IP (EtherNet/IP).

In a real deployment this would use a CIP (Common Industrial Protocol)
library such as `pycomm3` to poll a Controller Tag from a PLC connected
to the sensor. Here we simulate the TCP framing to make the project
self-contained and runnable without hardware.

ETN/IP session flow simulated:
  1. RegisterSession  → session handle
  2. SendRRData (CIP Read Tag) → tag value
  3. UnRegisterSession

Usage:
    python sensor_reader.py                   # run simulated server + client demo
    python sensor_reader.py --host 192.168.1.5  # connect to real EtherNet/IP device
"""

import argparse
import socket
import struct
import threading
import time
import random

# ── EtherNet/IP constants ──────────────────────────────────────────────────────
ENIP_PORT        = 44818
CMD_REGISTER     = 0x0065
CMD_UNREGISTER   = 0x0066
CMD_SENDRRDATA   = 0x0065   # reuse for simplicity in simulation
ENIP_HEADER_FMT  = "<HHIIQQ"   # command, length, session, status, sender_ctx, options
ENIP_HEADER_SIZE = struct.calcsize(ENIP_HEADER_FMT)


def build_register_session() -> bytes:
    """Build RegisterSession request packet."""
    data    = struct.pack("<HH", 1, 0)  # protocol=1, options=0
    header  = struct.pack(ENIP_HEADER_FMT,
                          CMD_REGISTER, len(data), 0, 0, 0, 0)
    return header + data


def build_unregister(session_handle: int) -> bytes:
    header = struct.pack(ENIP_HEADER_FMT,
                         CMD_UNREGISTER, 0, session_handle, 0, 0, 0)
    return header


def parse_session_handle(response: bytes) -> int:
    if len(response) < ENIP_HEADER_SIZE:
        return 0
    cmd, length, session, status, _, _ = struct.unpack_from(
        ENIP_HEADER_FMT, response)
    return session


# ── Simulated EtherNet/IP server ───────────────────────────────────────────────
class SimulatedENIPServer(threading.Thread):
    """Minimal EtherNet/IP server that serves a single float tag: 'BarDiameter'."""

    def __init__(self, host="127.0.0.1", port=ENIP_PORT):
        super().__init__(daemon=True)
        self.host    = host
        self.port    = port
        self._sock   = None
        self._stop   = threading.Event()
        self.diameter = 50.0   # mm, drifts over time

    def stop(self): self._stop.set()

    def run(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(5)
        self._sock.settimeout(1.0)

        while not self._stop.is_set():
            try:
                conn, addr = self._sock.accept()
            except socket.timeout:
                continue
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        session = random.randint(1000, 9999)
        try:
            while True:
                data = conn.recv(1024)
                if not data:
                    break
                cmd = struct.unpack_from("<H", data)[0]

                if cmd == CMD_REGISTER:
                    # Send RegisterSession response with session handle
                    resp_data   = struct.pack("<HH", 1, 0)
                    resp_header = struct.pack(ENIP_HEADER_FMT,
                                             CMD_REGISTER, len(resp_data),
                                             session, 0, 0, 0)
                    conn.sendall(resp_header + resp_data)

                else:
                    # Simulate CIP Read Tag → return current diameter as float32
                    noise         = random.gauss(0, 0.08)
                    self.diameter += random.gauss(0, 0.003)
                    value         = self.diameter + noise
                    tag_value     = struct.pack("<f", value)

                    resp_header = struct.pack(ENIP_HEADER_FMT,
                                             0x0065, len(tag_value),
                                             session, 0, 0, 0)
                    conn.sendall(resp_header + tag_value)
        except Exception:
            pass
        finally:
            conn.close()


# ── Client ─────────────────────────────────────────────────────────────────────
class ENIPSensorReader:
    """Poll a dimensional measurement tag over EtherNet/IP."""

    def __init__(self, host: str, port: int = ENIP_PORT, timeout: float = 2.0):
        self.host     = host
        self.port     = port
        self.timeout  = timeout
        self._session = 0
        self._sock    = None

    def connect(self) -> bool:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(self.timeout)
            self._sock.connect((self.host, self.port))
            self._sock.sendall(build_register_session())
            resp = self._sock.recv(256)
            self._session = parse_session_handle(resp)
            print(f"[ENIP] Connected to {self.host}:{self.port}  "
                  f"session=0x{self._session:08X}")
            return self._session != 0
        except Exception as e:
            print(f"[ENIP] Connection failed: {e}")
            return False

    def read_diameter_mm(self) -> float | None:
        """Send CIP Read Tag request and decode float32 response."""
        # Minimal SendRRData with empty CIP payload (server returns diameter)
        dummy = struct.pack("<HH", 0x00, 0x00)
        header = struct.pack(ENIP_HEADER_FMT,
                             0x0070, len(dummy), self._session, 0, 0, 0)
        try:
            self._sock.sendall(header + dummy)
            resp = self._sock.recv(256)
            if len(resp) < ENIP_HEADER_SIZE + 4:
                return None
            value = struct.unpack_from("<f", resp, ENIP_HEADER_SIZE)[0]
            return round(value, 3)
        except Exception as e:
            print(f"[ENIP] Read error: {e}")
            return None

    def disconnect(self):
        if self._sock:
            try:
                self._sock.sendall(build_unregister(self._session))
                self._sock.close()
            except Exception:
                pass
        print("[ENIP] Disconnected")


# ── Demo ───────────────────────────────────────────────────────────────────────
def demo_local(n_samples: int = 20):
    server = SimulatedENIPServer()
    server.start()
    time.sleep(0.3)

    reader = ENIPSensorReader("127.0.0.1")
    if not reader.connect():
        return

    print(f"\n{'─'*50}")
    print(f"{'#':>4}  {'Diameter (mm)':>14}")
    print(f"{'─'*50}")

    readings = []
    for i in range(n_samples):
        val = reader.read_diameter_mm()
        if val is not None:
            readings.append(val)
            flag = " ⚠️  OUT-OF-TOLERANCE" if abs(val - 50.0) > 0.5 else ""
            print(f"{i+1:>4}  {val:>14.3f} mm{flag}")
        time.sleep(0.2)

    reader.disconnect()
    server.stop()

    avg = sum(readings)/len(readings) if readings else 0
    print(f"\n[SUMMARY] Samples={len(readings)}  Mean={avg:.3f} mm  "
          f"OOT={(sum(1 for r in readings if abs(r-50)>0.5))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",    default=None,
                        help="ETN/IP device host (omit for local simulation)")
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()

    if args.host:
        reader = ENIPSensorReader(args.host)
        if reader.connect():
            for i in range(args.samples):
                val = reader.read_diameter_mm()
                print(f"#{i+1}  {val} mm")
                time.sleep(0.1)
            reader.disconnect()
    else:
        demo_local(args.samples)


if __name__ == "__main__":
    main()
