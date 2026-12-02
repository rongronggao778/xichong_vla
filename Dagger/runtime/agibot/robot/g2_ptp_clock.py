"""Read the robot PHC directly; never fall back to wall time or fit an offset."""

import os
import time


class PTPClock:
    domain = "linux_phc:/dev/ptp_xgi0"

    def __init__(self, device="/dev/ptp_xgi0"):
        self.device = device
        self.fd = os.open(device, os.O_RDONLY | os.O_CLOEXEC)
        self.clock_id = ((~self.fd) << 3) | 3
        self.last_ptp = self.last_monotonic = None
        try:
            self.now_ns()
        except Exception:
            self.close()
            raise

    def now_ns(self):
        if self.fd is None:
            raise RuntimeError("PTP clock is closed")
        monotonic = time.monotonic_ns()
        ptp = time.clock_gettime_ns(self.clock_id)
        if ptp <= 0:
            raise RuntimeError("invalid PTP clock")
        if self.last_ptp is not None:
            advance = ptp - self.last_ptp
            elapsed = monotonic - self.last_monotonic
            if advance < 0 or abs(advance - elapsed) > 50_000_000:
                raise RuntimeError("PTP clock jumped relative to monotonic clock")
        self.last_ptp, self.last_monotonic = ptp, monotonic
        return ptp

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def sensor_age_s(now_ns, sensor_ns):
    if not isinstance(sensor_ns, int) or sensor_ns <= 0:
        raise ValueError("invalid sensor timestamp")
    return (now_ns - sensor_ns) / 1e9
