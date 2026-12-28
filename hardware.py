"""
Hardware controller stub (Phase 1: software only).

In Phase 1 there is NO Arduino connected. Calling `open_bin()` / `close_all()`
simply logs what it *would* do. The class is structured so that swapping in
real serial communication later is a ~5 minute change: fill in `_connect()`
and the marked lines in `_send()`, then construct HardwareController(port="COM3").

Hardware design: THREE independent servos, one per bin (green / blue / red) —
not a single rotating disk. Each servo has just two positions:
    OPEN_ANGLE  = 0    (flap swings open, item drops in)
    CLOSE_ANGLE = 90   (flap closed / resting)
Only one bin is ever open at a time; opening one implicitly closes the others
(prevents two flaps being open together on shared hardware/power).
"""

import logging

log = logging.getLogger("hardware")

# Every bin's servo uses the same two angles.
OPEN_ANGLE = 0
CLOSE_ANGLE = 90

BINS = ("green", "blue", "red")

# USB maker IDs of Arduino boards and the USB chips used on common clones.
ARDUINO_VENDOR_IDS = {
    0x2341, 0x2A03,   # Arduino
    0x1A86,           # CH340 / CH341
    0x0403,           # FTDI
    0x10C4,           # CP210x
}


class HardwareController:
    def __init__(self, port: str | None = None, baud: int = 9600):
        """
        port=None  -> Phase 1 stub mode (log only, no serial).
        port="COM3" (etc.) -> Phase 2, real serial (requires pyserial).
        """
        self.port = port
        self.baud = baud
        self._serial = None
        self.open_bin_name: str | None = None   # which bin's flap is currently open
        if port:
            self._connect()

    def _connect(self):
        try:
            import serial
            import serial.tools.list_ports
            import time
            
            target_port = None
            if self.port == "AUTO":
                ports = serial.tools.list_ports.comports()
                for p in ports:
                    # Only accept known boards: other ports may be Bluetooth
                    # links or unrelated devices.
                    desc = (p.description or "").lower()
                    if p.vid in ARDUINO_VENDOR_IDS or "arduino" in desc or "ch340" in desc:
                        target_port = p.device
                        break

                if not target_port:
                    log.warning("Hardware: no Arduino found, so bins will only open on screen. "
                                "If one is plugged in, set WASTE_PORT to its port (ports found: %s).",
                                ", ".join(p.device for p in ports) or "none")
                    return
                self.port = target_port
                
            self._serial = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(2)  # allow Arduino to reset after opening the port
            log.info("Hardware: Connected successfully to Arduino on %s @ %d baud", self.port, self.baud)
        except Exception as e:
            log.error("Hardware: Failed to connect to serial port %s: %s", self.port, e)

    def _send(self, bin_name: str, angle: int):
        """Move ONE bin's servo to `angle`. Protocol: "<BIN> <ANGLE>\\n", e.g.
        "GREEN 0\\n" / "GREEN 90\\n" — one line per servo command, easy for an
        Arduino sketch to parse (three servo objects, one per bin name)."""
        if self._serial is not None:
            command = f"{bin_name.upper()} {angle}\n".encode()
            self._serial.write(command)
        else:
            action = "OPEN" if angle == OPEN_ANGLE else "CLOSE"
            log.info("[SERVO STUB] %s servo -> %s (%d deg) [%s]",
                      bin_name.upper(), action, angle, bin_name)

    def open_bin(self, class_name: str) -> dict:
        """Open the flap for `class_name`'s bin. Closes any other bin first
        (only one flap open at a time)."""
        class_name = (class_name or "").lower()
        if class_name not in BINS:
            log.warning("Hardware: no bin for class %r — ignoring", class_name)
            return {"ok": False, "reason": f"no bin for '{class_name}'"}

        if self.open_bin_name and self.open_bin_name != class_name:
            self._send(self.open_bin_name, CLOSE_ANGLE)

        self._send(class_name, OPEN_ANGLE)
        self.open_bin_name = class_name
        return {"ok": True, "class": class_name, "angle": OPEN_ANGLE, "state": "open"}

    def close_all(self) -> dict:
        """Close whichever bin is currently open (called on confirm-drop)."""
        if self.open_bin_name:
            self._send(self.open_bin_name, CLOSE_ANGLE)
            closed = self.open_bin_name
            self.open_bin_name = None
            return {"ok": True, "class": closed, "angle": CLOSE_ANGLE, "state": "closed"}
        return {"ok": True, "class": None, "state": "already_closed"}

    # Back-compat alias: earlier code called this `rotate_to`.
    rotate_to = open_bin
