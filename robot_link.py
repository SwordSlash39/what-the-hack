"""ESP32 TCP transport. Logical directions follow the supplied control.py."""

from time import perf_counter

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QAbstractSocket, QHostAddress, QTcpServer

from robot_drive import LIFT_DIRECTIONS, MAX_LIFT_MS, MAX_MOVE_MS


PORT = 8080
HANDSHAKE_TIMEOUT = 5.0
HANDSHAKE_RETRY = 0.75
LIFT_PROBE_WINDOW = 1.5
LIFT_PROBE = b"? LIFT\n"
STANDARD_PROBE = b"?\n"
MOVE_GRACE_SECONDS = 0.4
MOTOR_CODES = {"forward": "L", "backward": "R", "left": "B", "right": "F", "up": "U", "down": "D"}


class RobotLink(QObject):
    status_changed = Signal(str)
    completed = Signal(int)
    fault = Signal(str)

    def __init__(self, parent=None, *, host=QHostAddress.SpecialAddress.AnyIPv4, port=PORT):
        super().__init__(parent)
        self.server = QTcpServer(self)
        self.server.setMaxPendingConnections(1)
        self.server.newConnection.connect(self._accept)
        self.host = QHostAddress(host)
        self.port = port
        self.peer = None
        self.ready = False
        self.supports_lift = False
        self.status = ""
        self.pending = None
        self._deadline = 0.0
        self._next_listen = 0.0
        self._next_probe = 0.0
        self._next_id = 1
        self._input = b""
        self.poll(perf_counter())

    def _set_status(self, text):
        self.status = text
        self.status_changed.emit(text)

    def poll(self, now):
        if not self.server.isListening() and now >= self._next_listen:
            self._next_listen = now + 2
            if self.server.listen(self.host, self.port):
                self._set_status(f"Waiting for ESP32 on TCP {self.server.serverPort()}")
            else:
                self._set_status(f"TCP {self.port} unavailable. Close control.py or the other robot app.")
        if self._deadline and now >= self._deadline:
            if self.pending is None:
                self._fail("Timed out waiting for the ESP32 firmware reply.")
            elif self.peer.state() == QAbstractSocket.SocketState.ConnectedState:
                self._finish_move()
            else:
                self._fail("ESP32 disconnected. Approach stopped.")
        elif self.peer is not None and not self.ready and now >= self._next_probe:
            self._probe(now)

    def _accept(self):
        while self.server.hasPendingConnections():
            peer = self.server.nextPendingConnection()
            if self.peer is not None:
                peer.abort()
                peer.deleteLater()
                continue
            self.peer = peer
            peer.setReadBufferSize(1024)
            peer.setSocketOption(QAbstractSocket.SocketOption.LowDelayOption, 1)
            peer.readyRead.connect(self._read)
            peer.disconnected.connect(self._disconnected)
            self._input = b""
            self._probe_command = LIFT_PROBE
            now = perf_counter()
            self._lift_probe_deadline = now + LIFT_PROBE_WINDOW
            self._deadline = now + HANDSHAKE_TIMEOUT
            self._set_status("ESP32 linked over TCP. Waiting for the firmware reply…")
            self._probe(now)

    def _probe(self, now):
        if self._probe_command == LIFT_PROBE and now >= self._lift_probe_deadline:
            self._probe_command = STANDARD_PROBE
            self._set_status("ESP32 linked over TCP. Trying the standard firmware handshake…")
        self._next_probe = now + HANDSHAKE_RETRY
        self._write(self._probe_command)

    def _read(self):
        if self.peer is None or self.sender() is not self.peer:
            return
        self._input += bytes(self.peer.readAll())
        while b"\n" in self._input:
            line, self._input = self._input.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line in (b"READY 1", b"READY 1 LIFT"):
                if not self.ready:
                    self.supports_lift = line == b"READY 1 LIFT"
                    self.ready = True
                    self._deadline = 0.0
                    self._set_status("ESP32 connected · lift available" if self.supports_lift else "ESP32 connected · drive only")
            elif line == b"ERR" and not self.ready:
                if self._probe_command == LIFT_PROBE:
                    now = perf_counter()
                    self._lift_probe_deadline = now
                    self._probe(now)
            elif line.startswith(b"DONE ") and self.ready:
                if self.pending is not None and line == f"DONE {self.pending}".encode():
                    self._finish_move()
            elif line != b"":
                if self.ready:
                    self._fail("The ESP32 returned an invalid motion response.")
                else:
                    self._fail("The ESP32 returned an unexpected firmware reply.")
                return
        if len(self._input) > 64:
            self._fail("The ESP32 returned an invalid motion response.")

    def _write(self, data):
        if self.peer is not None and self.peer.write(data) == len(data):
            self.peer.flush()
            return True
        self._fail("Lost the connection to the ESP32.")
        return False

    def move(self, pulse):
        if not self.ready or self.pending is not None:
            return None
        code = MOTOR_CODES.get(pulse.direction)
        lift = pulse.direction in LIFT_DIRECTIONS
        if lift and not self.supports_lift:
            return None
        limit = MAX_LIFT_MS if lift else MAX_MOVE_MS
        if code is None or not 1 <= pulse.ms <= limit:
            raise ValueError("Invalid motor pulse.")
        move_id = self._next_id
        self._next_id = move_id % 0xFFFFFFFF + 1
        self.pending = move_id
        self._deadline = perf_counter() + pulse.ms / 1000 + MOVE_GRACE_SECONDS
        if self._write(f"{code} {pulse.ms} {move_id}\n".encode("ascii")):
            return move_id
        return None

    def _finish_move(self):
        finished, self.pending = self.pending, None
        self._deadline = 0.0
        self.completed.emit(finished)

    def stop(self):
        self.pending = None
        if self.ready:
            self._deadline = 0.0
            self._write(b"S\n")

    def _disconnected(self):
        if self.sender() is self.peer:
            self._fail("ESP32 disconnected. Approach stopped.")

    def _fail(self, reason):
        peer, self.peer = self.peer, None
        was_ready = self.ready
        self.ready = False
        self.supports_lift = False
        self.pending = None
        self._deadline = 0.0
        self._input = b""
        if peer is not None:
            if was_ready:
                peer.write(b"S\n")
                peer.flush()
            peer.disconnectFromHost()
            peer.deleteLater()
        self._set_status(reason)
        self.fault.emit(reason)

    def close(self):
        self.stop()
        self.server.close()
        if self.peer is not None:
            self.peer.disconnectFromHost()
