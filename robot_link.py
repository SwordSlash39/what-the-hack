"""ESP32 TCP transport. Logical directions follow the supplied control.py."""

from time import perf_counter

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QAbstractSocket, QHostAddress, QTcpServer

from robot_drive import MAX_MOVE_MS


PORT = 8080
MOTOR_CODES = {"forward": "R", "backward": "L", "left": "F", "right": "B"}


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
        self.status = ""
        self.pending = None
        self._deadline = 0.0
        self._next_listen = 0.0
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
            if self.ready:
                self._fail("The ESP32 did not confirm that the movement ended.")
            else:
                self._fail("The ESP32 needs the timed control.ino firmware.")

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
            self._deadline = perf_counter() + 1.5
            self._set_status("Checking the ESP32 firmware…")
            self._write(b"?\n")

    def _read(self):
        if self.peer is None or self.sender() is not self.peer:
            return
        self._input += bytes(self.peer.readAll())
        while b"\n" in self._input:
            line, self._input = self._input.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line == b"READY 1" and not self.ready:
                self.ready = True
                self._deadline = 0.0
                self._set_status("ESP32 connected")
            elif line.startswith(b"DONE ") and self.ready:
                if self.pending is not None and line == f"DONE {self.pending}".encode():
                    finished = self.pending
                    self.pending = None
                    self._deadline = 0.0
                    self.completed.emit(finished)
            elif line != b"":
                self._fail("The ESP32 returned an invalid motion response.")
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
        if code is None or not 1 <= pulse.ms <= MAX_MOVE_MS:
            raise ValueError("Invalid motor pulse.")
        move_id = self._next_id
        self._next_id = move_id % 0xFFFFFFFF + 1
        self.pending = move_id
        self._deadline = perf_counter() + pulse.ms / 1000 + 0.4
        if self._write(f"{code} {pulse.ms} {move_id}\n".encode("ascii")):
            return move_id
        return None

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
