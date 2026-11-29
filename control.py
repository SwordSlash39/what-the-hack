import socket
import keyboard

HOST = "0.0.0.0"
PORT = 8080

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)

print("Waiting for ESP32-S3...")

conn, addr = server.accept()
print(f"Connected: {addr}")

print("""
CONTROLS
--------
↑  Forward
↓  Backward
←  Left
→  Right
W  Lift up
S  Lift down
K  Lock servo
O  Unlock servo
SPACE  Stop
ESC    Quit
""")

keymap = {
    "up": "L",
    "down": "R",
    "left": "B",
    "right": "F",
    "w": "U",
    "s": "D",
    "k": "LOCK",
    "o": "OPEN",
    "space": "S",
}

try:
    while True:
        event = keyboard.read_event()

        if event.event_type != keyboard.KEY_DOWN:
            continue

        if event.name == "esc":
            conn.sendall(b"S\n")
            break

        if event.name in keymap:
            if event.name in ("w", "s", "k", "o") and any(keyboard.is_pressed(key) for key in ("ctrl", "alt", "windows")):
                continue
            command = keymap[event.name]
            conn.sendall((command + "\n").encode())
            print(f"Sent: {command}")

except (BrokenPipeError, ConnectionResetError):
    print("ESP32 disconnected!")

finally:
    conn.close()
    server.close()
