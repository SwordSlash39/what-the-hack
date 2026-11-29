#include <WiFi.h>
#include <cstring>
#include <esp32-hal-ledc.h>

#if !__has_include("control_wifi.h")
#error "Copy control_wifi.example.h to control_wifi.h and set your hotspot credentials."
#endif
#include "control_wifi.h"
const IPAddress serverIP(192, 168, 137, 1);
const uint16_t serverPort = 8080;

WiFiClient client;

// Motor pins
int m1r1 = 6;
int m1r2 = 7;
int m2r1 = 12;
int m2r2 = 13;
const int liftPin1 = 48;
const int liftPin2 = 47;
const int servoPin = 9;

const uint32_t SERVO_PWM_HZ = 50;
const uint8_t SERVO_PWM_BITS = 14;
const uint32_t SERVO_PERIOD_US = 1000000 / SERVO_PWM_HZ;
const uint32_t SERVO_LOCKED_US = 544;
const uint32_t SERVO_OPEN_US = 2400;

const uint32_t NUDGE_MS = 200;
const uint32_t MAX_MOVE_MS = 3000;
const uint32_t MAX_LIFT_MS = 1000;
const uint32_t LIFT_NUDGE_MS = 500;
const uint32_t BRAKE_MS = 30;
const uint32_t WIFI_RETRY_MS = 15000;
const uint32_t TCP_RETRY_MS = 1000;
const uint32_t TCP_LOG_INTERVAL_MS = 5000;

uint32_t startedAt = 0;
uint32_t activeMs = 0;
uint32_t lastStopAt = 0;
uint32_t lastWifiAttempt = 0;
uint32_t lastTcpAttempt = 0;
uint32_t lastTcpReport = 0;
bool hadWifiAddress = false;
bool servoReady = false;
uint32_t moveId = 0;
uint32_t pendingMs = 0;
char pendingDirection = 0;
char input[40];
size_t inputLength = 0;
bool inputOverflow = false;

void mforward(int mno) {
  if (mno == 1) {
    digitalWrite(m1r1, LOW);
    digitalWrite(m1r2, HIGH);
  } else {
    digitalWrite(m2r1, LOW);
    digitalWrite(m2r2, HIGH);
  }
}

void mrev(int mno) {
  if (mno == 1) {
    digitalWrite(m1r1, HIGH);
    digitalWrite(m1r2, LOW);
  } else {
    digitalWrite(m2r1, HIGH);
    digitalWrite(m2r2, LOW);
  }
}

void mstop(int mno) {
  if (mno == 1) {
    digitalWrite(m1r1, HIGH);
    digitalWrite(m1r2, HIGH);
  } else {
    digitalWrite(m2r1, HIGH);
    digitalWrite(m2r2, HIGH);
  }
}

void timeMovement(uint32_t durationMs) {
  startedAt = millis();
  activeMs = durationMs;
}

void front(uint32_t durationMs) {
  mforward(1);
  mforward(2);
  timeMovement(durationMs);
}

void back(uint32_t durationMs) {
  mrev(1);
  mrev(2);
  timeMovement(durationMs);
}

void left(uint32_t durationMs) {
  mforward(1);
  mrev(2);
  timeMovement(durationMs);
}

void right(uint32_t durationMs) {
  mforward(2);
  mrev(1);
  timeMovement(durationMs);
}

void moveLift(bool up, uint32_t durationMs) {
  digitalWrite(liftPin1, up ? HIGH : LOW);
  digitalWrite(liftPin2, up ? LOW : HIGH);
  timeMovement(durationMs);
}

bool positionServo(uint32_t pulseUs) {
  uint32_t duty = ((1UL << SERVO_PWM_BITS) * pulseUs + SERVO_PERIOD_US / 2) / SERVO_PERIOD_US;
  return ledcWrite(servoPin, duty);
}

bool lock() {
  return positionServo(SERVO_LOCKED_US);
}

bool open() {
  return positionServo(SERVO_OPEN_US);
}

void stopp() {
  mstop(1);
  mstop(2);
  digitalWrite(liftPin1, HIGH);
  digitalWrite(liftPin2, HIGH);
  if (activeMs) lastStopAt = millis();
  activeMs = 0;
  pendingDirection = 0;
  moveId = 0;
}

void serviceMovement() {
  uint32_t now = millis();
  if (activeMs && now - startedAt >= activeMs) {
    uint32_t finished = moveId;
    stopp();
    if (finished) client.printf("DONE %lu\n", (unsigned long)finished);
  }
  if (!pendingDirection || now - lastStopAt < BRAKE_MS) return;
  char direction = pendingDirection;
  pendingDirection = 0;
  switch (direction) {
    case 'F': front(pendingMs); break;
    case 'B': back(pendingMs); break;
    case 'L': left(pendingMs); break;
    case 'R': right(pendingMs); break;
    case 'U': moveLift(true, pendingMs); break;
    case 'D': moveLift(false, pendingMs); break;
  }
}

bool readNumber(const char *&p, uint32_t &value, uint32_t limit) {
  if (*p < '0' || *p > '9') return false;
  value = 0;
  while (*p >= '0' && *p <= '9') {
    uint32_t digit = *p++ - '0';
    if (value > limit / 10 || (value == limit / 10 && digit > limit % 10)) return false;
    value = value * 10 + digit;
  }
  return value > 0;
}

bool handleCommand(const char *line) {
  if (std::strcmp(line, "LOCK") == 0) return servoReady && lock();
  if (std::strcmp(line, "OPEN") == 0) return servoReady && open();

  char command = *line;
  const char *p = line + 1;
  bool liftCheck = command == '?' && std::strcmp(p, " LIFT") == 0;
  bool servoCheck = command == '?' && std::strcmp(p, " LIFT SERVO") == 0;
  if (((command == 'S' || command == '?') && !*p) || liftCheck || servoCheck) {
    stopp();
    if (command == '?') {
      const char *reply = "READY 1";
      if (servoCheck) reply = servoReady ? "READY 1 LIFT LONG SERVO" : "READY 1 LIFT LONG";
      else if (liftCheck) reply = "READY 1 LIFT";
      client.printf("%s\n", reply);
      Serial.printf("[TCP] %s sent\n", reply);
    }
    return true;
  }
  bool lift = command == 'U' || command == 'D';
  if (!lift && command != 'F' && command != 'B' && command != 'L' && command != 'R') return false;

  uint32_t durationMs = lift ? LIFT_NUDGE_MS : NUDGE_MS;
  uint32_t limit = lift ? MAX_LIFT_MS : MAX_MOVE_MS;
  uint32_t id = 0;
  if (*p && (*p++ != ' ' || !readNumber(p, durationMs, limit))) return false;
  if (*p && (*p++ != ' ' || !readNumber(p, id, UINT32_MAX))) return false;
  if (*p) return false;

  stopp();
  pendingDirection = command;
  pendingMs = durationMs;
  moveId = id;
  return true;
}

void setup() {
  Serial.begin(115200);

  pinMode(m1r1, OUTPUT);
  pinMode(m1r2, OUTPUT);
  pinMode(m2r1, OUTPUT);
  pinMode(m2r2, OUTPUT);
  pinMode(liftPin1, OUTPUT);
  pinMode(liftPin2, OUTPUT);

  stopp();
  servoReady = ledcAttach(servoPin, SERVO_PWM_HZ, SERVO_PWM_BITS) && lock();
  if (!servoReady) Serial.println("[Servo] Could not set the initial lock position");

  Serial.println("[Robot] Timed socket control");
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, password);
  lastWifiAttempt = millis();
  Serial.println("[Wi-Fi] Waiting for a hotspot address");
}

void reconnect(bool wifiReady) {
  uint32_t now = millis();
  if (!wifiReady) {
    if (hadWifiAddress) {
      hadWifiAddress = false;
      client.stop();
      lastWifiAttempt = now;
      Serial.println("[Wi-Fi] Hotspot address lost");
    }
    // Give association and DHCP time to finish before forcing a reconnect.
    if (now - lastWifiAttempt >= WIFI_RETRY_MS) {
      lastWifiAttempt = now;
      Serial.printf("[Wi-Fi] Still waiting for an address (status %u)\n", (unsigned)WiFi.status());
      WiFi.reconnect();
    }
    return;
  }

  if (!hadWifiAddress) {
    hadWifiAddress = true;
    lastTcpAttempt = now - TCP_RETRY_MS;
    lastTcpReport = now - TCP_LOG_INTERVAL_MS;
    Serial.print("[Wi-Fi] Joined with address ");
    Serial.println(WiFi.localIP());
  }
  if (now - lastTcpAttempt < TCP_RETRY_MS) return;
  lastTcpAttempt = now;
  client.stop();
  if (client.connect(serverIP, serverPort, 1000)) {
    client.setNoDelay(true);
    Serial.println("[TCP] Connected to Socket Robot");
  } else if (now - lastTcpReport >= TCP_LOG_INTERVAL_MS) {
    lastTcpReport = now;
    Serial.print("[TCP] Couldn't reach ");
    Serial.print(serverIP);
    Serial.printf(":%u\n", (unsigned)serverPort);
  }
}

void loop() {
  bool wifiReady = WiFi.status() == WL_CONNECTED;
  // Reconnect calls can block, so take this path only with the motors stopped.
  if (!wifiReady || !client.connected()) {
    if (activeMs || pendingDirection) stopp();
    inputLength = 0;
    inputOverflow = false;
    reconnect(wifiReady);
    delay(2);
    return;
  }

  for (int i = 0; i < 96 && client.available(); ++i) {
    int next = client.read();
    if (next < 0) break;
    if (next == '\r') continue;
    if (next == '\n') {
      input[inputLength] = '\0';
      if (inputOverflow || (inputLength && !handleCommand(input))) {
        stopp();
        client.print("ERR\n");
      }
      inputLength = 0;
      inputOverflow = false;
    } else if (!inputOverflow) {
      if (next < ' ' || next > '~' || inputLength == sizeof(input) - 1) {
        inputOverflow = true;
        stopp();
      } else {
        input[inputLength++] = (char)next;
      }
    }
  }
  serviceMovement();
  delay(2);
}
