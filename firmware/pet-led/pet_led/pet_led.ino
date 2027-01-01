// 桌宠灯带固件 —— ESP32-S3 极简 LED 控制器（串口优先）
//
// 控制协议（每行一条，115200）：
//   RGB r g b bri [fade]   例如：RGB 255 150 60 200 80
//   OFF
//   PING                   → PONG
//   STATE                  → 一行 JSON
//   HELP
//
// 串口：同时监听 USB CDC（原生 USB 口）和 UART0（COM 口，CH343 桥）
// WiFi 是可选的：存过 ssid/pass 才连（配置方式 POST /wifi）；不配也能纯串口用。
//
// 默认：GPIO38、144 颗、GRB

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>
#include <FastLED.h>
#include <ArduinoJson.h>
#include <ArduinoOTA.h>
#include <ESPmDNS.h>

// ---------------- 默认值 ----------------
#ifndef DEFAULT_LED_PIN
#define DEFAULT_LED_PIN 38
#endif
#ifndef DEFAULT_LED_COUNT
#define DEFAULT_LED_COUNT 144
#endif
#define AP_SSID "PetLED"
#define AP_PASS "petled123"
#define FW_VERSION "1.1.0-serial"
#define SERIAL_BAUD 115200

// ---------------- 全局 ----------------
Preferences prefs;
WebServer server(80);
bool httpStarted = false;

int   ledPin   = DEFAULT_LED_PIN;
int   ledCount = DEFAULT_LED_COUNT;
CRGB leds[DEFAULT_LED_COUNT];
bool  powerOn  = true;

uint8_t tgtR = 255, tgtG = 150, tgtB = 60, tgtBri = 200;
float   curR = 255, curG = 150, curB = 60, curBri = 200;
uint32_t lastFrame = 0;

uint32_t reqCount = 0;
uint32_t serialFrames = 0;
String wifiSsid, wifiPass;
String lineBufUsb, lineBufUart;

// ---------------- LED ----------------
void applyTarget(uint8_t r, uint8_t g, uint8_t b, uint8_t bri, bool on) {
  tgtR = r; tgtG = g; tgtB = b; tgtBri = bri; powerOn = on;
  reqCount++;
}

void render() {
  uint32_t now = millis();
  if (now - lastFrame < 16) return;
  lastFrame = now;
  float k = 0.35f;
  curR += (tgtR - curR) * k;
  curG += (tgtG - curG) * k;
  curB += (tgtB - curB) * k;
  curBri += (tgtBri - curBri) * k;
  float bri = powerOn ? (curBri / 255.0f) : 0.0f;
  CRGB c((uint8_t)(curR * bri), (uint8_t)(curG * bri), (uint8_t)(curB * bri));
  fill_solid(leds, ledCount, c);
  FastLED.show();
}

String stateJson() {
  StaticJsonDocument<384> doc;
  doc["on"] = powerOn;
  doc["r"] = tgtR; doc["g"] = tgtG; doc["b"] = tgtB;
  doc["bri"] = tgtBri;
  doc["count"] = ledCount;
  doc["pin"] = ledPin;
  doc["ip"] = (WiFi.status() == WL_CONNECTED) ? WiFi.localIP().toString() : "";
  doc["reqs"] = reqCount;
  doc["frames"] = serialFrames;
  doc["uptime"] = millis() / 1000;
  doc["version"] = FW_VERSION;
  String out; serializeJson(doc, out);
  return out;
}

// ---------------- 串口命令 ----------------
void reply(Stream &s, const String &msg) { s.println(msg); }

void handleCommand(String line, Stream &s) {
  line.trim();
  if (line.length() == 0) return;
  int sp1 = line.indexOf(' ');
  String cmd = (sp1 < 0) ? line : line.substring(0, sp1);
  cmd.toUpperCase();
  String rest = (sp1 < 0) ? "" : line.substring(sp1 + 1);

  if (cmd == "RGB") {
    int v[4] = {tgtR, tgtG, tgtB, tgtBri};
    int n = 0;
    int start = 0;
    while (n < 4 && start < (int)rest.length()) {
      int sp = rest.indexOf(' ', start);
      String tok = (sp < 0) ? rest.substring(start) : rest.substring(start, sp);
      tok.trim();
      if (tok.length()) v[n++] = constrain(tok.toInt(), 0, 255);
      if (sp < 0) break;
      start = sp + 1;
    }
    if (n < 3) { reply(s, "ERR args"); return; }
    applyTarget(v[0], v[1], v[2], (n >= 4 ? v[3] : tgtBri), true);
    serialFrames++;
    reply(s, "OK");
  } else if (cmd == "OFF") {
    applyTarget(0, 0, 0, 0, false);
    serialFrames++;
    reply(s, "OK");
  } else if (cmd == "PING") {
    reply(s, "PONG");
  } else if (cmd == "STATE") {
    reply(s, stateJson());
  } else if (cmd == "HELP") {
    reply(s, "RGB r g b bri | OFF | STATE | PING");
  } else {
    reply(s, "ERR unknown");
  }
}

void pollSerial(Stream &s, String &buf) {
  while (s.available()) {
    char c = (char)s.read();
    if (c == '\n' || c == '\r') {
      if (buf.length()) { handleCommand(buf, s); buf = ""; }
    } else if (buf.length() < 200) {
      buf += c;
    }
  }
}

// ---------------- HTTP（WiFi 连上才有） ----------------
void sendStateHttp() { server.send(200, "application/json", stateJson()); }

void handleRgbHttp() {
  if (!server.hasArg("plain")) { server.send(400, "application/json", "{\"err\":\"no body\"}"); return; }
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server.arg("plain"))) { server.send(400, "application/json", "{\"err\":\"bad json\"}"); return; }
  uint8_t r = doc["r"] | tgtR, g = doc["g"] | tgtG, b = doc["b"] | tgtB;
  uint8_t bri = doc["bri"] | tgtBri;
  bool on = doc["on"] | true;
  applyTarget(r, g, b, bri, on);
  sendStateHttp();
}

void handleWifiHttp() {
  if (!server.hasArg("plain")) { server.send(400, "application/json", "{\"err\":\"no body\"}"); return; }
  StaticJsonDocument<256> doc;
  if (deserializeJson(doc, server.arg("plain"))) { server.send(400, "application/json", "{\"err\":\"bad json\"}"); return; }
  wifiSsid = (const char*)(doc["ssid"] | "");
  wifiPass = (const char*)(doc["pass"] | "");
  prefs.putString("ssid", wifiSsid);
  prefs.putString("pass", wifiPass);
  server.send(200, "application/json", "{\"ok\":true,\"reboot\":true}");
  delay(300);
  ESP.restart();
}

void setupHttp() {
  server.on("/", []() {
    server.send(200, "text/html",
      "<html><head><meta charset='utf-8'><title>PetLED</title></head><body><h2>PetLED</h2>"
      "<p>串口: RGB r g b bri / OFF / STATE / PING</p><p><a href='/state'>/state</a></p></body></html>");
  });
  server.on("/state", sendStateHttp);
  server.on("/ping", []() { server.send(200, "text/plain", "PONG"); });
  server.on("/rgb", HTTP_POST, handleRgbHttp);
  server.on("/wifi", HTTP_POST, handleWifiHttp);
  server.begin();
  httpStarted = true;
}

// ---------------- WiFi（可选） ----------------
void connectWifiOptional() {
  if (wifiSsid.length() == 0) {
    Serial.println("[wifi] 未配置，纯串口模式");
    return;
  }
  WiFi.mode(WIFI_STA);
  WiFi.setHostname("petled");
  WiFi.begin(wifiSsid.c_str(), wifiPass.c_str());
  for (int i = 0; i < 100; i++) {       // 10 秒
    if (WiFi.status() == WL_CONNECTED) {
      Serial.printf("[wifi] %s\n", WiFi.localIP().toString().c_str());
      return;
    }
    delay(100);
  }
  Serial.println("[wifi] 连不上，继续串口模式");
}

void setup() {
  Serial.begin(SERIAL_BAUD);          // USB CDC（原生 USB 口）
  Serial0.begin(SERIAL_BAUD);         // UART0（COM 口 / CH343 桥）
  delay(150);

  prefs.begin("petled", false);
  ledPin   = prefs.getInt("pin", DEFAULT_LED_PIN);
  ledCount = prefs.getInt("count", DEFAULT_LED_COUNT);
  wifiSsid = prefs.getString("ssid", "");
  wifiPass = prefs.getString("pass", "");

  // FastLED：RMT 缓冲走堆，不会像 Adafruit_NeoPixel 那样把 27KB 放栈上
  FastLED.addLeds<WS2812B, DEFAULT_LED_PIN, GRB>(leds, ledCount);
  FastLED.setBrightness(255);
  FastLED.clear(true);

  Serial.printf("PETLED %s pin=%d count=%d\n", FW_VERSION, ledPin, ledCount);
  Serial0.printf("PETLED %s pin=%d count=%d\n", FW_VERSION, ledPin, ledCount);

  connectWifiOptional();
  if (WiFi.status() == WL_CONNECTED) {
    if (MDNS.begin("petled")) MDNS.addService("http", "tcp", 80);
    ArduinoOTA.setHostname("petled");
    ArduinoOTA.begin();
    setupHttp();
  }
}

void loop() {
  pollSerial(Serial, lineBufUsb);
  pollSerial(Serial0, lineBufUart);
  if (httpStarted) {
    server.handleClient();
    if (WiFi.status() == WL_CONNECTED) ArduinoOTA.handle();
  }
  render();
}
