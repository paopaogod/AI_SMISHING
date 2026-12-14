<h1 align="center">🛡️ SmishingGuard</h1>
<p align="center">
  <b>Thai scam-message (smishing) detector for Android. It runs 100% on-device.</b><br/>
  ตรวจจับข้อความหลอกลวงภาษาไทยบนเครื่อง ไม่ส่งข้อมูลออกไปไหน
</p>

<p align="center">
  <img src="screenshots/alert.png" width="250" />
  <img src="screenshots/home.png" width="250" />
  <img src="screenshots/flagged_messages.png" width="250" />
</p>

---

## What it does

SmishingGuard reads incoming notifications from **every app** (SMS, LINE, Messenger and others). It checks each message for scam signs and alerts you **before you tap the link**.

The whole check runs on the phone. **No message ever leaves the device**: there is no server and no cloud API.

## How it works: 3 detectors

A message is flagged if **any** detector fires. The app also tells you *why*.

| | Detector | What it catches |
|---|---|---|
| 🧠 | **AI Intent Classification** | A fine-tuned Thai language model (WangchanBERTa, quantized ONNX) that reads the message's *intent*: urgency, fear/threats, impersonating an authority, a reward lure, or a request to take action |
| 🔗 | **Pattern Matching** | Red-flag shapes: shortened links (bit.ly…), links that use a raw IP address, requests for an OTP |
| 🔍 | **Semantic Similarity** | Compares the message with a database of known scams, for example "95% similar to a known scam" |

## Results

These results come from a held-out test set of 621 Thai messages that was never used for training or tuning.

| Metric | Score |
|---|---|
| Recall (scams caught) | **94.4%** |
| Accuracy | 87.1% |
| Speed | ~120–150 ms per message (Android emulator) |

## More screenshots

<p align="center">
  <img src="screenshots/dark_mode.png" width="250" />
  <img src="screenshots/app_exclusion.png" width="250" />
</p>

Dark mode is supported. You can also exclude apps you trust from scanning.

## Try it

📦 Download the APK from **[Releases](../../releases)**, then allow notification access when the app asks.

## Known limitations

- False-positive rate is ~32%. The app leans toward warning too often rather than missing a scam.
- On Android 15+, the OS hides notifications that look like OTP codes before any app can read them.
- The APK is large (~386 MB) because two AI models are bundled.

## Tech stack

Kotlin · Jetpack Compose · ONNX Runtime (Android) · Python · PyTorch · Hugging Face Transformers

---

<sub>Source code is private. This repository hosts the project overview and the APK release.</sub>
