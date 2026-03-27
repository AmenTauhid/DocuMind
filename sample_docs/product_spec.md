# SmartWidget Pro — Product Requirements Document

**Document Version:** 2.3
**Author:** Marcus Rivera, VP of Product
**Date:** August 28, 2024
**Target Launch:** Q2 2025 (June 15, 2025)
**Status:** In Development

---

## 1. Product Overview

SmartWidget Pro is a next-generation IoT device designed for industrial monitoring and predictive maintenance. It combines edge computing capabilities with advanced sensor fusion to detect equipment anomalies before they cause downtime. The product targets manufacturing facilities with 50+ connected machines.

## 2. Technical Specifications

| Specification | Value |
|---|---|
| Dimensions | 120mm x 80mm x 35mm |
| Weight | 185g |
| Operating Temperature | -20°C to 70°C |
| Battery Life | 18 months (standard mode), 8 months (continuous monitoring) |
| Connectivity | Wi-Fi 6, Bluetooth 5.3, LoRaWAN, Ethernet (via dock) |
| Processor | ARM Cortex-M7 @ 480MHz |
| Memory | 2MB Flash, 1MB SRAM |
| Sensors | Accelerometer, temperature, humidity, vibration, acoustic |

## 3. Key Features

### 3.1 Predictive Maintenance Engine
The on-device ML model (TinyML) analyzes vibration and acoustic patterns in real-time to predict bearing failures, motor degradation, and belt wear. Expected prediction accuracy: **92%** with a **4-hour** advance warning window.

### 3.2 Multi-Protocol Gateway
SmartWidget Pro acts as a gateway, aggregating data from up to **32 legacy sensors** via Modbus RTU and converting to MQTT for cloud transmission. This eliminates the need for separate gateway hardware.

### 3.3 Dashboard & Alerts
A companion web dashboard (included in subscription) provides real-time monitoring, historical trend analysis, and configurable alert thresholds. Mobile push notifications are supported via the SmartWidget mobile app (iOS and Android).

### 3.4 Over-the-Air Updates
Firmware updates are delivered securely via OTA with A/B partition support for rollback safety. Updates are digitally signed and verified before installation.

## 4. Pricing Model

- **Hardware:** $349 per unit (MSRP), volume discounts for orders over 100 units
- **Subscription:** $29/month per device for cloud dashboard, analytics, and support
- **Enterprise Plan:** Custom pricing for deployments over 500 units; includes on-site installation and dedicated support

The projected **gross margin** on hardware is **42%**, with software subscriptions contributing **78% margin**. The company is targeting **$4.2 million** in first-year revenue from SmartWidget Pro, with a total addressable market estimated at **$890 million**.

## 5. Development Timeline

| Milestone | Date | Status |
|---|---|---|
| Prototype v1 Complete | March 2024 | Done |
| Alpha Testing (Internal) | June 2024 | Done |
| Beta Program Launch (50 units) | October 2024 | In Progress |
| FCC/CE Certification | January 2025 | Planned |
| Manufacturing Partner Finalized | February 2025 | Planned |
| Production Run (5,000 units) | April 2025 | Planned |
| Public Launch | June 15, 2025 | Planned |

## 6. Risks & Dependencies

1. **Supply chain risk:** The ARM Cortex-M7 chip has a **14-week lead time**. Alternate supplier (STM32H7) identified but requires firmware port.
2. **Certification delays:** FCC testing is booked for January 2025; any test failure pushes launch by 6-8 weeks.
3. **Beta feedback:** Early beta users report that the **battery life in continuous mode falls short** of the 8-month target. Engineering is investigating a low-power firmware revision targeting **10-month** battery life.
4. **Team capacity:** The firmware team is currently at **85% allocation** due to support commitments on the legacy SmartWidget v1 product. Two additional firmware engineers are being hired with a target start date of November 2024.

## 7. Competitive Landscape

The primary competitors are:
- **SenseCore X1** (SenseTech Inc.) — $299 MSRP, limited to Wi-Fi only, no edge ML
- **IndustrialGuard Pro** (Monitech) — $499 MSRP, stronger sensor suite but requires dedicated gateway ($1,200)
- **PredictIQ Node** (Acme Automation) — $379 MSRP, similar feature set but 12-month battery life

SmartWidget Pro's competitive advantage is the combined edge ML + gateway functionality at a mid-range price point.

---

*Confidential — Nexus Dynamics Internal Use Only*
