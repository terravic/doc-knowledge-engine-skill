# Standard Operating Procedure: Model VP-900 Volumetric Infusion Pump Calibration

Document Code: SOP-VP900-V4
Department: Biomedical Engineering Maintenance Protocol

## Chapter 1: System Overview and Safety Interlocks

### Section 1.1: Intended Calibration Scope
The Model VP-900 Volumetric Infusion Pump utilizes a linear peristaltic finger mechanism driven by a 24 VDC brushless stepper motor. Preventive maintenance calibration must be executed every 12 months by certified biomedical engineering personnel using a digital flow analyzer and inline pressure manometer.

## Chapter 2: Occlusion Pressure and Ultrasonic Sensor Calibration

### Section 2.1: Downstream Occlusion Pressure Calibration
To calibrate the downstream piezoresistive strain-gauge occlusion sensor:
1. Enter Service Mode by holding `[MENU]` + `[SILENCE]` while powering on the VP-900 unit, then enter Service Access Code `7742`.
2. Prime a test administration set with sterile 0.9% sodium chloride calibration solution at `125 mL/hr`.
3. Close the downstream precision stopcock at `0.0 psi` baseline and zero the ADC register (`REG_OCC_ZERO = 0x04A0`).
4. Verify that the High Occlusion Alarm triggers at `11.5 psi` (`+/- 0.5 psi`, equivalent to `595 mmHg`).
5. Verify that the Low Occlusion Alarm triggers at `5.2 psi` (`+/- 0.4 psi`, equivalent to `269 mmHg`).
6. If downstream line pressure exceeds `14.0 psi`, the Emergency Bolus Relief Clutch automatically reverses the stepper motor by `18 steps` to evacuate line pressure. See Section 3.1 on page 1 for post-alarm KVO behavior.

### Section 2.2: Ultrasonic Air-in-Line (AIL) Detector Thresholds
The dual-channel 2.2 MHz ultrasonic transducer assembly monitors micro-bubbles and single air boluses across the administration tubing channel:

| Parameter Name | Register ID | Nominal Threshold | Tolerance | Alarm Response Action |
|---|---|---|---|---|
| Single Bubble Limit | `AIL_SINGLE_UL` | `50 uL` | `+/- 5 uL` | Immediate Pump Halt + Red Visual Alarm |
| Cumulative 15-Min Air | `AIL_CUMUL_UL` | `150 uL` | `+/- 10 uL` | Immediate Pump Halt + Audio Tone 85 dBA |
| Ultrasonic Drive Freq | `AIL_OSC_MHZ` | `2.20 MHz` | `+/- 0.05 MHz` | Fault Code `E-409` if transducer open |

## Chapter 3: Keep Vein Open (KVO) and Battery Failover

### Section 3.1: KVO (Keep Vein Open) Rate Transition Rules
When the programmed primary Volume To Be Infused (`VTBI`) reaches `0.0 mL`, the Model VP-900 automatically transitions to Keep Vein Open (`KVO`) delivery mode:
* For primary infusion rates greater than or equal to `10.0 mL/hr`, the KVO rate defaults to `3.0 mL/hr`.
* For primary infusion rates below `10.0 mL/hr`, the KVO rate equals `1.0 mL/hr` or the programmed primary rate, whichever is lower.
* Internal lithium-iron-phosphate (`LiFePO4`) backup battery (`12.8 VDC, 4400 mAh`) sustains continuous pumping at `25 mL/hr` for `9.5 hours` following AC mains disconnection.
