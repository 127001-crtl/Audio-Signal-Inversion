# FxLMS Active Noise Control Practice Project

## 1. Project overview

This project is a hands-on implementation and study of the **Filtered-x Least Mean Squares (FxLMS)** algorithm for adaptive active noise control (ANC). The goal is to cancel unwanted acoustic noise by producing a secondary signal that is equal in amplitude and opposite in phase at a target location, called the **silent zone** or **error microphone** position.

The project demonstrates the complete signal-processing loop:

1. Capture or generate a reference signal correlated with the disturbance.
2. Filter that reference through a model of the secondary acoustic path.
3. Adapt the control filter using a least-mean-squares update rule.
4. Produce an antinoise signal through a secondary loudspeaker.
5. Measure the residual error with a microphone.
6. Repeat continuously as the noise or acoustic environment changes.

## 2. Learning objectives

By completing this project, a student or engineer can learn:

- How adaptive filters differ from fixed digital filters.
- Why FxLMS is needed in ANC instead of ordinary LMS.
- How to model and estimate a loudspeaker-to-microphone secondary path.
- How step size, filter length, and reference delay affect convergence.
- How to distinguish convergence, tracking, and steady-state noise-floor behavior.
- How to evaluate cancellation in the time and frequency domains.
- How to account for real-world effects such as delay, nonlinearity, noise, and feedback.

## 3. What makes active noise control different?

Passive noise control uses materials such as absorbers or barriers to attenuate sound. ANC instead uses destructive interference: a secondary source creates sound pressure that is approximately the negative of the unwanted sound at the error location.

ANC works especially well for predictable, low-frequency noise. Passive methods can be expensive or ineffective for long-wavelength sounds, while adaptive ANC can track periodic or slowly changing disturbances.

FxLMS is only effective while the reference signal is correlated with the primary noise and the control system can respond before the disturbance reaches the error location.

## 4. Physical system

A typical single-channel duct or bench setup contains:

- A primary noise source, such as a loudspeaker, fan, or prerecorded waveform.
- A reference microphone positioned near the noise source.
- A secondary loudspeaker that emits the cancellation signal.
- An error microphone positioned in the target quiet area.
- A controller, digital signal processor, or computer with an audio interface.
- Amplifiers and anti-aliasing or reconstruction filters.

The system can be represented in blocks:

```text
Reference x[n]
      |
      v
Adaptive control filter W(z)
      |
      v
Control output y[n] ----> Secondary loudspeaker
      |                           |
      |<--- secondary path S(z)  |
      v                           v
           Combined at error point
      |
      v
Error microphone d[n] - e[n]
      |
      v
Residual error e[n]
```

Here:

- `d[n]` is the unwanted disturbance at the error microphone.
- `y[n]` is the output of the adaptive control filter.
- `S(z)` is the secondary acoustic path from the loudspeaker output to the error microphone.
- `e[n] = d[n] - y_s[n]` is the residual error.
- `y_s[n]` is the secondary loudspeaker contribution after passing through `S(z)`.

## 5. Why the filtered-x structure is required

Ordinary LMS assumes that the input to the cost function is the same signal that reaches the filter coefficient update. In ANC, the loudspeaker output is shaped by the secondary path before it appears at the error microphone.

Therefore, the LMS adaptation must use a filtered copy of the reference signal:

```text
x'[n] = reference[n] * estimated secondary path S_hat(z)
```

If the secondary path is significant, it introduces magnitude and phase changes. Omitting this filter can make coefficient adaptation unstable or make it converge to the wrong filter.

The filtered-x input is used only for adaptation. The control filter itself processes the original reference signal to generate the loudspeaker output.

## 6. FxLMS equations

Let:

- `w[n]` be the coefficient vector of the adaptive control FIR filter.
- `x[n]` be the current reference sample.
- `x_f[n]` be the filtered reference vector.
- `L` be the number of control filter coefficients.
- `mu` be the LMS step size.
- `e[n]` be the residual error microphone signal.

The reference and filtered-reference vectors are:

```text
x[n] = [x[n], x[n-1], ..., x[n-L+1]]^T
x_f[n] = [x'[n], x'[n-1], ..., x'[n-L+1]]^T
```

The control output is:

```text
y[n] = w[n]^T x[n]
```

The coefficient update is:

```text
w[n+1] = w[n] + mu * e[n] * x_f[n]
```

In practice, a normalized or leaky variant may be used:

```text
mu[n] = mu / (x_f^T x_f + epsilon)
w[n+1] = (1 - mu * gamma) * w[n] + mu[n] * e[n] * x_f[n]
```

The leakage factor `gamma` limits coefficient growth and can improve robustness at the cost of reduced low-frequency adaptation.

## 7. Secondary-path identification

Before normal operation, the project should estimate `S(z)`, the impulse response from the control loudspeaker to the error microphone. This is often called **offline secondary-path modeling**.

A practical procedure is:

1. Disable or hold the control filter output.
2. Send broadband excitation through the secondary loudspeaker.
3. Record the error microphone response.
4. Estimate an FIR secondary-path model with least mean squares or system identification.
5. Copy the estimated coefficients into the filtered-x filter.
6. Optionally verify and update the model during operation.

Common excitation signals include:

- White noise.
- Maximum-length sequences.
- Swept sine signals.
- Pseudorandom binary sequences.

A useful model length is selected so that the impulse response captures the dominant loudspeaker, amplifier, digital delay, acoustic propagation, and microphone delay. In a real-time system, a model that is too short omits the tail of the response; a model that is too long adds computation and possible noise.

## 8. Offline versus online implementation

### Offline secondary-path model

- Simpler and more predictable.
- Suitable for a fixed installation.
- Requires a quiet identification period.
- Performance may deteriorate if the acoustic path changes.

### Online secondary-path modeling

- Estimates `S(z)` while ANC is active.
- Requires additional excitation or a separate auxiliary LMS system.
- More robust to slow environmental changes.
- More complex to implement and tune.

This practice project can start with offline identification and later add online adaptation as an extension.

## 9. Recommended project structure

```text
README.md
/src
  fx_lms.py
  secondary_path.py
  dsp_utils.py
  main.py
/tests
  test_filter.py
  test_convergence.py
/examples
  synthetic_demo.py
/data
  reference.wav
  error.wav
  secondary_path.wav
/plots
  coefficient_history.png
  error_spectrum.png
  convergence.png
```

This structure is not mandatory, but it separates signal generation, system identification, simulation, and visualization.

## 10. Example implementation outline

```python
import numpy as np

class FxLMS:
    def __init__(self, num_coeffs, secondary_path, step_size=1e-4):
        self.w = np.zeros(num_coeffs)
        self.mu = step_size

        self.secondary_path = np.asarray(secondary_path)
        self.reference_buffer = np.zeros(num_coeffs)
        self.filtered_buffer = np.zeros(num_coeffs)

        self.secondary_path_buffer = np.zeros(len(self.secondary_path))

    def fir(self, x, buffer):
        output = np.dot(buffer, x)
        return output

    def process(self, reference, disturbance):
        # Push the reference sample into the control filter buffer.
        self.reference_buffer = np.roll(self.reference_buffer, 1)
        self.reference_buffer[0] = reference

        control_output = np.dot(self.w, self.reference_buffer)

        # Feed the control output through the estimated secondary path.
        self.secondary_path_buffer = np.roll(
            self.secondary_path_buffer, 1
        )
        self.secondary_path_buffer[0] = control_output
        secondary_output = np.dot(
            self.secondary_path, self.secondary_path_buffer[:len(self.secondary_path)]
        )

        residual = disturbance - secondary_output

        # Filter the reference with the estimated secondary path.
        self.filtered_buffer = np.roll(self.filtered_buffer, 1)
        self.filtered_buffer[0] = reference

        filtered_reference = np.convolve(
            self.secondary_path,
            np.asarray(self.filtered_buffer)[::-1]
        )[0]

        # Update in-place for an LMS-style control filter.
        filtered_state = np.zeros_like(self.reference_buffer)
        sample = reference

        for i in range(len(self.reference_buffer)):
            if i == 0:
                state_sample = sample
            else:
                state_sample = 0.0

        # An implementation should maintain a complete filtered-reference
        # history for exact FxLMS updates. This outline focuses on the basic flow.
        self.w += self.mu * residual * self.reference_buffer

        return residual, control_output
```

The pseudo outline above is pedagogical. A complete implementation should maintain a separate history of filtered reference samples and update the coefficient vector directly from that vector.

A compact NumPy version of the update is:

```python
w = np.zeros(control_length)
x_control = np.zeros(control_length)
x_filtered = np.zeros(control_length)
secondary_path = secondary_path_estimate
mu = 1e-4

for reference, disturbance in audio_stream:
    x_control = np.roll(x_control, 1)
    x_control[0] = reference

    control_output = np.dot(w, x_control)

    # In a real system, this is measured at the error microphone.
    canceled_output = secondary_convolution(control_output)
    error = disturbance - canceled_output

    # Filter reference history using the secondary-path estimate.
    x_filtered = np.roll(x_filtered, 1)
    x_filtered[0] = reference

    x_filtered_signal = secondary_path_filter(
        x_filtered,
        secondary_path
    )

    w += mu * error * x_filtered_signal
```

For software that computes in blocks, a faster implementation can use FFT convolution and vectorized update accumulation.

## 11. Synthetic simulation

A synthetic test is the fastest way to validate the algorithm before using hardware.

```python
import numpy as np

rng = np.random.default_rng(42)
sample_rate = 8000
seconds = 4
n = np.arange(sample_rate * seconds)

# Generate a sinusoidal disturbance.
reference = np.sin(2 * np.pi * 100 * n / sample_rate)
primary_noise = 0.8 * np.sin(
    2 * np.pi * 100 * n / sample_rate + 0.4
)

# Define a simple secondary path.
secondary_path = np.array([0.0, 0.0, 0.5, 0.8, 0.2])

# Run the FxLMS loop in the separate project implementation.
```

The synthetic environment should include:

- A known primary path for generating the disturbance.
- A known secondary path for applying control output.
- Optional measurement noise at the error microphone.
- One or more single-tone signals.
- Narrowband and broadband noise experiments.
- A deterministic random seed for repeatable tests.

## 12. DSP and timing considerations

### Secondary-path delay

Delay changes the phase of the filtered reference. A typical system naturally has several sample periods of latency. The secondary-path estimate must include this delay. An incorrect or missing delay estimate can prevent convergence.

### Primary-to-reference delay

The reference signal must arrive early enough for the control algorithm to generate the antinoise signal. The available adaptation margin is often called the **causality constraint**.

### Filter length

A short filter converges quickly but may not model the required acoustic transfer. A long filter can represent complex paths but increases:

- Computational load.
- Memory usage.
- Adaptation noise.
- Sensitivity to a poor step size.

### Sample rate

A high sample rate increases delay in samples and computational cost. A lower sample rate can reduce cost but may limit the frequency range of cancellation.

### Buffer alignment

The following signals must remain sample-aligned:

- Reference input.
- Control filter output.
- Secondary-path output.
- Error microphone input.
- Filtered-reference history.

Channel latency or buffer misalignment is a common source of failure.

## 13. Tuning FxLMS

### Step size

The step size controls adaptation rate.

- Too small: slow convergence.
- Too large: unstable or divergent coefficients.
- Moderate: a compromise between tracking and steady-state error.

Start with a low normalized step size and increase it gradually.

### Filter length

Use enough coefficients to model the likely echo or acoustic delay. In a duct, 32–128 coefficients may be adequate. In a real room, 256 or more coefficients may be needed depending on the sample rate and reverberation.

### Leakage

Leakage prevents coefficient drift when the reference signal is weak or disconnected from the disturbance. It can improve stability but slightly limits perfect cancellation.

### Normalization

Normalized LMS reduces sensitivity to changing reference power:

```text
mu_n = mu / (||x_f||^2 + epsilon)
```

This is useful for varying audio levels and broadband signals.

## 14. Convergence behavior

A single-frequency sine tone is the easiest convergence test. In the ideal case:

- The error amplitude decreases rapidly.
- The control output becomes approximately phase-inverted relative to the disturbance.
- The spectral peak at the target frequency is reduced.
- The coefficients settle near a stable value.

For broadband noise:

- Convergence is slower.
- Residual energy may remain in frequencies with weak reference correlation.
- The filter must represent multiple phase relationships.

A useful convergence metric is:

```text
AveragedErrorPower[n] = (1 - alpha) * AveragedErrorPower[n-1]
                       + alpha * error[n]^2
```

Track both instantaneous error and smoothed error power.

## 15. Evaluation metrics

### Time-domain metric

Compare the mean-square error with and without control:

```text
MSE = mean(error[n]^2)
attenuation_dB = 10 * log10(MSE_off / MSE_on)
```

### Frequency-domain metric

Compute FFT or power spectral density before and during cancellation:

```text
attenuation(f) = 10 * log10(P_off(f) / P_on(f))
```

A positive value means less energy remains at frequency `f`.

### Coefficient norm

```text
||w[n]||^2
```

This indicates whether the control filter is settling or drifting.

### Secondary-path model error

Compare measured secondary-path response with its estimated impulse response:

```text
model_error = ||s_measured - s_estimated|| / ||s_measured||
```

### Spatial transfer

Use one or more additional microphones to check whether cancellation at the error microphone creates extra noise elsewhere. ANC can reduce a field locally and increase sound pressure outside the controlled area.

## 16. Diagnostic plots

The README or report should include plots for:

1. Reference waveform.
2. Disturbance waveform.
3. Residual error waveform.
4. ANC-off versus ANC-on power spectral density.
5. Instantaneous and smoothed error power.
6. Secondary-path impulse response.
7. Coefficient values over time.
8. Coefficient norm.
9. Step-size behavior.
10. Spatial response, if multiple microphones are available.

## 17. Potential failure modes

### Secondary-path mismatch

Symptoms include slow convergence, instability, or poor single-tone cancellation. Re-identify the secondary path and verify model delay.

### Reference microphone noise

Uncorrelated noise in the reference corrupts the filtered-reference state and can raise the steady-state error. Improve the sensor position or add reference filtering.

### Acoustic feedback

For a headphone or loudspeaker system, the secondary loudspeaker output can reach the reference microphone and create a feedback loop. FxLMS may become unstable unless feedback compensation is added.

### Nonlinear components

Speaker distortion and amplifier saturation violate the linear secondary-path assumption. Reduce gain, add a linearization stage, or use a nonlinear ANC method.

### Saturation

Large control outputs clip the amplifier or DAC. Clip or scale the output and reduce step size.

### Wrong sign

An inverted secondary-path model or acoustic polarity can produce positive feedback. Verify the sign by a controlled identification experiment.

### Wrong sample alignment

Delayed buffers or mismatched channel clocks produce phase errors. Log timestamps and inspect cross-correlation between measured and modeled paths.

## 18. Hardware validation procedure

1. Configure an audio interface for the reference and error microphones and secondary loudspeaker.
2. Set the same sample rate on every channel.
3. Verify polarity and avoid clipping.
4. Generate a controlled sine tone or broadband test signal.
5. Measure the primary disturbance with the ANC control output disabled.
6. Play an identification signal through the secondary loudspeaker.
7. Estimate and save the secondary-path impulse response.
8. Add the model to the FxLMS implementation.
9. Enable cancellation with a conservative step size.
10. Monitor the error microphone and coefficient norm.
11. Gradually increase adaptation gain if the system remains stable.
12. Repeat for a changed noise frequency or environment.

Always include an immediate software or hardware mute for safety and for preventing runaway output.

## 19. Experiments

### Experiment A: 100 Hz sine tone

- Reference: 100 Hz sine.
- Disturbance: 100 Hz sine with a fixed phase delay.
- Secondary path: measured or simulated.
- Observe convergence and cancellation depth.

### Experiment B: multiple tones

- Reference: sum of 100, 200, and 350 Hz tones.
- Use a filter long enough to represent each phase relationship.
- Plot spectral attenuation and residual spectrum.

### Experiment C: broadband noise

- Reference: white or colored noise.
- Use normalized FxLMS.
- Compare short and long control filters.

### Experiment D: secondary-path delay mismatch

- Introduce deliberate delay between the true path and the model.
- Observe when adaptation fails and how much delay mismatch can be tolerated.

### Experiment E: changing disturbance

- Sweep or switch tone frequency during adaptation.
- Measure tracking speed under several step sizes.

### Experiment F: changing acoustic path

- Move the loudspeaker or microphone and re-run.
- Compare fixed offline identification with periodic re-identification.

## 20. Extensions

After a basic implementation is stable, consider:

- Multichannel FxLMS with several loudspeakers and microphones.
- Frequency-domain FxLMS for lower computational cost.
- Subband ANC for broadband noise.
- Recursive or normalized FxLMS.
- Online secondary-path modeling.
- Feedback ANC for speaker or headphone enclosures.
- Adaptive gain control and coefficient clipping.
- Virtual sensing, so cancellation is achieved in a location not covered by a microphone.
- Moving-window or block processing.
- Machine-learning comparison baselines.
- Fixed-point or embedded implementation on a DSP or microcontroller.

## 21. Safety and validation

- Keep playback levels low during development.
- Protect hearing and hearing safety by limiting loudspeaker output.
- Avoid high-gain feedback when a microphone is near a loudspeaker.
- Limit output amplitude independently of the adaptive algorithm.
- Watch for filter divergence and add a coefficient watchdog.
- Verify that all cancellation experiments operate only in a safe test enclosure.

## 22. Practical acceptance criteria

A basic project is successful when:

- The implementation produces stable coefficients for a known synthetic primary and secondary path.
- A fixed 100 Hz tone shows measurable attenuation at the error position.
- The coefficient and error plots converge predictably.
- The secondary-path model is identified and stored.
- A single run reproduces the same result under a fixed random seed.
- The system has clear mute, reset, and gain controls.
- Results are reported with sample rate, filter length, step size, model length, and test duration.

## 23. Suggested report format

A final project report should contain:

1. Problem statement and ANC objective.
2. System block diagram.
3. FxLMS derivation.
4. Secondary-path identification method.
5. Implementation details and parameters.
6. Synthetic and hardware experiments.
7. ANC-off and ANC-on spectra.
8. Error convergence curves.
9. Discussion of failures and tuning decisions.
10. Limitations and future work.

## 24. Key equations summary

### Control output

```text
 y[n] = w[n]^T x[n]
```

### Filtered reference

```text
 x_f[n] = S_hat(z) x[n]
```

### Residual error

```text
 e[n] = d[n] - y[n] * S(z)
```

### FxLMS coefficient update

```text
 w[n+1] = w[n] + mu * e[n] * x_f[n]
```

### Normalized update

```text
 mu[n] = mu / (x_f[n]^T x_f[n] + epsilon)
 w[n+1] = w[n] + mu[n] * e[n] * x_f[n]
```

## 25. Common beginner checklist

- [ ] Reference signal is correlated with the disturbance.
- [ ] Error microphone is connected to the correct channel.
- [ ] Sample rate and channel ordering are documented.
- [ ] Secondary-path model is estimated before cancellation.
- [ ] Control and filtered-reference buffers are correctly aligned.
- [ ] Step size is small enough for stable initial testing.
- [ ] Output is limited and muted during debugging.
- [ ] Convergence plots use comparable time windows.
- [ ] ANC-off and ANC-on measurements use the same noise conditions.
- [ ] Hardware results include secondary-path identification error.
- [ ] Extra microphones are used to check spatial effects.
