# Audio Noise Filtering with LTI Low-Pass Filter

A Python project demonstrating high-frequency noise reduction in audio signals using a discrete-time linear time-invariant low-pass filter. This project showcases the addition of artificial high-frequency noise, filtering with a moving average filter, and analysis in both the time- and frequency-domains. This was done as an extra credit for my course, but I enjoyed making it. 

**[Try it in your browser](https://rjafari44.github.io/projects/software/dsp-audio-filtering.html)**: play the sound, switch between original, noisy, and filtered, and drag the filter length to hear what it does.

![The interactive window, with sliders for filter length, noise, and cutoff](assets/interactive-window.png)

---

## Table of Contents
1. [Introduction](#introduction)
2. [Problem Definition](#problem-definition)
3. [Related Work](#related-work)
4. [Overview of Approach](#overview-of-approach)
5. [Methodology](#methodology)
6. [Parameters](#parameters)
7. [Objectives](#objectives)
8. [Dependencies](#dependencies)
9. [Usage](#usage)
10. [Results](#results)

---

## Introduction
High-frequency noise in audio recordings can reduce clarity and impact human perception, speech recognition, radio astronomy, and other scientific measurements. Learning to filter such noise while preserving signal integrity is very crucial in solving these problems.

This project demonstrates a simple approach for generating, analyzing, and reducing high-frequency noise in audio signals using Python libraries. This project was done on Linux and the audio used for analysis is a short, couple-second recording of me speaking. Audio samples are not included, so please provide your own .wav file, or add `--demo` to use a short built-in tune.

---

## Problem Definition
The system uses a discrete-time LTI low-pass filter applied to an audio signal with high-frequency noise.

Let:

- s[n] = clean audio signal  
- n[n] = high-frequency noise  

The noisy input signal is:

- x[n] = s[n] + n[n]

The filtering system has impulse response:

- h[n] = 1/N, for n = 0, 1, ..., N-1

where ( N ) is the filter length.  

The output signal ( y[n] ) is obtained by convolution:

- y[n] = x[n] * h[n]

There is also a second filter to compare against, a windowed sinc. Its weights follow a sinc curve, faded out at both ends by a Hamming window. It has a sharper edge at a chosen cutoff frequency, but needs more samples to get it.

<br>

![Diagram](assets/system-block-diagram.png)

---

## Related Work
- Linear filters (low-pass, moving-average) are widely used to reduce high-frequency noise while maintaining signal fidelity.
- Python-based implementations allow simulation of noise addition, filtering, and visualization in both time- and frequency-domains.

---

## Overview of Approach
1. Load a clean audio sample.
2. Generate and add artificial high-frequency noise.
3. Apply a discrete-time LTI low-pass filter (moving-average).
4. Compare signals in the time- and frequency-domains.
5. Measure the result, and sweep through filter lengths to find the best one.

---

## Methodology
- **Libraries Used**:
  - `numpy` for numerical operations
  - `matplotlib` for plotting time- and frequency-domain signals
  - `scipy.signal` for signal-processing utilities
  - `soundfile` for reading and writing `.wav` audio files
- **Steps**:
  1. Load audio and convert stereo to mono if needed.
  2. Add Gaussian noise. It is spread evenly over all frequencies, so it stands out most at high frequencies, where the recording itself is quiet.
  3. Save the noisy audio.
  4. Plot time-domain and frequency-domain comparisons of clean vs noisy signals.
  5. Apply the LTI low-pass filter (moving-average, or windowed sinc).
  6. Save filtered audio.
  7. Plot time-domain and frequency-domain comparisons of clean vs filtered signals.
  8. Try every odd filter length from 1 to 101 and plot the signal-to-noise ratio (SNR) of each.

---

## Parameters
- **Filter Length (N)**: Controls the smoothing and high-frequency attenuation.
- **Noise Amplitude**: Determines the intensity of added high-frequency noise.
- **Filter Type**: Moving average or windowed sinc.
- **Cutoff**: Where the windowed sinc starts removing frequencies. The moving average has no separate cutoff, its length decides it.
- **Sample Rate**: Affects time- and frequency-resolution.

---

## Objectives
- Reduce high-frequency noise in audio signals.
- Visualize the effect of filtering in both time- and frequency-domains.
- Test how filter parameters affect noise reduction and signal quality.
- Preserve the integrity of the original audio signal.

---

## Dependencies

Install with pip inside your virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
pip install matplotlib numpy scipy soundfile
```

No specific Python version is required — Python 3.8 or newer works fine. To use the exact versions in `requirements.txt`, you need Python 3.11 or newer.

Playing sound from the interactive window also needs `pip install sounddevice`. Everything else works without it. **Sound warning:** it plays hiss, so start with the volume slider low, especially with headphones. A new volume applies the next time you press Play.

---

## Usage
To try it right away with the built-in tune:
```bash
./run.sh --demo
```

To use your own sound, place it in `samples/clean_audio.wav` and run `./run.sh`, or name the file:
```bash
./run.sh my_recording.wav
```

The plots and the clean, noisy, and filtered audio are saved in the `results` folder.

To open the interactive window instead:
```bash
./run.sh --demo --window
```

Options you can add:
- `--length 9`: filter length N, from 1 to 101. If left out, it's 5, or 51 for the sinc filter.
- `--noise 0.1`: noise amplitude. If left out, it's 0.05.
- `--filter sinc`: use the windowed sinc filter instead of the moving average.
- `--cutoff 4000`: cutoff of the sinc filter in Hz. If left out, it's 5000.

On Windows, turn on the virtual environment with `venv\Scripts\activate`, then use `python audio_filtering.py` in place of `./run.sh`.

To run the tests:
```bash
python3 -m unittest
```

---

## Results

The first four plots are from my own recording, with the moving average, N = 5, and noise amplitude 0.05.

### Time-domain plots:
![Diagram](assets/time-domain-clean-vs-noisy.png)

- The noisy signal has the same overall shape as the clean signal, but there is a large increase in amplitude across the sample.

<br>

![Diagram](assets/time-domain-clean-vs-filtered.png)

- The noisy signal has the same overall shape as the clean signal, compared to the noisy signal, it has a much lower amplitude but still not the same as the clean signal



### Frequency-domain plots:
![Diagram](assets/frequency-domain-clean-vs-noisy.png)

- The original linear plots looked identical so I had to convert it to a logarithmic scale in order to really even see the difference. The Noisy signal has a larger span of magnitudes than the clean signal and it also remains so across higher frequencies.

<br>

![Diagram](assets/frequency-domain-clean-vs-filtered.png)

- The original linear plots looked identical so I had to convert it to a logarithmic scale in order to really even see the difference. The filtered signal seems to match the same span as the clean signal in terms of magnitudes, but it introduces this new phenomena of the moving average filter's zeros. Essentially certain frequencies cancel out, mimicking a sinusoidal wave.

The cancelled frequencies are the ones where a whole number of cycles fits exactly in the filter: multiples of the sample rate divided by N. Here that's 44100 / 5 = 8820 Hz, and 17640 Hz.

### Filter length sweep:
![Diagram](assets/filter-length-sweep.png)

- This one uses the built-in tune. A longer filter removes more noise, but it also removes more of the sound. The SNR climbs to a peak at a short filter length, then falls, and a filter that is too long ends up worse than no filter at all.
