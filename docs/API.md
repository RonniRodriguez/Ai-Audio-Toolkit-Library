# Audio AI Toolkit - API Documentation

## Overview

The Audio AI Toolkit provides a high-level C++ API for AI-powered audio processing.

## Quick Start

```cpp
#include <AudioAI/AudioAIToolkit.h>

using namespace AudioAI;

int main() {
    // Initialize noise suppressor
    NoiseSuppressor denoiser;
    denoiser.loadModel("models/noise_suppressor.onnx");
    
    // Process audio
    AudioBuffer input(1, 1024);
    AudioBuffer output(1, 1024);
    
    denoiser.process(input, output);
    
    return 0;
}
```

## Modules

### Processors

- **NoiseSuppressor** - AI-powered noise reduction
- **VoiceTransformer** - Voice style transformation
- **AutoEQ** - Automatic EQ adjustment
- **Separator** - Music stem separation
- **BeatDetector** - Beat and BPM detection
- **KeyDetector** - Musical key detection
- **AudioClassifier** - Audio classification

### DSP

- **FFT/RFFT** - Fast Fourier Transform
- **STFT** - Short-Time Fourier Transform
- **MelSpectrogram** - Mel-frequency spectrogram
- **Biquad/FIR/IIR** - Digital filters
- **Resampler** - Sample rate conversion

### Utilities

- **AudioBuffer** - Audio data container
- **RingBuffer** - Lock-free circular buffer
- **WindowFunctions** - Window functions (Hann, Hamming, etc.)
- **ThreadPool** - Parallel processing

## Building

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

## Examples

See the `examples/` directory for usage examples.



