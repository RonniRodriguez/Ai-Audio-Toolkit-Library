# Audio AI Toolkit

A C++ library for real-time audio processing with neural networks.

---

## What is this?

So basically I built this library because I was tired of audio plugins that either sound bad or cost way too much money. This toolkit lets you add AI-powered audio features to your apps without needing a PhD in machine learning. Everything runs locally on your machine - no cloud APIs, no subscriptions, no weird latency from sending audio over the internet.

The whole thing is written in C++ so its fast enough for real-time use. All the AI models are ONNX format so they work on basically any platform.

---

## Features

### Noise Suppression
Removes background noise from audio in real-time. Works on keyboard typing, AC hum, fans, whatever. Uses a neural network trained on thousands of hours of noisy/clean audio pairs. Way better than traditional noise gates because it actually understands whats noise vs whats speech.

### Speech Enhancement (Dereverberation)
Gets rid of that echoey room sound. Super useful if you're recording in a bedroom or untreated space. The AI learned what reverb looks like in the frequency domain and removes it while keeping your voice natural.

### Source Separation
Splits a mixed song into separate tracks - vocals, drums, bass, and everything else. Based on the same ideas as Demucs but optimized for real-time. Pretty cool for remixing or practicing along to songs without the original stems.

### Audio Fingerprinting
Creates a unique "fingerprint" from any audio clip. You can use this to identify songs, find duplicates, or match audio even if its been compressed or slightly modified. The embeddings are only 128 dimensions so they're fast to compare.

### Emotion Recognition
Figures out the emotion in speech - happy, sad, angry, fearful, disgusted, surprised, calm, or neutral. Trained on acted emotional speech. Could be useful for games, accessibility features, or analyzing recordings.

### Voice Activity Detection
Detects when someone is actually talking vs silence or background noise. Sounds simple but its actually really useful for things like automatic transcription, noise reduction that only activates during pauses, or cutting dead air from podcasts.

### Audio Super-Resolution
Upscales low quality audio to sound better. Takes audio thats been compressed or recorded at low sample rates and fills in the missing high frequencies. Not magic but definitely helps with old recordings or heavily compressed files.

### Music Genre Classification
Classifies music into genres - blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock. Uses mel spectrograms and a CNN. Accuracy is pretty good on clean recordings.

### Voice Transformation
Changes voice characteristics in real-time. Pitch shifting, formant shifting, robot voice, whisper effect, etc. This one is mostly DSP-based rather than AI but still useful.

### Beat and Key Detection
Finds the BPM and musical key of songs. Uses a mix of DSP algorithms and neural networks. Helpful for DJs or anyone doing music analysis.

---

## Why use this instead of [other library]?

- **Actually real-time**: Most "AI audio" stuff is batch processing only. This runs fast enough for live audio.
- **No cloud dependency**: Everything runs locally. Your audio never leaves your machine.
- **Small models**: The ONNX files are a few MB each, not gigabytes.
- **Easy integration**: Just link the library and call a few functions. No python runtime needed in production.
- **Cross-platform**: Works on Windows, Mac, and Linux. ARM and x86.

---

## Quick Start

```bash
git clone https://github.com/yourusername/AudioAIToolkit.git
cd AudioAIToolkit
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release
```

### Basic Example

```cpp
#include <AudioAI/AudioAIToolkit.h>

int main() {
    AudioAI::initialize();
    
    // noise suppression
    AudioAI::NoiseSuppressor suppressor;
    suppressor.initialize(48000.0f, 512);
    suppressor.setMode(AudioAI::NoiseSuppressionMode::Normal);
    
    // in your audio callback
    suppressor.processBuffer(inputBuffer, outputBuffer, bufferSize);
    
    AudioAI::shutdown();
    return 0;
}
```

### CMake

```cmake
find_package(AudioAIToolkit REQUIRED)
target_link_libraries(YourProject PRIVATE AudioAI::Toolkit)
```

---

## Project Structure

```
AudioAIToolkit/
├── include/AudioAI/          # headers
│   ├── dsp/                  # fft, filters, spectral stuff
│   ├── ai/                   # model loading, inference
│   └── processors/           # the actual audio processors
├── src/                      # implementation
├── models/                   # pre-trained ONNX models
├── python/training/          # pytorch training scripts
├── examples/                 # example apps
└── tests/                    # unit tests
```

---

## Models Included

| Model | File | Size | What it does |
|-------|------|------|--------------|
| Noise Suppressor | noise_suppressor.onnx | ~5MB | removes background noise |
| Speech Enhancer | speech_enhancer.onnx | ~5MB | removes reverb/echo |
| Source Separator | source_separator.onnx | ~15MB | splits songs into stems |
| Audio Fingerprint | audio_fingerprint.onnx | ~3MB | generates audio embeddings |
| Emotion Recognizer | emotion_recognizer.onnx | ~4MB | classifies speech emotion |
| VAD | vad.onnx | ~2MB | detects speech vs silence |
| Super Resolution | audio_super_resolution.onnx | ~6MB | upscales audio quality |
| Genre Classifier | genre_classifier.onnx | ~4MB | classifies music genre |

---

## Training Your Own Models

If you want to train custom models:

```bash
cd python/training
pip install -r requirements.txt

# example: train noise suppressor
python noise_suppressor_train.py \
    --noisy_dir /path/to/noisy \
    --clean_dir /path/to/clean \
    --epochs 100 \
    --export_onnx
```

The training scripts handle downloading datasets, training, and exporting to ONNX automatically.

---

## Requirements

- C++17 compiler (GCC 8+, Clang 8+, MSVC 2019+)
- CMake 3.16+
- ONNX Runtime 1.14+ (included or auto-downloaded)

Optional:
- Eigen3 for faster math
- CUDA for GPU acceleration

---

## Performance

Tested on a regular laptop (M1 MacBook):

| Feature | Latency | Can run real-time? |
|---------|---------|-------------------|
| Noise Suppression | ~8ms | yes |
| Speech Enhancement | ~10ms | yes |
| Source Separation | ~50ms | yes (with buffering) |
| Emotion Recognition | ~15ms | yes |
| VAD | ~2ms | yes |
| Genre Classification | ~20ms | yes |

All features run comfortably under real-time on modern hardware.

---

## Known Limitations

- Source separation quality isnt as good as the full Demucs model (we use a smaller architecture for speed)
- Emotion recognition was trained on acted speech so it might not generalize perfectly to natural conversation
- Genre classification is trained on western music genres, might not work well for other styles
- Super resolution cant actually recover information that was completely lost, it just makes educated guesses

---

## License

MIT License. Do whatever you want with it.

---

## Contributing

PRs welcome. If you find bugs or have ideas for new features, open an issue.

---

## Contact

Open an issue on GitHub if you have questions.
