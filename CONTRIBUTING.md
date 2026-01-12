# Contributing to Audio AI Toolkit

First off, thank you for considering contributing to Audio AI Toolkit! It's people like you that make this library better for everyone.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Coding Standards](#coding-standards)
- [Submitting Changes](#submitting-changes)
- [Reporting Bugs](#reporting-bugs)
- [Suggesting Features](#suggesting-features)

## Code of Conduct

This project adheres to a code of conduct. By participating, you are expected to uphold this code. Please be respectful and constructive in all interactions.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/yourusername/AudioAIToolkit.git
   cd AudioAIToolkit
   ```
3. **Add the upstream remote**:
   ```bash
   git remote add upstream https://github.com/original/AudioAIToolkit.git
   ```

## Development Setup

### Prerequisites

- C++17 compatible compiler
- CMake 3.16+
- Python 3.8+ (for training scripts)
- ONNX Runtime 1.14+ (optional, for AI features)

### Building for Development

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug -DAUDIOAI_BUILD_TESTS=ON
cmake --build .

# Run tests
ctest --output-on-failure
```

### Running Benchmarks

```bash
cmake .. -DAUDIOAI_BUILD_BENCHMARKS=ON
cmake --build .
./benchmarks/audio_ai_benchmarks
```

## Coding Standards

### C++ Style Guide

We follow a consistent coding style throughout the project:

1. **Naming Conventions**
   - Classes: `PascalCase` (e.g., `NoiseSuppressor`)
   - Functions/Methods: `camelCase` (e.g., `processBuffer`)
   - Member variables: `m_` prefix (e.g., `m_sampleRate`)
   - Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_BUFFER_SIZE`)
   - Namespaces: `PascalCase` (e.g., `AudioAI`)

2. **Formatting**
   - 4 spaces for indentation (no tabs)
   - Opening braces on same line
   - Maximum line length: 100 characters
   - Use `clang-format` with the provided `.clang-format` file

3. **Documentation**
   - All public APIs must have Doxygen comments
   - Use `@brief`, `@param`, `@return`, `@code` blocks
   - Document thread-safety guarantees

4. **Header Files**
   - Use `#pragma once` or include guards
   - Minimize includes in headers (forward declare when possible)
   - Group includes: standard library, external, internal

### Example Code

```cpp
/**
 * @brief Process an audio buffer
 * 
 * @param input Input audio samples
 * @param output Output audio samples
 * @param numSamples Number of samples to process
 * 
 * @note This function is thread-safe for single producer/consumer
 */
void MyProcessor::processBuffer(const float* input, float* output, size_t numSamples) {
    for (size_t i = 0; i < numSamples; ++i) {
        output[i] = processFrame(input[i]);
    }
}
```

### Performance Guidelines

- **Real-time Safety**: Avoid allocations, locks, and system calls in audio callbacks
- **SIMD**: Use SIMD intrinsics or helper functions when processing buffers
- **Cache Efficiency**: Process data in cache-friendly patterns
- **Branching**: Minimize branches in hot paths

## Submitting Changes

### Pull Request Process

1. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**:
   - Write clean, documented code
   - Add tests for new functionality
   - Update documentation if needed

3. **Test your changes**:
   ```bash
   cd build
   cmake --build .
   ctest --output-on-failure
   ```

4. **Commit with a clear message**:
   ```bash
   git commit -m "Add feature: brief description
   
   - Detailed explanation of changes
   - Why this change was made
   - Any breaking changes"
   ```

5. **Push and create PR**:
   ```bash
   git push origin feature/your-feature-name
   ```
   Then open a Pull Request on GitHub.

### PR Guidelines

- Keep PRs focused and reasonably sized
- Include tests for new features
- Update CHANGELOG.md for notable changes
- Ensure CI passes before requesting review
- Respond to review feedback promptly

### Commit Message Format

```
<type>: <short summary>

<optional body>

<optional footer>
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation only
- `style`: Code style changes (formatting)
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `test`: Adding tests
- `build`: Build system changes

## Reporting Bugs

### Before Submitting

1. Check existing issues to avoid duplicates
2. Try to reproduce with the latest version
3. Gather relevant information

### Bug Report Template

```markdown
**Description**
A clear description of the bug.

**To Reproduce**
1. Step one
2. Step two
3. See error

**Expected Behavior**
What you expected to happen.

**Environment**
- OS: [e.g., Windows 11, macOS 14, Ubuntu 22.04]
- Compiler: [e.g., MSVC 2022, GCC 12, Clang 15]
- Audio AI Toolkit version: [e.g., 0.1.0]
- ONNX Runtime version: [if applicable]

**Additional Context**
Any other relevant information.
```

## Suggesting Features

We love feature suggestions! Please:

1. Check existing issues/discussions first
2. Describe the use case and motivation
3. Provide examples of how it would work

### Feature Request Template

```markdown
**Problem Statement**
What problem does this solve?

**Proposed Solution**
How would this feature work?

**Alternatives Considered**
Other approaches you've thought about.

**Additional Context**
Examples, mockups, or related features.
```

## Areas for Contribution

Looking for ways to contribute? Here are some areas where we'd love help:

### High Priority
- [ ] ARM NEON SIMD optimizations
- [ ] Additional noise suppression models
- [ ] Music separation improvements
- [ ] Real-time beat tracking accuracy

### Medium Priority
- [ ] Additional audio file format support
- [ ] More voice transformation presets
- [ ] GPU acceleration (CUDA/Metal)
- [ ] Wasm/WebAssembly port

### Documentation
- [ ] API documentation improvements
- [ ] Tutorial articles
- [ ] Video demonstrations
- [ ] Translated documentation

### Testing
- [ ] Additional unit tests
- [ ] Integration tests
- [ ] Fuzz testing
- [ ] Performance regression tests

## Questions?

Feel free to:
- Open a Discussion on GitHub
- Ask in the relevant Issue
- Email the maintainers

Thank you for contributing! 🎵



