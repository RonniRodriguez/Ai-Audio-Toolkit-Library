#!/usr/bin/env python3
"""
ONNX Model Export Utilities

Export trained PyTorch models to ONNX format for C++ inference.
Includes quantization and optimization for real-time audio processing.

Usage:
    python export_onnx.py --model noise_suppressor.pt --output noise_suppressor.onnx
"""

import argparse
import torch
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import numpy as np
from pathlib import Path


def export_model(model, output_path, input_shape, dynamic_axes=None):
    """
    Export a PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model (nn.Module)
        output_path: Output ONNX file path
        input_shape: Tuple of input dimensions
        dynamic_axes: Dict mapping input/output names to dynamic dimensions
    """
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(*input_shape)
    
    # Default dynamic axes for audio (batch and time)
    if dynamic_axes is None:
        dynamic_axes = {
            'input': {0: 'batch', 2: 'time'},
            'output': {0: 'batch', 2: 'time'}
        }
    
    # Export
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True
    )
    
    print(f"Exported to {output_path}")
    
    # Verify
    verify_onnx_model(output_path, input_shape)


def verify_onnx_model(model_path, input_shape):
    """Verify ONNX model loads and runs correctly."""
    # Load and check
    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    print("ONNX model validation passed!")
    
    # Test inference
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    output = session.run([output_name], {input_name: dummy_input})[0]
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Benchmark
    import time
    num_runs = 100
    
    start = time.perf_counter()
    for _ in range(num_runs):
        session.run([output_name], {input_name: dummy_input})
    elapsed = (time.perf_counter() - start) * 1000 / num_runs
    
    print(f"Average inference time: {elapsed:.2f} ms")


def quantize_model(input_path, output_path, quantization_type='int8'):
    """
    Quantize ONNX model for faster inference.
    
    Args:
        input_path: Path to input ONNX model
        output_path: Path to output quantized model
        quantization_type: 'int8' or 'uint8'
    """
    weight_type = QuantType.QInt8 if quantization_type == 'int8' else QuantType.QUInt8
    
    quantize_dynamic(
        input_path,
        output_path,
        weight_type=weight_type
    )
    
    # Compare sizes
    input_size = Path(input_path).stat().st_size / 1024
    output_size = Path(output_path).stat().st_size / 1024
    
    print(f"Original size: {input_size:.1f} KB")
    print(f"Quantized size: {output_size:.1f} KB")
    print(f"Compression ratio: {input_size/output_size:.1f}x")


def optimize_for_inference(model_path, output_path):
    """Apply ONNX Runtime graph optimizations."""
    import onnxruntime as ort
    
    # Create optimized session
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.optimized_model_filepath = output_path
    
    # This triggers optimization and saves the model
    _ = ort.InferenceSession(model_path, sess_options)
    
    print(f"Optimized model saved to {output_path}")


def benchmark_model(model_path, input_shape, num_runs=1000):
    """Benchmark ONNX model inference speed."""
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        session.run([output_name], {input_name: dummy_input})
    
    # Benchmark
    import time
    
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        session.run([output_name], {input_name: dummy_input})
        times.append((time.perf_counter() - start) * 1000)
    
    times = np.array(times)
    
    print(f"\nBenchmark Results ({num_runs} runs):")
    print(f"  Mean: {np.mean(times):.3f} ms")
    print(f"  Std:  {np.std(times):.3f} ms")
    print(f"  Min:  {np.min(times):.3f} ms")
    print(f"  Max:  {np.max(times):.3f} ms")
    print(f"  P95:  {np.percentile(times, 95):.3f} ms")
    print(f"  P99:  {np.percentile(times, 99):.3f} ms")
    
    # Real-time factor (assuming 10ms audio blocks)
    audio_block_ms = 10.0
    rtf = np.mean(times) / audio_block_ms
    print(f"\n  Real-time factor: {rtf:.3f}x")
    print(f"  Can run real-time: {'Yes' if rtf < 1.0 else 'No'}")


def main():
    parser = argparse.ArgumentParser(description='Export PyTorch model to ONNX')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to PyTorch model (.pt file)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output ONNX file path')
    parser.add_argument('--quantize', action='store_true',
                        help='Apply INT8 quantization')
    parser.add_argument('--optimize', action='store_true',
                        help='Apply graph optimizations')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run benchmark after export')
    parser.add_argument('--input_shape', type=str, default='1,80,100',
                        help='Input shape (comma-separated)')
    args = parser.parse_args()
    
    input_shape = tuple(map(int, args.input_shape.split(',')))
    
    # Load PyTorch model
    print(f"Loading model from {args.model}")
    model = torch.load(args.model, map_location='cpu')
    if isinstance(model, dict):
        # Assume it's a state dict - need to reconstruct model
        print("Note: Loaded state dict. Please modify script to import your model class.")
        return
    
    # Export
    export_model(model, args.output, input_shape)
    
    # Optional: Quantize
    if args.quantize:
        quantized_path = args.output.replace('.onnx', '_int8.onnx')
        quantize_model(args.output, quantized_path)
    
    # Optional: Optimize
    if args.optimize:
        optimized_path = args.output.replace('.onnx', '_optimized.onnx')
        optimize_for_inference(args.output, optimized_path)
    
    # Optional: Benchmark
    if args.benchmark:
        benchmark_model(args.output, input_shape)


if __name__ == '__main__':
    main()



