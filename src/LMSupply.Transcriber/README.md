# LMSupply.Transcriber

Local speech-to-text transcription using Whisper models.

## Features

- **Zero-config**: Models download automatically from HuggingFace
- **GPU Acceleration**: CUDA (NVIDIA), CoreML (macOS)
- **MIT Licensed**: OpenAI Whisper models
- **99+ Languages**: Auto-detection and multilingual support

## Quick Start

```csharp
using LMSupply.Transcriber;

// Load the default model
await using var transcriber = await LocalTranscriber.LoadAsync("default");

// Transcribe audio
var result = await transcriber.TranscribeAsync("audio.wav");

Console.WriteLine(result.Text);
Console.WriteLine($"Language: {result.Language}");
Console.WriteLine($"Duration: {result.DurationSeconds}s");
```

## Microsoft.Extensions.AI

`model.AsSpeechToTextClient()` is the loaded transcriber as an `ISpeechToTextClient` (experimental, like Microsoft's contract:
`MEAI001`): one `TextContent` per segment with its start and end on the recording's time axis and, with
`TranscribeOptions.Diarize`, its speaker label. It does not own the model. See the
[transcriber guide](https://github.com/iyulab/lm-supply/blob/main/docs/transcriber.md#microsoftextensionsai).

## Available Models

| Alias | Model | Size | WER (published) | Description |
|-------|-------|------|-----|-------------|
| `entry` | Whisper Tiny | ~150MB | 7.6% | Ultra-fast |
| `default` | Whisper Base | ~290MB | 5.0% | Balanced |
| `balanced` | Whisper Small | ~970MB | 3.4% | Higher accuracy |
| `medium` | Whisper Medium | ~3GB | 3.1% | High quality |
| `frontier` | Whisper Large V3 | ~6GB | — | Highest accuracy |
| `english` | Whisper Base.en | ~290MB | 4.2% | English optimized |
| `parakeet-tdt` | Parakeet TDT 0.6B v3 (int8) | ~670MB | — | NVIDIA transducer, 25 European languages, no 30 s window, no translation. Opt-in only (never chosen by `auto`); `Language` is `"und"` unless you pass a hint — the model has no language-id output |

WER is the word error rate on LibriSpeech test-clean (read English speech) that the
[Whisper paper](https://arxiv.org/abs/2212.04356) reports for the original weights with greedy decoding, which is how this
package decodes. It says nothing about other languages, and the quantized export a load downloads is not the one the paper
measured. A dash means the model's authors published no such figure.

## GPU Acceleration

Do not add ONNX Runtime packages (`Microsoft.ML.OnnxRuntime*`): LMSupply provisions the runtime itself, and a
second copy conflicts with it. `ExecutionProvider.Auto` uses CUDA when the driver supports CUDA 13 and the CUDA 13
runtime and cuDNN 9 are installed on the machine (ONNX Runtime 1.30 is built for CUDA 13), CoreML on macOS, and the CPU otherwise. On Windows with an AMD or Intel GPU, ONNX
sessions run on the CPU (DirectML was removed in 0.67.0). See
[GPU acceleration](https://github.com/iyulab/lm-supply#gpu-acceleration).
