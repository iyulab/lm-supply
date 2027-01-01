# LMSupply.Translator

Local neural machine translation for .NET with automatic model downloading.

## Features

- **Zero-config**: Models download automatically from HuggingFace
- **GPU Acceleration**: CUDA (NVIDIA), CoreML (macOS)
- **Apache-2.0 Licensed**: OPUS-MT and Index-Translate models for commercial use
- **Small single-pair models**: Japanese and Chinese (and Korean) to English on ONNX Runtime
- **A multilingual model**: Korean to English and back, and other pairs among 32 languages, on llama-server

## Quick Start

```csharp
using LMSupply.Translator;

// Load a translation model (Korean to English)
await using var translator = await LocalTranslator.LoadAsync("ko-en");

// Translate text
var result = await translator.TranslateAsync("안녕하세요, 반갑습니다.");

Console.WriteLine(result.TranslatedText);
// Output: "Hello, nice to meet you."

Console.WriteLine($"{result.SourceLanguage} → {result.TargetLanguage}");
```

## Available Models

| Alias | Direction | Model | BLEU | Description |
|-------|-----------|-------|------|-------------|
| `default` | Ko → En | Index-Translate 2B | — | Default (1.3 GB) |
| `ko-en` | Ko → En | Index-Translate 2B | — | Korean to English, the same model |
| `opus-mt-ko-en` | Ko → En | OPUS-MT | 35.5 | A third of the download; loses numbers in text that holds many |
| `ja-en` | Ja → En | OPUS-MT | 32.0 | Japanese to English |
| `zh-en` | Zh → En | OPUS-MT | 30.5 | Chinese to English |
| `en-ko` | En → Ko | Index-Translate 2B | — | English to Korean |
| `index-translate-2b` | Many → many | Index-Translate 2B | — | Set `TranslatorOptions.TargetLanguage` |

## GPU Acceleration

Do not add ONNX Runtime packages (`Microsoft.ML.OnnxRuntime*`): LMSupply provisions the runtime itself, and a
second copy conflicts with it. `ExecutionProvider.Auto` uses CUDA when the driver supports CUDA 13 and the CUDA 13
runtime and cuDNN 9 are installed on the machine (ONNX Runtime 1.30 is built for CUDA 13), CoreML on macOS, and the CPU otherwise. On Windows with an AMD or Intel GPU, ONNX
sessions run on the CPU (DirectML was removed in 0.67.0). See
[GPU acceleration](https://github.com/iyulab/lm-supply#gpu-acceleration).
