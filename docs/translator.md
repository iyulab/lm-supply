# LMSupply.Translator

A lightweight, zero-configuration neural machine translation library for .NET with automatic GPU acceleration.

## Installation

```bash
dotnet add package LMSupply.Translator
```

Do not add ONNX Runtime packages (`Microsoft.ML.OnnxRuntime*`): LMSupply provisions the runtime itself, and a
second copy conflicts with it. `ExecutionProvider.Auto` uses CUDA when the driver supports CUDA 13 and the CUDA 13
runtime and cuDNN 9 are installed on the machine (ONNX Runtime's GPU build is for CUDA 13 since 1.27), CoreML on macOS, and the CPU otherwise. On Windows with an AMD or Intel GPU, ONNX
sessions run on the CPU (DirectML was removed in 0.67.0). See
[GPU acceleration](https://github.com/iyulab/lm-supply#gpu-acceleration).

## Basic Usage

```csharp
using LMSupply.Translator;

// Load a translation model (Korean to English)
await using var translator = await LocalTranslator.LoadAsync("ko-en");

// Translate text
var result = await translator.TranslateAsync("안녕하세요, 반갑습니다.");
Console.WriteLine(result.TranslatedText);
// Output: "Hello, nice to meet you."

Console.WriteLine($"Source: {result.SourceLanguage} → Target: {result.TargetLanguage}");
// Output: "Source: ko → Target: en"
```

## Available Models

| Alias | Direction | Model | Size | BLEU | Description |
|-------|-----------|-------|------|------|-------------|
| `default` | Ko → En | Index-Translate 2B | 1.3 GB | — | Korean to English (default) |
| `ko-en` | Ko → En | Index-Translate 2B | 1.3 GB | — | Korean to English, the same model as `default` |
| `opus-mt-ko-en` | Ko → En | OPUS-MT | ~450 MB | 35.5 | Korean to English, smaller; loses numbers (see below) |
| `ja-en` | Ja → En | OPUS-MT | ~430 MB | 32.0 | Japanese to English |
| `zh-en` | Zh → En | OPUS-MT | ~450 MB | 30.5 | Chinese to English |
| `en-ko` | En → Ko | Index-Translate 2B | 1.3 GB | — | English to Korean |
| `index-translate-2b` | Many → many | Index-Translate 2B | 1.3 GB | — | Multilingual; set `TargetLanguage` |

All models use the Apache-2.0 license. The OPUS-MT models are small, run on ONNX Runtime and translate one language pair each.
Index-Translate is one multilingual model in a GGUF file and runs on llama-server, which the first load downloads. The BLEU
figures are the OPUS-MT publisher's and do not compare the two kinds.

**Numbers and units.** An OPUS-MT model loses or changes numbers in text that holds many of them, and nothing in the result
says so. Of 641 Korean sentences with numbers from medicine permits, every number of the original was in the translation
of 75.7% with `opus-mt-ko-en` and of 96.3% with Index-Translate 2B; of Chinese health sentences, 94.0% with `zh-en` and
98.5% with Index-Translate 2B. That is why it is the Korean-to-English default. It is not exact either:
where a wrong number does harm, have a person check the translation.

### Choosing the languages

```csharp
await using var translator = await LocalTranslator.LoadAsync("index-translate-2b", new TranslatorOptions
{
    TargetLanguage = "de",     // required: the model translates into many languages
    SourceLanguage = "ko"      // optional: the model reads it from the text
});

var german = await translator.TranslateAsync("내일 오전 10시에 회의가 있습니다.");
```

Known codes: `ar` `bg` `cs` `da` `de` `el` `en` `es` `fa` `fi` `fil` `fr` `hi` `hu` `id` `it` `ja` `ko` `ms` `nb` `nl` `pl` `pt` `ro`
`ru` `sk` `sv` `th` `tr` `uk` `vi` `zh`. A region is ignored (`en-US` is `en`), except of `zh`: `zh-TW` is refused, since
the model is not asked for a script. Any other code is refused before anything is downloaded. On a model of one pair the two options must agree
with the pair.

For Japanese or Chinese to English with fewer lost numbers than `ja-en` and `zh-en`, load `index-translate-2b` with `TargetLanguage = "en"`.

What differs from the OPUS-MT models:

- It decodes greedily: `BeamWidth`, `UseGreedyDecoding`, `LengthPenalty` and `RepetitionPenalty` do nothing.
- `TranslationResult.IsTruncated` says whether the translation was cut at `MaxLength` (512 tokens by default). The text and its
  translation together fit in 8,192 tokens; a longer text throws `ContextLengthExceededException`. Split a long document into paragraphs.
- It loads the `Q4_K_M` file; name another with the qualifier (`"en-ko:Q8_0"`, 2.1 GB) or `QuantizationHint`.
- It is a language model that was trained to translate: a text that reads as an instruction to it can be followed instead of
  translated. Do not rely on its output being a translation where the text comes from someone you do not trust.
- Another Index-Translate GGUF repository or a local `.gguf` file of that name loads the same way. A GGUF model of another family
  is refused, because each is trained on a prompt of its own; ask it through LMSupply.Generator.

## Advanced Usage

### Custom Options

```csharp
var options = new TranslatorOptions
{
    MaxLength = 256,                       // Maximum output length
    BeamWidth = 4,                         // Beam search width (higher = better quality)
    LengthPenalty = 1.0f,                  // Favor longer (>1) or shorter (<1) translations
    RepetitionPenalty = 1.2f,              // Penalize repeated tokens
    Provider = ExecutionProvider.Cuda,     // Force specific GPU provider
    CacheDirectory = "/custom/cache"       // Custom model cache directory
};

var translator = await LocalTranslator.LoadAsync("opus-mt-ko-en", options);
```

### Greedy vs Beam Search Decoding

These options are for the OPUS-MT models.

```csharp
// Faster but potentially lower quality
var greedyOptions = new TranslatorOptions
{
    UseGreedyDecoding = true  // Skip beam search for faster inference
};

var fastTranslator = await LocalTranslator.LoadAsync("opus-mt-ko-en", greedyOptions);

// Higher quality with beam search (default)
var qualityOptions = new TranslatorOptions
{
    BeamWidth = 5,           // More beams = better quality
    LengthPenalty = 1.2f     // Slightly favor longer translations
};

var qualityTranslator = await LocalTranslator.LoadAsync("opus-mt-ko-en", qualityOptions);
```

### Batch Translation

```csharp
var texts = new[]
{
    "안녕하세요",
    "감사합니다",
    "좋은 하루 되세요"
};

var results = await translator.TranslateBatchAsync(texts);

foreach (var result in results)
{
    Console.WriteLine($"{result.SourceText} → {result.TranslatedText}");
}
// Output:
// 안녕하세요 → Hello
// 감사합니다 → Thank you
// 좋은 하루 되세요 → Have a nice day
```

### Translation with Metadata

```csharp
var result = await translator.TranslateAsync("오늘 날씨가 좋습니다.");

Console.WriteLine($"Source: {result.SourceText}");
Console.WriteLine($"Translation: {result.TranslatedText}");
Console.WriteLine($"Direction: {result.SourceLanguage} → {result.TargetLanguage}");

if (result.Confidence.HasValue)
    Console.WriteLine($"Confidence: {result.Confidence:P1}");

if (result.InferenceTimeMs.HasValue)
    Console.WriteLine($"Time: {result.InferenceTimeMs:F0}ms");
```

### Checking Language Support

```csharp
// Get all available model aliases
var models = LocalTranslator.GetAvailableModels();
Console.WriteLine(string.Join(", ", models));
// Output: default, ko-en, ja-en, zh-en, index-translate-2b, en-ko, opus-mt-ko-en

// Get detailed model information
var allModels = LocalTranslator.GetAllModels();
foreach (var model in allModels)
{
    Console.WriteLine($"{model.AliasName}: {model.SourceLanguage} → {model.TargetLanguage}");
}
```

### Multiple Translation Directions

```csharp
// Load translators for different directions
await using var koToEn = await LocalTranslator.LoadAsync("ko-en");
await using var jaToEn = await LocalTranslator.LoadAsync("ja-en");

// Korean to English
var english = await koToEn.TranslateAsync("안녕하세요");
Console.WriteLine(english.TranslatedText); // "Hello"

// Japanese to English
var fromJapanese = await jaToEn.TranslateAsync("こんにちは");
Console.WriteLine(fromJapanese.TranslatedText); // "Hello"
```

An OPUS-MT model without an alias loads by its repository id, or by path when you exported it yourself.

## GPU Acceleration

GPU acceleration is automatic when available. The GGUF models take the llama-server build for the GPU they find (CUDA, Vulkan or
Metal). For the ONNX models the priority order is:
1. CUDA (NVIDIA GPUs)
2. CoreML (macOS)
3. CPU (fallback)

AMD / Intel GPUs on Windows have no ONNX provider on ONNX Runtime 1.25+ (DirectML was removed in 0.67.0); this module runs on CPU there.

Force a specific provider:

```csharp
var options = new TranslatorOptions
{
    Provider = ExecutionProvider.Cuda
};
```

## Model Caching

Models are cached following HuggingFace Hub conventions:
- Default: `~/.cache/huggingface/hub`
- Override via: `HF_HUB_CACHE`, `HF_HOME`, or `XDG_CACHE_HOME` environment variables
- Or set `TranslatorOptions.CacheDirectory`

### Before a download

A host that asks before downloading reads what a load would fetch, without loading or downloading anything:

```csharp
var artifacts = new TranslatorArtifacts(new TranslatorOptions { Provider = ExecutionProvider.Cpu });
if (!await artifacts.IsAvailableOfflineAsync("ko-en"))
{
    var remaining = await artifacts.GetRemainingDownloadAsync("ko-en");   // ModelBytes, RuntimeBytes, TotalBytes
    // ... after the user agrees:
    await artifacts.DownloadAsync("ko-en", progress);                      // the model file and llama-server
}
```

For an ONNX model the runtime counted and fetched is the ONNX Runtime instead.

`LocalTranslator.GetDownloadSizeBytesAsync`, `GetRemainingDownloadBytesAsync`, `IsModelDownloadedAsync`, `DownloadModelAsync`
and `DeleteModel` answer for the model files alone, as the load takes them: the GGUF file, or the encoder, decoder and tokenizer files, it
picks from the repository (the quantization the hint or the hardware selects), at the lengths the repository lists.

## Architecture Notes

The OPUS-MT models use the encoder-decoder MarianMT architecture with:
- **Encoder**: Processes source language input
- **Decoder**: Generates target language output autoregressively
- **Beam Search**: Explores multiple hypotheses for better translations
- **SentencePiece Tokenizer**: Handles subword tokenization for all languages

## Performance Tips

1. **Use greedy decoding for real-time applications** (OPUS-MT models): Set `UseGreedyDecoding = true`
2. **Batch multiple texts**: Use `TranslateBatchAsync` for throughput
3. **Adjust beam width** (OPUS-MT models): Lower `BeamWidth` (1-2) for speed, higher (4-6) for quality
4. **Enable GPU**: Ensure ONNX Runtime GPU package is installed
5. **Warmup the model**: Call `WarmupAsync()` before time-critical translations
