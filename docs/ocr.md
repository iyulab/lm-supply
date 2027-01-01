# LMSupply.Ocr

A lightweight, zero-configuration OCR library for .NET with automatic GPU acceleration. Features a 2-stage detection + recognition pipeline using PaddleOCR ONNX models.

## Installation

```bash
dotnet add package LMSupply.Ocr
```

Do not add ONNX Runtime packages (`Microsoft.ML.OnnxRuntime*`): LMSupply provisions the runtime itself, and a
second copy conflicts with it. `ExecutionProvider.Auto` uses CUDA when the driver supports CUDA 13 and the CUDA 13
runtime and cuDNN 9 are installed on the machine (ONNX Runtime's GPU build is for CUDA 13 since 1.27), CoreML on macOS, and the CPU otherwise. On an Intel GPU, select
`ExecutionProvider.OpenVino`; on Windows with an AMD GPU, ONNX sessions run on the CPU (DirectML was removed in
0.67.0). See
[GPU acceleration](https://github.com/iyulab/lm-supply#gpu-acceleration).

## Basic Usage

```csharp
using LMSupply.Ocr;

// Load default OCR pipeline (English)
await using var ocr = await LocalOcr.LoadAsync();

// Recognize text in an image
var result = await ocr.RecognizeAsync("document.png");

// Get all text
Console.WriteLine(result.FullText);

// Access individual text regions
foreach (var region in result.Regions)
{
    Console.WriteLine($"[{region.Confidence:P0}] {region.Text}");
    Console.WriteLine($"  Location: {region.BoundingBox}");
}
```

## Language-Specific OCR

### Korean OCR

```csharp
// Load OCR for Korean text
await using var ocr = await LocalOcr.LoadForLanguageAsync("ko");

var result = await ocr.RecognizeAsync("korean_document.png");
Console.WriteLine(result.FullText);

// Korean + English mixed documents work with the Korean model
// The CRNN model recognizes both Hangul and Latin characters
```

### Other Languages

```csharp
// Japanese (read by the Chinese/Japanese recognizer)
await using var japanese = await LocalOcr.LoadForLanguageAsync("ja");

// Chinese
await using var chinese = await LocalOcr.LoadForLanguageAsync("zh");

// Or specify the recognition model explicitly
await using var explicitModel = await LocalOcr.LoadAsync(
    detectionModel: "default",
    recognitionModel: "crnn-chinese-v5");
```

### Which languages can be recognized

Recognition is per script and the caller picks the language — the models have no script or language
identification output, so there is no detection step. Ask the library which codes resolve to a model:

```csharp
IEnumerable<string> codes = LocalOcr.GetSupportedLanguages();   // "en", "ko", "ja", "tr", ...
```

A code is read as a BCP 47 tag or a POSIX locale name: `-` and `_` both separate subtags, case is ignored, and an
encoding or modifier is dropped except `@latin` and `@cyrillic`, which name the script. The script comes before the
region, so `"sr-Latn"` is the Latin recognizer's and `"sr"` the Cyrillic one's, and a region the library has no model
for is ignored (`"tr-TR"` and `"ko_KR.UTF-8"` resolve as `"tr"` and `"ko"`). `cmn` and `yue` resolve as `zh`.

A code that names a script the language's recognizer does not read (`"bs-Cyrl"`, `"mk-Latn"`) is refused too, not read with the recognizer of the bare language.

A code with no model is refused: the English recognizer cannot read another script, and it would still return text,
so a call that names such a language throws `UnsupportedOcrLanguageException` — an `ArgumentException` that carries the
code and the supported codes — and `LocalOcr.DeleteLanguageModel` returns `false`. Pass `"en"` to read with the English
recognizer on purpose, or `OcrRecognitionModelRegistry.Default.TryResolveForLanguage` to ask without an exception.

## Available Models

### Detection Models

| Alias | Model | Size | Description |
|-------|-------|------|-------------|
| `default` | DBNet v3 | ~2.3MB | Text detection for all languages |
| `dbnet-v3` | DBNet v3 | ~2.3MB | Same as default |

### Recognition Models

| Alias | Languages |
|-------|-----------|
| `default` | English |
| `crnn-en-v5` | English |
| `crnn-korean-v5` | Korean |
| `crnn-chinese-v5` | Chinese (Simplified/Traditional), Japanese |
| `crnn-latin-v5` | Spanish, French, German, Italian, Portuguese, Dutch, Polish, Czech, Slovak, Turkish, Hungarian, Nordic, Baltic, Indonesian, Malay, Filipino, Latvian, Welsh, Afrikaans, and more |
| `crnn-arabic-v5` | Arabic, Urdu, Persian |
| `crnn-cyrillic-v5` | Russian, Ukrainian, Bulgarian, Belarusian, Serbian, Macedonian |
| `crnn-devanagari-v5` | Hindi, Marathi, Nepali, Sanskrit |
| `crnn-greek-v5` | Greek |
| `crnn-thai-v5` | Thai |
| `crnn-tamil-v5` | Tamil |
| `crnn-telugu-v5` | Telugu |

The suffix names the PP-OCR generation of the model behind the alias.

What a recognizer can write is its dictionary. The Korean one has no `℃`, for example, so a page that uses it comes out
without it. On rendered pages of Korean body text (11 pt at 200 dpi) mixed with English names and numbers, about 98 % of the
letters are right and about four words in five including the spaces around them.

You can also use any HuggingFace PaddleOCR-compatible model by its full repository ID:

```csharp
// Use any PaddleOCR-style ONNX model from HuggingFace
// The model must have detection model (det.onnx) and recognition model (rec.onnx + dict.txt)

// Using a custom PaddleOCR ONNX repository; LanguageHint picks a languages/<name>/ subfolder
await using var ocr = await LocalOcr.LoadAsync(
    detectionModel: "your-org/custom-paddleocr",
    recognitionModel: "your-org/custom-paddleocr"
);
```

### Download size before a load

`LocalOcr.GetDownloadSizeBytesAsync(languageCode, options)` is what `LoadForLanguageAsync` would fetch for that
language — the detection model plus the language's recognizer and dictionary — read from the repository listing
without downloading. It differs by script: about 10 MB for English, more for scripts with large character sets.

```csharp
using LMSupply.Ocr;

long bytes = await LocalOcr.GetDownloadSizeBytesAsync("ko");
```

### HuggingFace Model Requirements

For custom HuggingFace OCR repositories, the following file structure is expected:

**Detection Model** (one of):
- `det.onnx`, `detection.onnx`, `text_detection.onnx`, or `detector.onnx`
- Can be in root or subfolders: `detection/`, `detection/v5/`, `onnx/`

**Recognition Model** (both required):
- Model file: `rec.onnx`, `recognition.onnx`, `text_recognition.onnx`, or `recognizer.onnx`
- Dictionary file: `dict.txt`, `dictionary.txt`, `keys.txt`, or `vocab.txt`
- Can be in language-specific subfolders: `languages/english/`, `languages/korean/`, etc.

## Configuration Options

```csharp
var options = new OcrOptions
{
    LanguageHint = "en",           // Language hint for auto model selection
    DetectionThreshold = 0.5f,      // Minimum detection confidence
    RecognitionThreshold = 0.5f,    // Regions below this recognition confidence are dropped (0 keeps all)
    BinarizationThreshold = 0.3f,   // DBNet binarization threshold
    UnclipRatio = 1.5f,             // Polygon expansion ratio
    LocalContrastGain = 0,          // Raise local contrast first, for embossed letters (see below)
    UsePolygon = true,              // Results carry each region's polygon (false: bounding box only)
    Provider = ExecutionProvider.Auto,  // GPU acceleration
    CacheDirectory = null,          // Custom cache directory
    DisableAutoDownload = false     // true: load only from the cache, throw if a file is missing
};

await using var ocr = await LocalOcr.LoadAsync(options: options);
```

### Embossed, engraved and stamped letters

The default models are made for letters on documents. Letters that have the color of what they stand on and show by their shadow
alone (an imprint on a tablet, a number stamped in metal) are mostly missed. Raise local contrast before reading:

```csharp
await using var ocr = await LocalOcr.LoadAsync(options: new OcrOptions { LocalContrastGain = 4 });
```

Crop the picture to the object first. The image is turned to grey and its difference from a blurred copy is multiplied by the number. On
studio photos of 200 tablets, cropped to the tablet, the same treatment before the default models raised the share identified by their
imprint from 32 % to 62 %; printed imprints stayed as they were. It is off by default because its effect on documents is not measured.

## Advanced Usage

### Detection Only

```csharp
// Get text regions without recognition
var regions = await ocr.DetectAsync("document.png");

foreach (var region in regions)
{
    Console.WriteLine($"Found text at: {region.BoundingBox}");
    Console.WriteLine($"Confidence: {region.Confidence:P0}");
}
```

### Layout-Aware Text Extraction

```csharp
var result = await ocr.RecognizeAsync("document.png");

// Get text with layout preserved (same-line regions joined with spaces)
var layoutText = result.GetTextWithLayout(lineTolerancePixels: 10);
```

### Using Streams and Byte Arrays

```csharp
// From stream
using var stream = File.OpenRead("document.png");
var fromStream = await ocr.RecognizeAsync(stream);

// From byte array
byte[] imageData = await httpClient.GetByteArrayAsync(imageUrl);
var fromBytes = await ocr.RecognizeAsync(imageData);
```

### Polygon Coordinates

```csharp
var result = await ocr.RecognizeAsync("document.png");

foreach (var region in result.Regions)
{
    if (region.Polygon != null)
    {
        Console.WriteLine("Polygon points:");
        foreach (var point in region.Polygon)
        {
            Console.WriteLine($"  ({point.X}, {point.Y})");
        }
    }
}
```

## GPU Acceleration

GPU acceleration is automatic when available. Priority order:
1. CUDA (NVIDIA GPUs)
2. CoreML (macOS)
3. CPU (fallback)

On an Intel GPU, `ExecutionProvider.OpenVino` runs this module on the GPU. AMD GPUs on Windows have no ONNX provider on ONNX Runtime 1.25+ (DirectML was removed in 0.67.0); this module runs on CPU there.

## Model Architecture

LMSupply.Ocr uses a 2-stage pipeline:

1. **Detection (DBNet)**: Differentiable Binarization Network detects text regions
2. **Recognition (CRNN)**: Convolutional Recurrent Neural Network with CTC decoding

Models are from the PaddleOCR project, converted to ONNX format:
- Repository: `monkt/paddleocr-onnx` on HuggingFace

## Model Caching

Models are cached following HuggingFace Hub conventions:
- Default: `~/.cache/huggingface/hub`
- Override via: `HF_HUB_CACHE`, `HF_HOME`, or `XDG_CACHE_HOME` environment variables
- Or set `OcrOptions.CacheDirectory`

Each recognizer lives in its own subfolder of the repository and is downloaded the first time a language
of its script is loaded. To find out beforehand whether a load would download anything — without making a
network request — ask for the language's cache status:

```csharp
var status = LocalOcr.GetCacheStatusForLanguage("ko", cacheDirectory: null);
if (!status.IsCached)
{
    foreach (var file in status.Missing)
        Console.WriteLine($"Would download {file.RepoId}/{file.Subfolder}/{file.FileName}");
}
```

The status lists the files `LoadForLanguageAsync` loads (the detection model, the recognizer, its
dictionary), checked the way the downloader checks them. Set `OcrOptions.DisableAutoDownload = true` to make
a load throw `ModelNotFoundException` instead of downloading.
