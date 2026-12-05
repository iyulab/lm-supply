# LMSupply.ImageGenerator

A simple .NET library for local text-to-image generation using Latent Consistency Models (LCM). Designed for edge deployment with fast 2-4 step inference.

## Features

- **Fast Generation**: LCM enables 2-4 step inference (vs 20-50 for standard diffusion)
- **Edge-Optimized**: ~3-4GB VRAM requirement, suitable for consumer GPUs
- **GPU Acceleration**: CUDA and CoreML support via ONNX Runtime
- **Lazy Downloads**: Models downloaded on-demand from HuggingFace
- **Streaming Progress**: Real-time step-by-step progress with optional previews

## Quick Start

```csharp
using LMSupply.ImageGenerator;

// Load the default LCM model
await using var generator = await LocalImageGenerator.LoadAsync("default");

// Generate an image
var result = await generator.GenerateAsync("A sunset over mountains");
await result.SaveAsync("output.png");
```

## Model Aliases

| Alias | Model | Use Case |
|-------|-------|----------|
| `default` | LCM-Dreamshaper-V7 | The recommended model; also `basic` and `auto` |
| `lcm-dreamshaper-v7` | LCM-Dreamshaper-V7 | The same model by its name |
| `lcm-ssd-1b` | LCM-SSD-1B | A smaller LCM model |

## Speed and Quality Presets

How fast and how detailed one image is generated is an option of the request, not a model name. The model says what
each preset means:

| `ImageGenerationPreset` | LCM-Dreamshaper-V7 | |
|-------|-------|-------|
| `Fast` | 2 steps, guidance 1.0 | Fastest; softer, less detailed |
| `Balanced` (default) | 4 steps, guidance 1.0 | The model's usual settings |
| `Quality` | 8 steps, guidance 1.5 | Slowest; the most detailed |

`model.GetModelInfo()!.Presets` lists them. `Steps` and `GuidanceScale`, when given, take precedence over the preset.

## Generation Options

```csharp
var options = new ImageGenerationOptions
{
    Width = 512,           // Image width (must be divisible by 8)
    Height = 512,          // Image height (must be divisible by 8)
    Preset = ImageGenerationPreset.Quality, // Fast, Balanced (default) or Quality
    Steps = null,          // null: the preset's steps; a value (1-50) takes precedence
    GuidanceScale = null,  // null: the preset's guidance (1.0 = no extra guidance; the reference default is 8.5)
    Seed = 42,             // Random seed for reproducibility
    NegativePrompt = "blurry, low quality", // Ignored by LCM-Dreamshaper-V7, which runs on the prompt alone
    GeneratePreviews = true // Enable step-by-step previews
};

var result = await generator.GenerateAsync("A cat wearing a hat", options);
```

## Streaming Generation

```csharp
await foreach (var step in generator.GenerateStreamingAsync("A beautiful landscape"))
{
    Console.WriteLine($"Step {step.StepNumber}/{step.TotalSteps} ({step.Progress:F1}%)");

    if (step.HasPreview)
    {
        // Save intermediate preview
        await File.WriteAllBytesAsync($"preview_{step.StepNumber}.png", step.PreviewData!);
    }

    if (step.IsFinal && step.FinalImage != null)
    {
        await step.FinalImage.SaveAsync("final.png");
    }
}
```

## Batch Generation

```csharp
// Generate 4 variations with different seeds
var images = await generator.GenerateBatchAsync("A fantasy castle", count: 4);

for (int i = 0; i < images.Length; i++)
{
    await images[i].SaveAsync($"castle_{i}.png");
    Console.WriteLine($"Image {i}: Seed={images[i].Seed}, Time={images[i].GenerationTime.TotalSeconds:F2}s");
}
```

## GPU Configuration

```csharp
using LMSupply;   // ExecutionProvider

var options = new ImageGeneratorOptions
{
    Provider = ExecutionProvider.Cuda,  // Force CUDA (auto-detected by default)
    DeviceId = 0,                       // GPU device index
    UseFp16 = true,                     // Use FP16 for reduced memory
    CacheDirectory = "/path/to/cache"   // Custom model cache location
};

await using var generator = await LocalImageGenerator.LoadAsync("default", options);
```

## Before a Download

A host that asks before downloading reads what a load would fetch, without loading or downloading anything:

```csharp
using LMSupply;   // ExecutionProvider

var artifacts = new ImageGeneratorArtifacts(new ImageGeneratorOptions { Provider = ExecutionProvider.Cpu });
if (!await artifacts.IsAvailableOfflineAsync("default"))
{
    var remaining = await artifacts.GetRemainingDownloadAsync("default");   // ModelBytes, RuntimeBytes, TotalBytes
    // ... after the user agrees:
    await artifacts.DownloadAsync("default", progress);                      // the pipeline and the ONNX Runtime
}
```

`LocalImageGenerator.GetDownloadSizeBytesAsync`, `GetRemainingDownloadBytesAsync`, `IsModelDownloadedAsync`,
`DownloadModelAsync` and `DeleteModel` answer for the pipeline's files alone — its ONNX models with their external data,
and the config and tokenizer files — at the lengths the repository lists.

## Requirements

- .NET 10.0+
- GPU with 3-4GB VRAM (recommended)
- Supported execution providers:
  - CUDA 11/12 (NVIDIA GPUs)
  - CoreML (macOS, Apple Silicon)
  - CPU (fallback, slower)

## How It Works

LMSupply.ImageGenerator uses **Latent Consistency Models (LCM)**, a distillation technique that enables high-quality image generation in just 2-4 steps instead of the traditional 20-50 steps required by Stable Diffusion.

The pipeline consists of:
1. **CLIP Text Encoder**: Converts text prompts to embeddings
2. **LCM UNet**: Denoises latents in 2-4 steps
3. **VAE Decoder**: Converts latents to pixel space
4. **LCM Scheduler**: Manages the accelerated diffusion process

## License

MIT License - See LICENSE file for details.
