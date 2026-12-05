using LMSupply.Download;
using LMSupply.Inference;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using LMSupply.Core;
using LMSupply.ImageGenerator.Models;
using LMSupply.ImageGenerator.Pipeline;
using Microsoft.ML.OnnxRuntime;

namespace LMSupply.ImageGenerator;

/// <summary>
/// ONNX-based image generator model implementation using LCM pipeline.
/// </summary>
internal sealed class OnnxImageGeneratorModel : IImageGeneratorModel
{
    private readonly LcmPipeline _pipeline;
    private readonly ModelDefinition _modelDefinition;
    private readonly ImageGeneratorOptions _options;
    private readonly string _modelPath;
    private bool _disposed;
    private bool _warmedUp;

    public string ModelId => _modelDefinition.RepoId;

    public long? EstimatedMemoryBytes => Directory.Exists(_modelPath)
        ? Directory.GetFiles(_modelPath, "*.onnx", SearchOption.AllDirectories).Sum(CacheManager.GetContentLengthOrZero) * 2
        : null;

    private OnnxImageGeneratorModel(
        LcmPipeline pipeline,
        ModelDefinition modelDefinition,
        ImageGeneratorOptions options,
        string modelPath)
    {
        _pipeline = pipeline;
        _modelDefinition = modelDefinition;
        _options = options;
        _modelPath = modelPath;
    }

    /// <summary>
    /// Loads an image generator model.
    /// </summary>
    public static async Task<OnnxImageGeneratorModel> LoadAsync(
        ModelDefinition modelDefinition,
        string modelPath,
        ImageGeneratorOptions options,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken = default)
    {
        // Provider selection (Auto chain, runtime provisioning) is the shared
        // OnnxSessionFactory's job; this callback only carries the caller's log level and threads.
        var pipeline = await LcmPipeline.LoadAsync(
            modelPath,
            options.Provider,
            options.DeviceId,
            sessionOptions => sessionOptions.ApplyCommonOptions(options.LogLevel, options.ThreadCount),
            progress,
            cancellationToken);

        return new OnnxImageGeneratorModel(pipeline, modelDefinition, options, modelPath);
    }

    public async Task WarmupAsync(CancellationToken cancellationToken = default)
    {
        if (_warmedUp) return;

        // Run a small test generation to warm up the model
        var warmupOptions = new ImageGenerationOptions { Width = 64, Height = 64, Seed = 0 };

        try
        {
            _ = await _pipeline.GenerateAsync("warmup", warmupOptions, new ImageGenerationSettings(1, 1.0f), cancellationToken);
        }
        catch (Exception ex) when (ex is not OperationCanceledException || !cancellationToken.IsCancellationRequested)
        {
            Trace.TraceInformation($"[OnnxImageGeneratorModel] Warmup failed: {ex.Message}");
        }

        _warmedUp = true;
    }

    public ImageGeneratorModelInfo? GetModelInfo()
    {
        return new ImageGeneratorModelInfo
        {
            ModelId = _modelDefinition.RepoId,
            AliasName = _modelDefinition.FriendlyName ?? _modelDefinition.RepoId,
            ModelName = _modelDefinition.FriendlyName,
            Description = "LCM image generator",
            Architecture = "LCM",
            Provider = _options.Provider,
            IsFp16 = _options.UseFp16,
            DefaultWidth = 512,
            DefaultHeight = 512,
            Presets = _modelDefinition.Presets,
            ModelPath = _modelPath
        };
    }

    public async Task<GeneratedImage> GenerateAsync(
        string prompt,
        ImageGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);

        options ??= new ImageGenerationOptions();
        options.Validate();

        return await _pipeline.GenerateAsync(prompt, options, options.Resolve(_modelDefinition.Presets), cancellationToken);
    }

    public async Task<GeneratedImage[]> GenerateBatchAsync(
        string prompt,
        int count,
        ImageGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);

        options ??= new ImageGenerationOptions();
        options.Validate();

        var results = new GeneratedImage[count];
        var baseSeed = options.Seed ?? Random.Shared.Next();
        var settings = options.Resolve(_modelDefinition.Presets);

        for (int i = 0; i < count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            results[i] = await _pipeline.GenerateAsync(prompt, options.WithSeed(baseSeed + i), settings, cancellationToken);
        }

        return results;
    }

    public async IAsyncEnumerable<GenerationStep> GenerateStreamingAsync(
        string prompt,
        ImageGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);

        options ??= new ImageGenerationOptions();
        options.Validate();

        await foreach (var step in _pipeline.GenerateStreamingAsync(prompt, options, options.Resolve(_modelDefinition.Presets), cancellationToken))
        {
            yield return step;
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        _disposed = true;

        await _pipeline.DisposeAsync();
    }
}
