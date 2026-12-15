using LMSupply.Exceptions;
using LMSupply.Hardware;
using LMSupply.Lifecycle;
using LMSupply.Llama.Server;
using LMSupply.Translator.Models;

namespace LMSupply.Translator;

/// <summary>
/// <see cref="IModelArtifacts"/> for translators: whether a <see cref="LocalTranslator"/> load with downloads disabled would
/// find the model files and the runtime the model runs on (ONNX Runtime, or llama-server for a GGUF model) in the cache, what is left to download, the download that makes it
/// so, and the delete. The options are the ones the load will use (provider, quantization hint and cache directory decide
/// which files that is).
/// </summary>
public sealed class TranslatorArtifacts : IModelArtifacts
{
    private readonly TranslatorOptions _options;

    /// <param name="options">The options later loads use; copied, so later changes to the instance do not apply.</param>
    public TranslatorArtifacts(TranslatorOptions? options = null)
    {
        _options = options?.Clone() ?? new TranslatorOptions();
    }

    /// <inheritdoc />
    public string Kind => "translator";

    /// <inheritdoc />
    public async Task<bool> IsAvailableOfflineAsync(string modelId, CancellationToken cancellationToken = default)
    {
        if (!await LocalTranslator.IsModelDownloadedAsync(modelId, _options, cancellationToken))
            return false;
        if (!IsGguf(modelId))
            return await OnnxRuntimeArtifacts.IsAvailableOfflineAsync(_options.Provider, cancellationToken);

        try
        {
            await Server().AcquireServerAsync(Backend(), localFilesOnly: true, progress: null, cancellationToken);
            return true;
        }
        catch (ModelNotFoundException)
        {
            return false;
        }
    }

    /// <inheritdoc />
    public async Task<RemainingDownload> GetRemainingDownloadAsync(string modelId, CancellationToken cancellationToken = default)
        => new(await LocalTranslator.GetRemainingDownloadBytesAsync(modelId, _options, cancellationToken),
            IsGguf(modelId)
                ? await Server().GetRemainingDownloadBytesAsync(Backend(), cancellationToken)
                : await OnnxRuntimeArtifacts.GetRemainingDownloadBytesAsync(_options.Provider, cancellationToken));

    /// <inheritdoc />
    public async Task DownloadAsync(string modelId, IProgress<DownloadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        await LocalTranslator.DownloadModelAsync(modelId, _options, progress, cancellationToken);
        if (IsGguf(modelId))
            await Server().AcquireServerAsync(Backend(), localFilesOnly: false, progress, cancellationToken);
        else
            await OnnxRuntimeArtifacts.DownloadAsync(_options.Provider, progress, cancellationToken);
    }

    /// <inheritdoc />
    public bool Delete(string modelId) => LocalTranslator.DeleteModel(modelId, _options);

    private static bool IsGguf(string modelId) => LocalTranslator.FormatOf(modelId) == TranslatorModelFormat.Gguf;

    private LlamaServerUpdateService Server() => LlamaServerUpdateService.Resolve(_options.ServerUpdateOptions);

    private LlamaServerBackend Backend() =>
        Llama.LlamaBackendSelector.MapProvider(_options.Provider, HardwareProfile.For(_options.Provider).GpuInfo);
}
