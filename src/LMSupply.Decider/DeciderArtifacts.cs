using LMSupply.Exceptions;
using LMSupply.Hardware;
using LMSupply.Lifecycle;
using LMSupply.Llama.Server;

namespace LMSupply.Decider;

/// <summary>
/// <see cref="IModelArtifacts"/> for deciders: whether a <see cref="LocalDecider"/> load with downloads disabled would find
/// its GGUF file and llama-server in the cache, what is left to download, the download that makes it so, and the delete.
/// The options are the ones the load will use (provider, quantization hint and cache directory decide which files that is).
/// </summary>
public sealed class DeciderArtifacts : IModelArtifacts
{
    private readonly DeciderOptions _options;

    /// <param name="options">The options later loads use; copied, so later changes to the instance do not apply.</param>
    public DeciderArtifacts(DeciderOptions? options = null)
    {
        _options = options?.Clone() ?? new DeciderOptions();
    }

    /// <inheritdoc />
    public string Kind => "decider";

    /// <inheritdoc />
    /// <remarks>False as well when the cached llama-server is older than the model needs: the load would be refused.</remarks>
    public async Task<bool> IsAvailableOfflineAsync(string modelId, CancellationToken cancellationToken = default)
    {
        if (!await LocalDecider.IsModelDownloadedAsync(modelId, _options, cancellationToken))
            return false;

        try
        {
            return await CachedServerServesAsync(modelId, cancellationToken);
        }
        catch (ModelNotFoundException)
        {
            return false;
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// The runtime's size is null when the model is cached and the cached llama-server is older than it needs: an update is
    /// due, and whether the newest release is new enough is known only when it is made.
    /// </remarks>
    public async Task<RemainingDownload> GetRemainingDownloadAsync(string modelId, CancellationToken cancellationToken = default)
    {
        var model = await LocalDecider.GetRemainingDownloadBytesAsync(modelId, _options, cancellationToken);
        var runtime = await Server().GetRemainingDownloadBytesAsync(Backend(), cancellationToken);
        if (model == 0 && runtime == 0 && !await CachedServerServesAsync(modelId, cancellationToken))
            runtime = null;
        return new(model, runtime);
    }

    /// <inheritdoc />
    /// <exception cref="InferenceBackendVersionException">
    /// The llama-server that can be had — the pinned one, or the latest stable release — is older than the model needs. The
    /// model file is downloaded by then.
    /// </exception>
    public async Task DownloadAsync(string modelId, IProgress<DownloadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        await LocalDecider.DownloadModelAsync(modelId, _options, progress, cancellationToken);
        var server = Server();
        var backend = Backend();
        var installation = await server.AcquireServerAsync(backend, localFilesOnly: false, progress, cancellationToken);
        var metadata = await LocalDecider.ReadCachedMetadataAsync(modelId, _options, cancellationToken);
        await LocalDecider.EnsureServesAsync(metadata, installation, server, backend, _options.DisableAutoDownload, progress, cancellationToken);
    }

    /// <inheritdoc />
    public bool Delete(string modelId) => LocalDecider.DeleteModel(modelId, _options);

    private async Task<bool> CachedServerServesAsync(string modelId, CancellationToken cancellationToken)
    {
        var installation = await Server().AcquireServerAsync(Backend(), localFilesOnly: true, progress: null, cancellationToken);
        return LocalDecider.Serves(installation.Version, await LocalDecider.ReadCachedMetadataAsync(modelId, _options, cancellationToken));
    }

    private LlamaServerUpdateService Server() => LlamaServerUpdateService.Resolve(_options.ServerUpdateOptions);

    private LlamaServerBackend Backend() =>
        Llama.LlamaBackendSelector.MapProvider(_options.Provider, HardwareProfile.For(_options.Provider).GpuInfo);
}
