using LMSupply.Lifecycle;
using LMSupply.Transcriber.Vad;

namespace LMSupply.Transcriber;

/// <summary>
/// <see cref="IModelArtifacts"/> for the voice activity detector that <see cref="TranscribeOptions.SpeechOnly"/> and
/// <see cref="LocalVoiceActivityDetector"/> use (Silero VAD): whether it is in the cache, what is left to download, the
/// download and the delete. It is a kind of its own, beside <see cref="TranscriberArtifacts"/> and
/// <see cref="DiarizationArtifacts"/>, so a host can offer the filter with its own consent in one <see cref="ModelLifecycle"/>.
/// </summary>
/// <remarks>
/// There is one model id, <see cref="DefaultModelId"/>. The options are the ones later loads use;
/// <see cref="TranscribeOptions.SpeechOnly"/> reads the detector from the transcriber's
/// <see cref="LMSupplyOptionsBase.CacheDirectory"/>, so give both the same one. With
/// <see cref="VoiceActivityDetectorOptions.DisableAutoDownload"/> <see cref="DownloadAsync"/> only confirms the model is cached.
/// </remarks>
public sealed class VoiceActivityArtifacts : IModelArtifacts
{
    /// <summary>The one model id of this kind: the voice activity detector.</summary>
    public const string DefaultModelId = "default";

    private readonly VoiceActivityDetectorOptions _options;

    /// <param name="options">The options later loads use; copied, so later changes to the instance do not apply.</param>
    public VoiceActivityArtifacts(VoiceActivityDetectorOptions? options = null)
    {
        _options = options?.Clone() ?? new VoiceActivityDetectorOptions();
    }

    /// <inheritdoc />
    public string Kind => "voice-activity";

    private string CacheDirectory => _options.CacheDirectory ?? CacheManager.GetDefaultCacheDirectory();

    /// <inheritdoc />
    public async Task<bool> IsAvailableOfflineAsync(string modelId, CancellationToken cancellationToken = default)
    {
        Validate(modelId);
        return await SileroVad.IsCachedAsync(CacheDirectory, cancellationToken)
               && await OnnxRuntimeArtifacts.IsAvailableOfflineAsync(SileroVad.ProviderOf(_options), cancellationToken);
    }

    /// <inheritdoc />
    public async Task<RemainingDownload> GetRemainingDownloadAsync(string modelId, CancellationToken cancellationToken = default)
    {
        Validate(modelId);
        var model = await SileroVad.IsCachedAsync(CacheDirectory, cancellationToken) ? 0 : SileroVad.DownloadSizeBytes;
        return new RemainingDownload(
            model, await OnnxRuntimeArtifacts.GetRemainingDownloadBytesAsync(SileroVad.ProviderOf(_options), cancellationToken));
    }

    /// <inheritdoc />
    public async Task DownloadAsync(string modelId, IProgress<DownloadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        Validate(modelId);
        await SileroVad.DownloadAsync(CacheDirectory, _options.DisableAutoDownload, progress, cancellationToken);
        await OnnxRuntimeArtifacts.DownloadAsync(SileroVad.ProviderOf(_options), progress, cancellationToken);
    }

    /// <inheritdoc />
    public bool Delete(string modelId)
    {
        Validate(modelId);
        return CacheManager.DeleteModel(CacheDirectory, SileroVad.Repo);
    }

    private static void Validate(string modelId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        if (!string.Equals(modelId, DefaultModelId, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException(
                $"The voice-activity kind has one model, '{DefaultModelId}'; '{modelId}' is not one.", nameof(modelId));
    }
}
