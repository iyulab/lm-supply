using System.Diagnostics;
using LMSupply.Core.Download;

namespace LMSupply.Embedder;

/// <summary>
/// The answer to <see cref="IEmbeddingModel.GetWeightsFingerprintAsync"/>: notes the weight files when the model is loaded,
/// reads them when first asked, and keeps the value.
/// </summary>
internal sealed class WeightsFingerprint
{
    private readonly ModelWeights? _weights;
    private string? _value;

    private WeightsFingerprint(ModelWeights? weights) => _weights = weights;

    /// <summary>Never fails a load: when the files cannot be determined the answer is <see langword="null"/>, and a warning is traced.</summary>
    public static WeightsFingerprint ForLoaded(string modelPath)
    {
        try
        {
            return new WeightsFingerprint(ModelWeights.Of(modelPath));
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            Trace.TraceWarning($"[LocalEmbedder.weights] No weights fingerprint for '{modelPath}': {ex.Message}");
            return new WeightsFingerprint(null);
        }
    }

    public async Task<string?> GetAsync(CancellationToken cancellationToken)
    {
        if (_value is null && _weights is not null)
            _value = await _weights.FingerprintAsync(cancellationToken).ConfigureAwait(false);
        return _value;
    }
}
