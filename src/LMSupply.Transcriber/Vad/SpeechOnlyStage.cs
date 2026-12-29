using System.Diagnostics;

namespace LMSupply.Transcriber.Vad;

/// <summary>
/// Leaves out transcription segments that lie where nobody speaks (<see cref="TranscribeOptions.SpeechOnly"/>). Shared by
/// every transcriber backend: voice activity detection runs on the same samples, and a segment stays when it overlaps speech.
/// </summary>
internal sealed class SpeechOnlyStage : IAsyncDisposable
{
    // Both have to fail for a segment to go. The time alone would drop a short word, the share alone a sentence whose
    // segment was stamped to the end of its window.
    internal const double MinSpeechSeconds = 0.5;
    internal const double MinSpeechShare = 0.25;

    // Shorter than the detector's own default: a single short word must count as speech here.
    private static readonly VadOptions s_vadOptions = new() { MinSpeechDuration = TimeSpan.FromMilliseconds(100) };

    private readonly TranscriberOptions _options;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private VoiceActivityDetectorModel? _detector;

    public SpeechOnlyStage(TranscriberOptions options) => _options = options;

    /// <summary>The spans of <paramref name="samples"/> that hold speech; null when the options do not ask for the filter.</summary>
    public async Task<IReadOnlyList<SpeechSegment>?> DetectAsync(
        float[] samples, TranscribeOptions? options, CancellationToken cancellationToken)
    {
        if (options?.SpeechOnly != true)
            return null;

        var detector = await EnsureLoadedAsync(cancellationToken);
        return (await detector.DetectAsync(samples, s_vadOptions, cancellationToken)).Segments;
    }

    /// <summary>Whether <paramref name="segment"/> stays. Null <paramref name="speech"/> keeps every segment.</summary>
    public static bool Keeps(TranscriptionSegment segment, IReadOnlyList<SpeechSegment>? speech)
    {
        if (speech is null)
            return true;

        var overlap = 0.0;
        foreach (var span in speech)
            overlap += Math.Max(0, Math.Min(segment.End, span.End) - Math.Max(segment.Start, span.Start));

        if (overlap >= MinSpeechSeconds || (overlap > 0 && overlap >= MinSpeechShare * (segment.End - segment.Start)))
            return true;

        Trace.TraceInformation(
            $"[SpeechOnlyStage] Segment at {segment.Start:F2}-{segment.End:F2}s left out: {overlap:F2}s of it is speech.");
        return false;
    }

    private async Task<VoiceActivityDetectorModel> EnsureLoadedAsync(CancellationToken cancellationToken)
    {
        if (_detector is { } ready)
            return ready;
        await _gate.WaitAsync(cancellationToken);
        try
        {
            // On the CPU whatever the transcriber runs on: a GPU only adds a transfer per 32 ms window.
            return _detector ??= new VoiceActivityDetectorModel(await SileroVad.LoadAsync(
                new VoiceActivityDetectorOptions { CacheDirectory = _options.CacheDirectory, LogLevel = _options.LogLevel },
                _options.DisableAutoDownload,
                progress: null,
                cancellationToken));
        }
        finally
        {
            _gate.Release();
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (_detector is not null)
            await _detector.DisposeAsync();
        _gate.Dispose();
    }
}
