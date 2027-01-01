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

    // A short answer («No.») fails both: its segment is stamped longer than the word, and the detector hears only the vowel
    // of it. So a segment also stays when the speech around it is long enough to say what it says. The detector's spans
    // are widened by what it cuts off a word, and a letter takes about 0.06 s, a syllable block or an ideograph twice that.
    // The text is what keeps the margin from letting back in a whole sentence written over the end of a word.
    internal const double SpanMarginSeconds = 0.25;
    internal const double SecondsPerLetter = 0.06;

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

        var overlap = Overlap(segment, speech, margin: 0);
        if (overlap >= MinSpeechSeconds || (overlap > 0 && overlap >= MinSpeechShare * (segment.End - segment.Start)))
            return true;

        var needed = SecondsToSay(segment.Text);
        if (needed > 0 && !segment.IsNonSpeech && Overlap(segment, speech, SpanMarginSeconds) >= needed)
            return true;

        Trace.TraceInformation(
            $"[SpeechOnlyStage] Segment at {segment.Start:F2}-{segment.End:F2}s left out: {overlap:F2}s of it is speech.");
        return false;
    }

    /// <summary>Seconds of <paramref name="segment"/> inside the spans, each widened by <paramref name="margin"/> on both sides.</summary>
    private static double Overlap(TranscriptionSegment segment, IReadOnlyList<SpeechSegment> speech, double margin)
    {
        var overlap = 0.0;
        var covered = double.NegativeInfinity;
        foreach (var span in speech)
        {
            // Widened spans can run into each other: count what they share once.
            var start = Math.Max(span.Start - margin, covered);
            var end = span.End + margin;
            overlap += Math.Max(0, Math.Min(segment.End, end) - Math.Max(segment.Start, start));
            covered = Math.Max(covered, end);
        }

        return overlap;
    }

    private static double SecondsToSay(string text)
    {
        var letters = 0;
        foreach (var c in text)
        {
            if (char.IsLetterOrDigit(c))
                letters += c is >= '\u3040' and <= '\u30FF' or >= '\u3400' and <= '\u9FFF' or >= '\uAC00' and <= '\uD7A3' ? 2 : 1;
        }

        return letters * SecondsPerLetter;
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
