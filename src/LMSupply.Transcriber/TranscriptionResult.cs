namespace LMSupply.Transcriber;

/// <summary>
/// Represents the result of a transcription operation.
/// </summary>
public sealed class TranscriptionResult
{
    /// <summary>
    /// Gets the full transcribed text.
    /// </summary>
    public required string Text { get; init; }

    /// <summary>
    /// Gets the detected or specified language code.
    /// </summary>
    public required string Language { get; init; }

    /// <summary>
    /// Gets the language detection probability (0-1).
    /// </summary>
    public float? LanguageProbability { get; init; }

    /// <summary>
    /// Gets the transcription segments with timestamps.
    /// </summary>
    public IReadOnlyList<TranscriptionSegment> Segments { get; init; } = [];

    /// <summary>
    /// Gets the segments <see cref="TranscribeOptions.SpeechOnly"/> left out of <see cref="Segments"/> and <see cref="Text"/>,
    /// in time order, with an <see cref="TranscriptionSegment.Id"/> of their own from 0. Empty when the option is off or
    /// nothing was left out. A sentence spoken too quietly for the detector is here, so a caller can show or count what is missing.
    /// </summary>
    public IReadOnlyList<TranscriptionSegment> LeftOutSegments { get; init; } = [];

    /// <summary>
    /// Gets the total audio duration in seconds.
    /// </summary>
    public double? DurationSeconds { get; init; }

    /// <summary>
    /// Gets the inference time in milliseconds.
    /// </summary>
    public double? InferenceTimeMs { get; init; }

    /// <summary>
    /// Gets the real-time factor (audio duration / processing time).
    /// Values greater than 1 indicate faster-than-real-time processing.
    /// </summary>
    public double? RealTimeFactor => DurationSeconds.HasValue && InferenceTimeMs.HasValue
        ? DurationSeconds.Value / (InferenceTimeMs.Value / 1000.0)
        : null;
}

/// <summary>
/// Represents a segment of transcribed audio with timestamps.
/// </summary>
public sealed class TranscriptionSegment
{
    /// <summary>
    /// Gets the segment index (0-based).
    /// </summary>
    public int Id { get; init; }

    /// <summary>
    /// Gets the start time in seconds from the start of the transcribed audio. Times are absolute across
    /// the whole input: segments of later 30-second windows are shifted by where their window starts.
    /// </summary>
    public double Start { get; init; }

    /// <summary>
    /// Gets the end time in seconds.
    /// <para>
    /// With <see cref="TranscribeOptions.WordTimestamps"/> the model places segment boundaries, and
    /// <see cref="End"/> is where the segment's speech stops. In the default mode (no timestamps) each
    /// 30-second window yields one segment that ends at the end of that window's audio — it says where
    /// the window stops, not where the speech in it stops. Ask for timestamps when you need that.
    /// </para>
    /// </summary>
    public double End { get; init; }

    /// <summary>
    /// Gets the transcribed text for this segment.
    /// </summary>
    public required string Text { get; init; }

    /// <summary>
    /// Gets the average log probability of the tokens.
    /// </summary>
    public float? AvgLogProb { get; init; }

    /// <summary>
    /// Gets the probability that the window this segment was decoded from (up to 30 seconds) contains no speech, or null when
    /// the model does not give one.
    /// </summary>
    public float? NoSpeechProb { get; init; }

    /// <summary>
    /// Gets the compression ratio of the segment.
    /// </summary>
    public float? CompressionRatio { get; init; }

    /// <summary>
    /// Gets word-level timestamps if available.
    /// <para>
    /// <b>Note:</b> Currently always null. Word-level timestamps require
    /// cross-attention alignment with DTW which is not yet implemented.
    /// Use segment-level Start/End timestamps instead.
    /// </para>
    /// </summary>
    public IReadOnlyList<WordTimestamp>? Words { get; init; }

    /// <summary>
    /// Gets the speaker of this segment when <see cref="TranscribeOptions.Diarize"/> was set: a label stable within
    /// one recording, numbered in speaking order (<c>"S1"</c>, <c>"S2"</c>, …). It names a voice, not a person —
    /// mapping labels to names is the caller's. Null when diarization was not requested, or when no speaker was
    /// found in the recording.
    /// </summary>
    public string? Speaker { get; init; }

    /// <summary>
    /// Gets whether this segment is an annotation of something heard that is not speech rather than words — Whisper's
    /// <c>[BLANK_AUDIO]</c>, <c>[Music]</c>, <c>(applause)</c> or <c>♪</c>: its whole text is bracketed or parenthesised
    /// notes or music notes. Such segments are left out of <see cref="TranscriptionResult.Text"/> unless
    /// <see cref="TranscribeOptions.KeepNonSpeechAnnotations"/> is set; they stay in <see cref="TranscriptionResult.Segments"/>
    /// so their timing is kept.
    /// </summary>
    public bool IsNonSpeech => Internal.NonSpeechAnnotation.IsAnnotation(Text);

    /// <summary>
    /// Gets the duration of this segment in seconds.
    /// </summary>
    public double Duration => End - Start;

    /// <inheritdoc/>
    public override string ToString() => Speaker is null
        ? $"[{TimeSpan.FromSeconds(Start):mm\\:ss\\.ff} --> {TimeSpan.FromSeconds(End):mm\\:ss\\.ff}] {Text}"
        : $"[{TimeSpan.FromSeconds(Start):mm\\:ss\\.ff} --> {TimeSpan.FromSeconds(End):mm\\:ss\\.ff}] {Speaker}: {Text}";
}

/// <summary>
/// Represents a word with its timestamp.
/// </summary>
public sealed class WordTimestamp
{
    /// <summary>
    /// Gets the word text.
    /// </summary>
    public required string Word { get; init; }

    /// <summary>
    /// Gets the start time in seconds.
    /// </summary>
    public double Start { get; init; }

    /// <summary>
    /// Gets the end time in seconds.
    /// </summary>
    public double End { get; init; }

    /// <summary>
    /// Gets the probability of this word.
    /// </summary>
    public float? Probability { get; init; }
}
