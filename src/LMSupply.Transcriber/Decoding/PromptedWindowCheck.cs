namespace LMSupply.Transcriber.Decoding;

/// <summary>
/// Whether a window decoded with <see cref="TranscribeOptions.InitialPrompt"/> left speech out.
/// </summary>
/// <remarks>
/// After a prompt, which holds no timestamps, the model may stop following the audio's clock and close a segment well
/// after the words it wrote for it. What was said in between is in no segment, and the next window starts behind it.
/// Neither the times nor the text of such a segment differ from a slow speaker's, so every prompted window is decoded a
/// second time without the prompt, and the two are compared.
/// </remarks>
internal static class PromptedWindowCheck
{
    /// <summary>Fewer letters and digits than this are a difference in wording or spelling, not a missing sentence.</summary>
    internal const int MinMissingCharacters = 10;

    /// <summary>The same, as a share of what the prompted decode wrote.</summary>
    internal const double MinMissingShare = 0.1;

    /// <summary>How far before the end of the prompted text a segment has to start to be compared with it, in seconds.</summary>
    internal const double MinOverlapSeconds = 1.0;

    private const double WholeSecondTolerance = 0.005;

    /// <summary>Whether a timestamp token closed one of the window's segments on a whole second.</summary>
    internal static bool ClosesOnAWholeSecond(DecodingResult prompted)
        => prompted.Segments.Take(prompted.ClosedSegmentCount)
            .Any(s => s.End > 0 && Math.Abs(s.End - Math.Round(s.End)) < WholeSecondTolerance);

    /// <summary>
    /// Whether the transcript takes <paramref name="plain"/>, the same window decoded without the prompt, instead of
    /// <paramref name="prompted"/>.
    /// </summary>
    /// <param name="prompted">The window decoded with the prompt.</param>
    /// <param name="plain">The same window decoded without it.</param>
    /// <param name="moreFollows">Whether audio follows the window.</param>
    /// <param name="compressionThreshold">Above this compression ratio the plain text repeats itself: more of it is not more speech.</param>
    internal static bool PlainIsNeeded(DecodingResult prompted, DecodingResult plain, bool moreFollows, float compressionThreshold)
    {
        if (plain.CompressionRatio > compressionThreshold)
        {
            return false;
        }

        // Without a timestamp it is unknown where the prompted text stopped. The window would count as used to its end, and
        // the sentence the end cut through would be lost.
        if (moreFollows && prompted.LastClosedSegmentEnd is null)
        {
            return plain.LastClosedSegmentEnd is not null;
        }

        return LeftSpeechOut(prompted, plain, moreFollows);
    }

    /// <summary>
    /// Whether <paramref name="plain"/>, the same window without the prompt, holds clearly more text over the time the
    /// prompted decode accounts for: up to its last closed segment's end, or the whole window when it is the last one.
    /// </summary>
    /// <param name="prompted">The window decoded with the prompt.</param>
    /// <param name="plain">The same window decoded without it.</param>
    /// <param name="moreFollows">
    /// Whether audio follows the window. Only closed segments are kept then, and the next window starts at the last one's end.
    /// </param>
    internal static bool LeftSpeechOut(DecodingResult prompted, DecodingResult plain, bool moreFollows)
    {
        var kept = moreFollows ? prompted.Segments.Take(prompted.ClosedSegmentCount).ToList() : prompted.Segments;
        if (kept.Count == 0 || (moreFollows && plain.LastClosedSegmentEnd is null))
        {
            return false;
        }

        // Nothing reads the last window's rest again, so text after the prompted end is missing there too.
        var end = moreFollows ? kept[^1].End : double.PositiveInfinity;
        var written = kept.Sum(s => Characters(s.Text));
        var heard = plain.Segments.Where(s => s.Start <= end - MinOverlapSeconds).Sum(s => Characters(s.Text));
        return heard - written >= Math.Max(MinMissingCharacters, written * MinMissingShare);
    }

    private static int Characters(string text) => text.Count(char.IsLetterOrDigit);
}
