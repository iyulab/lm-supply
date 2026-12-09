namespace LMSupply.Transcriber.Internal;

/// <summary>
/// Recognises Whisper's annotations of what it heard that is not speech: a bracketed or parenthesised note
/// (<c>[BLANK_AUDIO]</c>, <c>[Music]</c>, <c>(applause)</c>, full-width <c>（拍手）</c>) or music notes
/// (<c>♪</c>). Whisper learned them from subtitles, so their wording follows the language and is not a closed list;
/// what is fixed is the shape — a segment made of nothing else.
/// </summary>
internal static class NonSpeechAnnotation
{
    /// <summary>True when <paramref name="text"/> holds at least one annotation and nothing outside them.</summary>
    public static bool IsAnnotation(string text)
    {
        var any = false;
        var i = 0;
        while (i < text.Length)
        {
            var c = text[i];
            if (char.IsWhiteSpace(c))
            {
                i++;
                continue;
            }

            if (c is '♪' or '♫' or '♬')
            {
                any = true;
                i++;
                continue;
            }

            var close = c switch { '[' => ']', '(' => ')', '（' => '）', _ => '\0' };
            if (close == '\0')
                return false;

            var end = text.IndexOf(close, i + 1);
            if (end < 0)
                return false;

            any = true;
            i = end + 1;
        }

        return any;
    }

    /// <summary>The transcript of <paramref name="segments"/>: their text joined, without annotations unless <paramref name="options"/> keeps them.</summary>
    public static string JoinText(IEnumerable<TranscriptionSegment> segments, TranscribeOptions? options)
    {
        var keep = options?.KeepNonSpeechAnnotations == true;
        return string.Join(" ", segments.Where(s => keep || !s.IsNonSpeech).Select(s => s.Text)).Trim();
    }
}
