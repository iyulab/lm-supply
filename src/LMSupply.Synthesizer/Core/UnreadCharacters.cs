using System.Globalization;
using System.Text;

namespace LMSupply.Synthesizer.Core;

/// <summary>Text as phonemes, one string per sentence, and for each sentence the characters of the text it leaves out.</summary>
internal sealed record PhonemizedText(IReadOnlyList<string> Sentences, IReadOnlyList<string> Unread);

/// <summary>A phonemizer of this package that reads text, and so knows which characters it did not read.</summary>
internal interface ITextReader
{
    PhonemizedText Read(string text);
}

/// <summary>
/// Collects the characters a reader comes across and has no words for, sentence by sentence. Marks that are not said by
/// anybody who reads aloud (quotation marks, brackets, bullets, a joining hyphen) are not among them.
/// </summary>
internal sealed class UnreadCharacters
{
    // A slash is here for the one between two words («and/or»): where it says something it became a word before.
    private const string Silent = "'\"`´‘’‚‛“”„‟«»‹›「」『』《》〈〉()[]{}【】〔〕（）-‐‑‒–—―/·•‣◦▪・ㆍ※";

    private readonly List<string> _sentences = [];
    private readonly List<Rune> _current = [];

    /// <summary>The characters left out of each sentence that was kept, each once, in the order they first appear.</summary>
    public IReadOnlyList<string> Sentences => _sentences;

    /// <summary>Takes the character at <paramref name="at"/>, which the reader has no words for; returns its length.</summary>
    public int Add(ReadOnlySpan<char> text, int at)
    {
        if (Rune.DecodeFromUtf16(text[at..], out var rune, out var length) != System.Buffers.OperationStatus.Done)
            return 1;

        if (!IsSilent(rune) && !_current.Contains(rune))
            _current.Add(rune);
        return length;
    }

    /// <summary>
    /// Ends a sentence. What was left out of one that is not <paramref name="kept"/>, because nothing of it can be said,
    /// goes to the next kept one, or to the last when none follows.
    /// </summary>
    public void EndSentence(bool kept)
    {
        if (!kept)
            return;
        _sentences.Add(string.Concat(_current));
        _current.Clear();
    }

    public void EndText()
    {
        if (_current.Count > 0 && _sentences.Count > 0)
            _sentences[^1] = Union([_sentences[^1], string.Concat(_current)]);
        _current.Clear();
    }

    /// <summary>The characters of all <paramref name="parts"/>, each once.</summary>
    public static string Union(IEnumerable<string> parts) =>
        string.Concat(parts.SelectMany(part => part.EnumerateRunes()).Distinct());

    private static bool IsSilent(Rune rune) =>
        Rune.IsWhiteSpace(rune)
        || Rune.GetUnicodeCategory(rune) is UnicodeCategory.Control or UnicodeCategory.Format
            or UnicodeCategory.NonSpacingMark or UnicodeCategory.EnclosingMark
        || (rune.IsBmp && Silent.Contains((char)rune.Value));
}
