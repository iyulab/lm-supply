using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using LMSupply.Synthesizer.Core.English;
using LMSupply.Synthesizer.Core.Korean;

namespace LMSupply.Synthesizer.Core.Supertonic;

/// <summary>
/// Turns text into what a Supertonic model takes: pieces of text short enough for one run, and the ids of their characters.
/// The model reads text itself, in the language it is told; figures, units and signs it reads badly are written out first
/// for Korean and English, where the package knows their words.
/// </summary>
internal sealed partial class SupertonicText(int[] idOfCharacter)
{
    /// <summary>The language of a text in none of the others, or of one nobody named.</summary>
    public const string UnknownLanguage = "na";

    private static readonly HashSet<string> Languages =
    [
        "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv",
        "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", UnknownLanguage,
    ];

    // The lengths the model's own pipeline gives one run.
    private const int MaxLength = 300;
    private const int MaxLengthKorean = 120;

    private const string SentenceEnds = ".!?…。！？";
    private const string ClosingMarks = ".!?;:,'\")]}…。」』】〉》›»";

    /// <summary>
    /// The model's code for <paramref name="language"/> (a code, or a tag with a region), or the one the script of
    /// <paramref name="text"/> tells when it is null.
    /// </summary>
    /// <exception cref="NotSupportedException">The model does not speak the language.</exception>
    public static string ResolveLanguage(string? language, string text)
    {
        if (string.IsNullOrWhiteSpace(language))
        {
            if (text.Any(c => Syllable.IsSyllable(c)))
                return "ko";
            return text.Any(c => c is >= '\u3040' and <= '\u30FF') ? "ja" : UnknownLanguage;
        }

        var code = language.Trim().Split('-', '_')[0].ToLowerInvariant();
        return Languages.Contains(code)
            ? code
            : throw new NotSupportedException(
                $"The voice does not speak '{language}'. It speaks: {string.Join(", ", Languages.Where(l => l != UnknownLanguage))}.");
    }

    /// <summary>The pieces of <paramref name="text"/> to say one after another, and the characters each leaves out.</summary>
    public PhonemizedText Read(string text, string language)
    {
        var max = language == "ko" ? MaxLengthKorean : MaxLength;
        var unread = new UnreadCharacters();
        var pieces = new List<string>();
        var spelled = language switch
        {
            "ko" => KoreanText.Spell(text),
            "en" => EnglishSymbols.Expand(text),
            _ => text,
        };

        foreach (var paragraph in spelled.Split(['\n', '\r'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var piece = new StringBuilder();
            foreach (var part in Sentences(paragraph).SelectMany(s => Shorten(s, max)))
            {
                if (piece.Length > 0 && piece.Length + 1 + part.Length > max)
                    EndPiece(piece);
                if (piece.Length > 0)
                    piece.Append(' ');
                piece.Append(part);
            }
            EndPiece(piece);
        }

        unread.EndText();
        return new PhonemizedText(pieces, unread.Sentences);

        void EndPiece(StringBuilder piece)
        {
            var clean = Clean(piece.ToString(), unread);
            var kept = clean.Any(char.IsLetterOrDigit);
            unread.EndSentence(kept);
            if (kept)
                pieces.Add(clean);
            piece.Clear();
        }
    }

    /// <summary>
    /// The ids of a piece as the model takes them: decomposed, closed by a mark, between the tags of its language.
    /// <paramref name="unknown"/> lists the characters the model has no id for; they are left out.
    /// </summary>
    public long[] Encode(string piece, string language, out string unknown)
    {
        var missing = new List<Rune>();
        var body = new StringBuilder();
        foreach (var rune in piece.Normalize(NormalizationForm.FormC).EnumerateRunes())
        {
            if (TryDecompose(rune, out var characters))
                body.Append(characters);
            else if (!missing.Contains(rune))
                missing.Add(rune);
        }

        unknown = string.Concat(missing);
        var said = body.ToString().Trim();
        if (!said.Any(c => char.IsLetterOrDigit(c)))
            return [];
        if (!ClosingMarks.Contains(said[^1]))
            said += ".";
        return [.. $"<{language}>{said}</{language}>".Select(c => (long)idOfCharacter[c])];
    }

    // Writes the marks the model was not trained on as the ones it was, and takes out what it has no id for.
    private string Clean(string text, UnreadCharacters unread)
    {
        text = text.Replace("@", " at ", StringComparison.Ordinal);
        var clean = new StringBuilder(text.Length);
        for (var i = 0; i < text.Length;)
        {
            var c = text[i];
            if (Plain(c) is { } plain)
            {
                clean.Append(plain);
                i++;
            }
            else if (Rune.TryGetRuneAt(text, i, out var rune) && TryDecompose(rune, out _))
            {
                clean.Append(c);
                i++;
            }
            else
            {
                i += unread.Add(text, i);
                clean.Append(' ');
            }
        }

        text = SpaceBeforeMark.Replace(clean.ToString(), "$1");
        text = RepeatedQuote.Replace(text, "$1");
        return Spaces.Replace(text, " ").Trim();
    }

    private static char? Plain(char c) => c switch
    {
        '–' or '‑' or '—' => '-',
        '“' or '”' => '"',
        '‘' or '’' or '´' or '`' => '\'',
        '¯' or '_' or '[' or ']' or '|' or '/' or '#' or '→' or '←' or '♥' or '☆' or '♡' or '©' or '\\' => ' ',
        _ => char.IsWhiteSpace(c) ? ' ' : null,
    };

    private bool TryDecompose(Rune rune, out string characters)
    {
        characters = rune.ToString();
        if (!rune.IsBmp)
            return false;
        characters = characters.Normalize(NormalizationForm.FormKD);
        return characters.All(c => c < idOfCharacter.Length && idOfCharacter[c] >= 0);
    }

    private static IEnumerable<string> Sentences(string text)
    {
        var start = 0;
        for (var i = 0; i < text.Length; i++)
        {
            if (!SentenceEnds.Contains(text[i]))
                continue;
            // A full-width mark ends a sentence by itself, a point only before a space: 3.5 and e.g. hold together.
            var wide = text[i] is '。' or '！' or '？';
            if (i + 1 < text.Length && !wide && !char.IsWhiteSpace(text[i + 1]))
                continue;
            if (text[i] == '.' && Abbreviation.IsMatch(text.AsSpan(start, i + 1 - start)))
                continue;
            yield return text[start..(i + 1)].Trim();
            start = i + 1;
        }

        if (start < text.Length && text[start..].Trim() is { Length: > 0 } rest)
            yield return rest;
    }

    // A sentence too long for one run is parted after a clause mark, or else at a space, or else where it is full.
    private static IEnumerable<string> Shorten(string sentence, int max)
    {
        while (sentence.Length > max)
        {
            var at = sentence.LastIndexOfAny([',', ';', ':', '、', '，'], max - 1) + 1;
            if (at < max / 3)
                at = sentence.LastIndexOf(' ', max - 1);
            if (at < max / 3)
                at = char.IsHighSurrogate(sentence[max - 1]) ? max - 1 : max;
            yield return sentence[..at].Trim();
            sentence = sentence[at..].Trim();
        }

        if (sentence.Length > 0)
            yield return sentence;
    }

    [GeneratedRegex(@"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|Ph\.D|etc|e\.g|i\.e|vs|Inc|Ltd|Co|Corp|St|Ave|Blvd)|(?<![\p{L}\p{N}])[A-Z])\.$", RegexOptions.CultureInvariant)]
    private static partial Regex Abbreviation { get; }

    [GeneratedRegex(@"\s+([,.!?;:'])", RegexOptions.CultureInvariant)]
    private static partial Regex SpaceBeforeMark { get; }

    [GeneratedRegex(@"([""'])\1+", RegexOptions.CultureInvariant)]
    private static partial Regex RepeatedQuote { get; }

    [GeneratedRegex(@"\s+", RegexOptions.CultureInvariant)]
    private static partial Regex Spaces { get; }
}
