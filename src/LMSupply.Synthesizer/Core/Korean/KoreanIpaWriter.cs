using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Text;

namespace LMSupply.Synthesizer.Core.Korean;

/// <summary>
/// Writes pronounced syllables as the IPA a Korean voice trained on eSpeak NG phonemes takes, in symbols the voice has an
/// id for.
/// </summary>
/// <remarks>
/// A voice says well only what it was trained on, so the symbols follow the notation eSpeak NG writes Korean in, each kept
/// because the voice is heard to say sentences better with it (Whisper transcripts): ㅏ is <c>ɐ</c>; a tense consonant is
/// its lax one with a hyphen (<c>k-</c>), an aspirated one with an h (<c>kh</c>); ㄱ is <c>ɡ</c> where a word starts and
/// <c>q</c> within it; ㄷ, ㅂ and ㅈ are voiced between voiced sounds (<c>d b dʑ</c>); ㄹ is a tap before a vowel and
/// <c>ɫ</c> at the end of a syllable, two of them one <c>l</c>; the first syllable of a word carries the primary stress
/// and every second one after it a secondary.
/// </remarks>
internal sealed class KoreanIpaWriter
{
    // Marks a voice can do without: they are left out where it has no id for them.
    private const string Optional = ",;:.?!";

    // Every symbol the writer uses, but the optional marks.
    private const string Inventory = " ɐɛʌeouɯijw kqɡtdpbsʃɕʑhnmŋlɫɾ-ˈˌ";

    private readonly HashSet<char> _missingOptional = [];

    /// <param name="hasSymbol">Whether the voice has an id for a symbol (a Unicode code point).</param>
    /// <param name="voiceName">The voice, for the message when it cannot be written for.</param>
    /// <exception cref="NotSupportedException">The voice has no id for a symbol of Korean as this writer writes it.</exception>
    public KoreanIpaWriter(Func<int, bool> hasSymbol, string voiceName)
    {
        var missing = new StringBuilder();
        foreach (var symbol in Inventory.Where(symbol => !hasSymbol(symbol)))
            missing.Append(missing.Length > 0 ? ", " : string.Empty).Append(CultureInfo.InvariantCulture, $"U+{(int)symbol:X4}");
        if (missing.Length > 0)
            ThrowUnwritable(voiceName, missing);

        foreach (var mark in Optional.Where(mark => !hasSymbol(mark)))
            _missingOptional.Add(mark);
    }

    [DoesNotReturn]
    private static void ThrowUnwritable(string voiceName, StringBuilder missing) =>
        throw new NotSupportedException(
            $"The voice '{voiceName}' declares Korean phonemes, but its phoneme_id_map has no id for {missing}. " +
            "The built-in Korean phonemizer cannot write for it. Set SynthesizerOptions.Phonemizer to an IPhonemizer " +
            "for this voice, or pass phonemes to SynthesizePhonemesAsync.");

    /// <summary>Appends a pause, if the voice has an id for the mark that makes it.</summary>
    public void WritePause(char mark, StringBuilder ipa)
    {
        if (!_missingOptional.Contains(mark))
            ipa.Append(mark);
    }

    /// <summary>Appends one pronounced word.</summary>
    public static void WriteWord(IReadOnlyList<Syllable> word, StringBuilder ipa)
    {
        for (var i = 0; i < word.Count; i++)
        {
            // What comes before this syllable's initial: nothing at the start of the word, else the previous final.
            var before = i == 0 ? (char?)null : word[i - 1].Coda;
            var liquidNext = i + 1 < word.Count && word[i + 1].Onset == 'ㄹ';

            ipa.Append(Onset(word[i].Onset, before));

            // The stress mark stands before the vowel itself, after the glide of a diphthong that begins with one.
            var vowel = Vowel(word[i].Vowel);
            var glide = vowel[0] is 'j' or 'w' ? 1 : 0;
            ipa.Append(vowel, 0, glide);
            if (i % 2 == 0)
                ipa.Append(i == 0 ? 'ˈ' : 'ˌ');
            ipa.Append(vowel, glide, vowel.Length - glide);
            ipa.Append(Coda(word[i].Coda, liquidNext));
        }
    }

    // The methods that hold IPA literals do not throw themselves: operational text is scanned method by method.
    private static string NotA(string kind, char jamo) =>
        throw new InvalidOperationException($"{jamo} is not a {kind}.");

    private static string Onset(char onset, char? before)
    {
        var afterStop = before is 'ㄱ' or 'ㄷ' or 'ㅂ';
        var voiced = before is not null && !afterStop;
        return onset switch
        {
            'ㄱ' => before is null ? "ɡ" : "q",
            'ㄲ' => afterStop ? "k-" : "q-",
            'ㄴ' => "n",
            'ㄷ' => voiced ? "d" : "t",
            'ㄸ' => "t-",
            'ㄹ' => before == 'ㄹ' ? "" : "ɾ", // the l of the final before it is both
            'ㅁ' => "m",
            'ㅂ' => voiced ? "b" : "p",
            'ㅃ' => "p-",
            'ㅅ' => "s",
            'ㅆ' => "s-",
            'ㅇ' => "",
            'ㅈ' => voiced ? "dʑ" : "tɕ",
            'ㅉ' => "tɕ",
            'ㅊ' => "tʃh",
            'ㅋ' => "kh",
            'ㅌ' => "th",
            'ㅍ' => "ph",
            'ㅎ' => "h",
            _ => NotA("initial consonant", onset),
        };
    }

    private static string Vowel(char vowel) => vowel switch
    {
        'ㅏ' => "ɐ",
        'ㅐ' => "ɛ",
        'ㅑ' => "jɐ",
        'ㅒ' => "jɛ",
        'ㅓ' => "ʌ",
        'ㅔ' => "e",
        'ㅕ' => "jʌ",
        'ㅖ' => "je",
        'ㅗ' => "o",
        'ㅘ' => "wɐ",
        'ㅙ' => "wɛ",
        'ㅚ' => "we",
        'ㅛ' => "jo",
        'ㅜ' => "u",
        'ㅝ' => "wʌ",
        'ㅞ' => "we",
        'ㅟ' => "wi",
        'ㅠ' => "ju",
        'ㅡ' => "ɯ",
        'ㅢ' => "ɯj",
        'ㅣ' => "i",
        _ => NotA("vowel", vowel),
    };

    // A pronounced syllable ends in one of seven sounds (or none).
    private static string Coda(char coda, bool liquidNext) => coda switch
    {
        Syllable.None => "",
        'ㄱ' => "q",
        'ㄴ' => "n",
        'ㄷ' => "t",
        'ㄹ' => liquidNext ? "l" : "ɫ",
        'ㅁ' => "m",
        'ㅂ' => "p",
        'ㅇ' => "ŋ",
        _ => NotA("final sound", coda),
    };
}
