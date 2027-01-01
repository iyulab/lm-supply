using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace LMSupply.Synthesizer.Core;

/// <summary>A unit's symbol and its names. In the English one, <c>~</c> stands where the plural takes its s.</summary>
internal sealed record Unit(string Symbol, string English, string Korean);

/// <summary>
/// What the English and the Korean reader share about symbols: one way of writing each (full-width digits, one-character
/// units and fractions become plain ones), the units, and where a number, a fraction or a range is written. Turning them
/// into words is each language's own.
/// </summary>
internal static partial class WrittenSymbols
{
    /// <summary>A number without a sign: digits, with separators and a decimal part.</summary>
    public const string Number = @"(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:\.[0-9]+)?";

    /// <summary>Between the parts of a fraction that cannot be anything else (written ½, or with this slash).</summary>
    public const char FractionSlash = '⁄';

    // Symbols are matched with their case: 5 g is grams, 5G is not. Single capital letters are left to be named.
    private static readonly Unit[] UnitList =
    [
        new("kg", "kilogram~", "킬로그램"), new("g", "gram~", "그램"), new("mg", "milligram~", "밀리그램"),
        new("μg", "microgram~", "마이크로그램"), new("mcg", "microgram~", "마이크로그램"), new("ug", "microgram~", "마이크로그램"),
        new("ng", "nanogram~", "나노그램"), new("pg", "picogram~", "피코그램"),
        new("L", "liter~", "리터"), new("l", "liter~", "리터"), new("ℓ", "liter~", "리터"),
        new("dL", "deciliter~", "데시리터"), new("dl", "deciliter~", "데시리터"),
        new("mL", "milliliter~", "밀리리터"), new("ml", "milliliter~", "밀리리터"),
        new("μL", "microliter~", "마이크로리터"), new("μl", "microliter~", "마이크로리터"), new("uL", "microliter~", "마이크로리터"),
        new("km", "kilometer~", "킬로미터"), new("m", "meter~", "미터"), new("cm", "centimeter~", "센티미터"),
        new("mm", "millimeter~", "밀리미터"), new("μm", "micrometer~", "마이크로미터"), new("nm", "nanometer~", "나노미터"),
        new("km²", "square kilometer~", "제곱킬로미터"), new("m²", "square meter~", "제곱미터"),
        new("cm²", "square centimeter~", "제곱센티미터"), new("mm²", "square millimeter~", "제곱밀리미터"),
        new("m³", "cubic meter~", "세제곱미터"), new("cm³", "cubic centimeter~", "세제곱센티미터"),
        new("mm³", "cubic millimeter~", "세제곱밀리미터"),
        new("mol", "mole~", "몰"), new("mmol", "millimole~", "밀리몰"), new("μmol", "micromole~", "마이크로몰"),
        new("nmol", "nanomole~", "나노몰"), new("mmHg", "millimeter~ of mercury", "밀리미터머큐리"),
        new("°C", "degree~ Celsius", "도"), new("°F", "degree~ Fahrenheit", "도 에프"),
        new("cal", "calorie~", "칼로리"), new("kcal", "kilocalorie~", "킬로칼로리"),
        new("Hz", "hertz", "헤르츠"), new("kHz", "kilohertz", "킬로헤르츠"), new("MHz", "megahertz", "메가헤르츠"),
        new("GHz", "gigahertz", "기가헤르츠"), new("dB", "decibel~", "데시벨"),
        new("kW", "kilowatt~", "킬로와트"), new("kWh", "kilowatt hour~", "킬로와트시"),
        new("KB", "kilobyte~", "킬로바이트"), new("MB", "megabyte~", "메가바이트"), new("GB", "gigabyte~", "기가바이트"),
        new("TB", "terabyte~", "테라바이트"),
        new("h", "hour~", "시간"), new("min", "minute~", "분"),
    ];

    private static readonly Dictionary<string, Unit> Units = UnitList.ToDictionary(u => u.Symbol, StringComparer.Ordinal);

    private static readonly string UnitSymbol =
        "(?:" + string.Join('|', UnitList.Select(u => u.Symbol).OrderByDescending(s => s.Length)) + ")(?![A-Za-z0-9μ²³])";

    private static readonly (string Upper, string Lower, string English, string Korean)[] Greek =
    [
        ("Α", "α", "alpha", "알파"), ("Β", "β", "beta", "베타"), ("Γ", "γ", "gamma", "감마"), ("Δ", "δ", "delta", "델타"),
        ("Ε", "ε", "epsilon", "엡실론"), ("Ζ", "ζ", "zeta", "제타"), ("Η", "η", "eta", "에타"), ("Θ", "θ", "theta", "세타"),
        ("Ι", "ι", "iota", "요타"), ("Κ", "κ", "kappa", "카파"), ("Λ", "λ", "lambda", "람다"), ("Μ", "μ", "mu", "뮤"),
        ("Ν", "ν", "nu", "뉴"), ("Ξ", "ξ", "xi", "크사이"), ("Ο", "ο", "omicron", "오미크론"), ("Π", "π", "pi", "파이"),
        ("Ρ", "ρ", "rho", "로"), ("Σ", "σ", "sigma", "시그마"), ("Τ", "τ", "tau", "타우"), ("Υ", "υ", "upsilon", "입실론"),
        ("Φ", "φ", "phi", "파이"), ("Χ", "χ", "chi", "카이"), ("Ψ", "ψ", "psi", "프사이"), ("Ω", "ω", "omega", "오메가"),
    ];

    /// <summary>A unit after a number (one with μ or ° needs none), with what it is taken per: <c>mg/kg/day</c>.</summary>
    /// <remarks>The look ahead for a letter comes first: looking back for the number at each place of a long row of digits
    /// would take the square of its length.</remarks>
    public static readonly Regex UnitAfterNumber = new(
        $@"(?=\ ?[A-Za-zμ°ℓ])(?:(?<=(?<fraction>[/⁄])?(?<number>(?<![0-9.,]){Number}))(?<space>\ ?)(?<unit>{UnitSymbol})|(?<![A-Za-z0-9μ])(?<unit>(?=[μ°]){UnitSymbol}))" +
        $@"(?<per>(?:/(?:{UnitSymbol}|[A-Za-z]+(?![A-Za-z0-9μ])|[가-힣]+))*)",
        RegexOptions.CultureInvariant);

    /// <summary>
    /// Two numbers with a hyphen between them that is read «to»: the second is the larger and something is counted (a
    /// unit, a word), both are years, or the hyphen is an en dash. A code, a date, a telephone number, an address and a
    /// figure's number are none.
    /// </summary>
    private static readonly Regex HyphenRange = new(
        $@"(?<![0-9A-Za-z.,/⁄\-–])(?<from>{Number})(?<unit>\ ?(?:%|{UnitSymbol}))?\ ?(?<dash>[-–])\ ?(?<to>{Number})(?=\ ?%|\ ?{UnitSymbol}|(?!호|번지|번길)[가-힣]|\ [a-z]|(?<bare>(?![0-9\-–/⁄A-Za-z]|[.,][0-9])))",
        RegexOptions.CultureInvariant);

    [GeneratedRegex(@"(?:table|figure|fig\.?|section|chapter|no\.?|part|표|그림|제|절|장|식|부록)\ ?$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex NumberedThing { get; }

    [GeneratedRegex(@"[0-9][0-9.,]*[ ]?[\p{L}%°²³/]{0,8}\s*$", RegexOptions.CultureInvariant)]
    private static partial Regex EndsWithQuantity { get; }

    [GeneratedRegex(@"[ ]*~[ ]*(?=-?[0-9])", RegexOptions.CultureInvariant)]
    private static partial Regex TildeBeforeNumber { get; }

    /// <summary>A fraction, with the whole number before it: <c>1/2</c>, <c>1 1/3</c>. A date, a code or a ratio is none.</summary>
    [GeneratedRegex(
        @"(?<![0-9A-Za-z.,/⁄\-])(?:(?<whole>[1-9][0-9]{0,2})\ )?(?:(?<n>[1-9][0-9]{0,2})⁄(?<d>[1-9][0-9]{0,2})|(?<n>[1-9])/(?<d>[2-9]|10|100)(?<plain>))(?![0-9A-Za-z/⁄\-]|[.,][0-9])",
        RegexOptions.CultureInvariant)]
    private static partial Regex Fraction { get; }

    /// <summary>A slash before a number that made no fraction: it is named, so that 120/80 is not heard as 12080. «24/7» is said without.</summary>
    [GeneratedRegex(@"(?<=[\p{L}0-9%²³])[/⁄](?=[0-9])(?!(?<=(?<![0-9])24/)7(?![0-9]))", RegexOptions.CultureInvariant)]
    public static partial Regex SlashBeforeNumber { get; }

    /// <summary>A power written in superscripts after a number, or a square or cube after a letter standing alone.</summary>
    [GeneratedRegex(@"(?<=[0-9])(?<minus>⁻?)(?<power>[⁰¹²³⁴⁵⁶⁷⁸⁹]+)|(?<=(?<![\p{L}0-9])[A-Za-z])(?<power>[²³])", RegexOptions.CultureInvariant)]
    public static partial Regex Power { get; }

    [GeneratedRegex(@"(?<!\p{IsGreek})[Α-Ωα-ω](?!\p{IsGreek})", RegexOptions.CultureInvariant)]
    private static partial Regex LoneGreekLetter { get; }

    /// <summary>
    /// Writes each symbol one way. Every character without a plain form, and one nobody reads aloud, stays as it is, so
    /// that what is reported as left out is a character of the text.
    /// </summary>
    public static string Fold(string text)
    {
        var folded = new StringBuilder(text.Length);
        foreach (var c in text.Normalize(NormalizationForm.FormC))
        {
            switch (c)
            {
                case 'µ':
                    folded.Append('μ');
                    break;
                case '−' or '﹣':
                    folded.Append('-');
                    break;
                case '〜' or '∼' or '～' or '˜':
                    folded.Append('~');
                    break;
                case 'Ω':
                    folded.Append('Ω');
                    break;
                // ！ to ～, but for the ones no reader has words for.
                case >= '！' and <= '｝' when !"＂＃＊＼＾＿｜".Contains(c):
                    folded.Append((char)(c - '！' + '!'));
                    break;
                case >= '¼' and <= '¾' or >= '⅐' and <= '⅞':
                    if (folded.Length > 0 && char.IsAsciiDigit(folded[^1]))
                        folded.Append(' ');
                    folded.Append(Compatible(c));
                    break;
                // One-character units: ㎎, ㎡, ㏄, ℃.
                case >= '㍱' and <= '㏟' or '℃' or '℉':
                    folded.Append(Compatible(c).Replace('µ', 'μ').Replace('2', '²').Replace('3', '³').Replace('∕', '/'));
                    break;
                case >= '₀' and <= '₉':
                    folded.Append((char)(c - '₀' + '0'));
                    break;
                case >= 'Ⅰ' and <= 'Ⅻ':
                    folded.Append((c - 'Ⅰ' + 1).ToString(CultureInfo.InvariantCulture));
                    break;
                case >= 'ⅰ' and <= 'ⅻ':
                    folded.Append((c - 'ⅰ' + 1).ToString(CultureInfo.InvariantCulture));
                    break;
                case >= '①' and <= '⑳':
                    folded.Append((c - '①' + 1).ToString(CultureInfo.InvariantCulture)).Append(' ');
                    break;
                // The base letter of a letter with a diacritic (é); a letter of another script has none and stays.
                case > '\u007F' when char.IsLetter(c) && c.ToString().Normalize(NormalizationForm.FormD)[0] is var letter && char.IsAsciiLetter(letter):
                    folded.Append(letter);
                    break;
                default:
                    folded.Append(c);
                    break;
            }
        }

        return folded.ToString();
    }

    private static string Compatible(char c) => c.ToString().Normalize(NormalizationForm.FormKC);

    /// <summary>The names of a unit match: <paramref name="name"/> of each unit in it, joined by <paramref name="per"/>.</summary>
    public static string NameUnits(Match match, Func<Unit, string> first, Func<Unit, string> name, string per)
    {
        var words = new StringBuilder(first(Units[match.Groups["unit"].Value]));
        foreach (var part in match.Groups["per"].Value.Split('/', StringSplitOptions.RemoveEmptyEntries))
        {
            words.Append(' ').Append(per).Append(' ');
            words.Append(part switch
            {
                "s" => name(new Unit("s", "second~", "초")),
                _ => Units.TryGetValue(part, out var unit) ? name(unit) : part,
            });
        }

        return words.ToString();
    }

    /// <summary>
    /// Reads ranges and approximations: a tilde, or a hyphen that <see cref="HyphenRange"/> takes, becomes
    /// <paramref name="to"/>; a tilde before a number that follows no other (<c>~5 mg</c>) becomes <paramref name="about"/>.
    /// </summary>
    public static string ReadRanges(string text, string to, string about)
    {
        text = TildeBeforeNumber.Replace(text, tilde =>
        {
            var from = Math.Max(0, tilde.Index - 24);
            if (EndsWithQuantity.IsMatch(text[from..tilde.Index]))
                return to;
            var starts = tilde.Index == 0 || tilde.Value[0] == ' ' || "([,:\n\t".Contains(text[tilde.Index - 1]);
            return starts ? $" {about} " : tilde.Value;
        });

        return HyphenRange.Replace(text, range =>
        {
            var (from, second) = (range.Groups["from"].Value, range.Groups["to"].Value);
            var years = from.Length == 4 && second.Length == 4;
            var isRange = (years || range.Groups["dash"].Value == "–" || !range.Groups["bare"].Success)
                && !HasLeadingZero(from) && !HasLeadingZero(second)
                && !(from.Length == 3 && second.Length == 4) // a telephone number
                && Value(from) < Value(second)
                && !NumberedThing.IsMatch(text[Math.Max(0, range.Index - 12)..range.Index]);
            return isRange ? from + range.Groups["unit"].Value + to + second : range.Value;
        });
    }

    /// <summary>Replaces each fraction by <paramref name="say"/> of its whole number (or null), numerator and denominator.</summary>
    public static string ReadFractions(string text, Func<string?, int, int, string> say) => Fraction.Replace(text, match =>
    {
        var n = int.Parse(match.Groups["n"].Value, CultureInfo.InvariantCulture);
        var d = int.Parse(match.Groups["d"].Value, CultureInfo.InvariantCulture);
        // With a plain slash 7/5 is a date or a ratio.
        if (match.Groups["plain"].Success && n >= d)
            return match.Value;
        return say(match.Groups["whole"].Success ? match.Groups["whole"].Value : null, n, d);
    });

    /// <summary>The names of Greek letters that stand alone among other characters; a word in Greek stays as it is.</summary>
    public static string ReadGreekLetters(string text, bool korean) => LoneGreekLetter.Replace(text, match =>
    {
        var letter = Array.Find(Greek, g => g.Upper == match.Value || g.Lower == match.Value);
        return letter == default ? match.Value : korean ? letter.Korean : $" {letter.English} ";
    });

    /// <summary>The number a run of superscript digits writes.</summary>
    public static int PowerOf(Match match)
    {
        var value = 0;
        foreach (var c in match.Groups["power"].Value)
            value = Math.Min(9999, value * 10 + "⁰¹²³⁴⁵⁶⁷⁸⁹".IndexOf(c, StringComparison.Ordinal));
        return value;
    }

    private static bool HasLeadingZero(string number) => number.Length > 1 && number[0] == '0' && number[1] != '.';

    private static double Value(string number) => double.Parse(number, NumberStyles.Number, CultureInfo.InvariantCulture);
}
