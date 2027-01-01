using System.Globalization;
using System.Text.RegularExpressions;

namespace LMSupply.Synthesizer.Core.English;

/// <summary>
/// Writes out the symbols English says in words: <c>100 μg</c> is 100 micrograms, <c>1/2</c> a half, <c>1-2 tablets</c>
/// 1 to 2 tablets. Figures stay figures; the reader says them.
/// </summary>
internal static partial class EnglishSymbols
{
    private static readonly Regex Comparison = new(
        $@"(?:(?<sign>>=|<=|[<>])(?=\ ?-?\$?[0-9])|(?<=\ )(?<sign>[<>])(?=\ ))", RegexOptions.CultureInvariant);

    private static readonly Regex Currency = new(
        $@"(?<sign>[€£₩￦])\ ?(?<amount>{WrittenSymbols.Number}(?:\ (?:thousand|million|billion|trillion)\b)?)", RegexOptions.CultureInvariant);

    public static string Expand(string text)
    {
        var expanded = Comparison.Replace(WrittenSymbols.Fold(text), m => m.Groups["sign"].Value switch
        {
            ">" => " greater than ",
            "<" => " less than ",
            ">=" => "≥",
            _ => "≤",
        });
        expanded = Currency.Replace(expanded, m => m.Groups["amount"].Value + (m.Groups["sign"].Value, m.Groups["amount"].Value) switch
        {
            ("€", "1") => " euro",
            ("€", _) => " euros",
            ("£", "1") => " pound",
            ("£", _) => " pounds",
            _ => " won",
        });
        expanded = WrittenSymbols.ReadRanges(expanded, " to ", "about");
        expanded = WrittenSymbols.UnitAfterNumber.Replace(expanded, m =>
        {
            // One milligram, half a milligram, two milligrams; what it is taken per is always one.
            var one = m.Groups["number"].Value is "1" or "" || m.Groups["fraction"].Success;
            return " " + WrittenSymbols.NameUnits(m, unit => one ? One(unit) : unit.English.Replace("~", "s", StringComparison.Ordinal), One, "per");
        });
        expanded = WrittenSymbols.ReadFractions(expanded, (whole, n, d) => (whole is null ? "" : $"{whole} and ") + Fraction(n, d));
        expanded = WrittenSymbols.SlashBeforeNumber.Replace(expanded, " slash ");
        expanded = WrittenSymbols.Power.Replace(expanded, m => (WrittenSymbols.PowerOf(m), m.Groups["minus"].Length > 0) switch
        {
            (2, false) => " squared",
            (3, false) => " cubed",
            (var power, false) => $" to the power of {power}",
            (var power, true) => $" to the power of minus {power}",
        });
        expanded = WrittenSymbols.ReadGreekLetters(expanded, korean: false);

        // The reader tells a text in capitals from one with initialisms by its lower-case letters: add none to it.
        return text.Any(char.IsLower) ? expanded : expanded.ToUpperInvariant();
    }

    /// <summary>The words a symbol is said as wherever it stands, or null when it has none.</summary>
    public static string[]? Name(char symbol) => symbol switch
    {
        '&' => ["and"],
        '@' => ["at"],
        '+' => ["plus"],
        '=' => ["equals"],
        '%' => ["percent"],
        '‰' => ["per", "thousand"],
        '°' => ["degrees"],
        '±' => ["plus", "or", "minus"],
        '×' => ["times"],
        '÷' => ["divided", "by"],
        '≥' or '≧' => ["greater", "than", "or", "equal", "to"],
        '≤' or '≦' => ["less", "than", "or", "equal", "to"],
        '≈' or '≒' => ["about"],
        '≠' => ["not", "equal", "to"],
        _ => null,
    };

    private static string One(Unit unit) => unit.English.Replace("~", "", StringComparison.Ordinal);

    private static string Fraction(int n, int d)
    {
        var words = new List<string>();
        // «a half», not «one half»: after another word that is easily heard as one and a half.
        if (n == 1)
            words.Add("a");
        else
            NumberWords.AppendCardinal(n, words);
        if (d == 2)
        {
            words.Add(n == 1 ? "half" : "halves");
        }
        else if (d == 4)
        {
            words.Add(n == 1 ? "quarter" : "quarters");
        }
        else
        {
            var denominator = new List<string>();
            NumberWords.AppendCardinal(d, denominator);
            NumberWords.MakeOrdinal(denominator);
            words.Add(string.Join(' ', denominator) + (n == 1 ? "" : "s"));
        }

        return string.Join(' ', words).ToLower(CultureInfo.InvariantCulture);
    }
}
