using System.Text.RegularExpressions;

namespace LMSupply.Synthesizer.Core.Korean;

/// <summary>
/// Writes out in Hangul the symbols Korean says in words, and in the order it says them: <c>1/2정</c> is 2분의 1정,
/// <c>≥18세</c> is 18세 이상, <c>$5</c> is 5달러. Figures stay figures; the reader says them.
/// </summary>
internal static partial class KoreanSymbols
{
    private const string Counters = "개월|시간|세|년|개|회|일|분|초|점|명|정|주|원|도|배|번|건";

    private static readonly Regex Comparison = new(
        $@"(?<sign>>=|<=|[≥≧≤≦<>])\ ?(?<amount>-?{WrittenSymbols.Number}(?:[/⁄][0-9]+)?(?:{Counters}|\ ?%|\ ?(?:°[CF]|[A-Za-zμℓ]+[²³]?)(?:/[A-Za-zμℓ]+[²³]?)*(?![A-Za-z0-9]))?)",
        RegexOptions.CultureInvariant);

    private static readonly Regex Currency = new(
        $@"(?<sign>[$€£₩￦])\ ?(?<amount>{WrittenSymbols.Number}[천만억조]*)", RegexOptions.CultureInvariant);

    [GeneratedRegex(@"(?<![0-9.,/\-])(?:10|0?6)월", RegexOptions.CultureInvariant)]
    private static partial Regex JuneOrOctober { get; }

    public static string Expand(string text)
    {
        text = WrittenSymbols.Fold(text);
        // The two months whose numeral loses its final consonant.
        text = JuneOrOctober.Replace(text, m => m.Value.StartsWith("10", StringComparison.Ordinal) ? "시월" : "유월");
        text = Comparison.Replace(text, m => m.Groups["amount"].Value + m.Groups["sign"].Value switch
        {
            ">" => " 초과",
            "<" => " 미만",
            "≥" or "≧" or ">=" => " 이상",
            _ => " 이하",
        });
        text = Currency.Replace(text, m => m.Groups["amount"].Value + m.Groups["sign"].Value switch
        {
            "$" => "달러",
            "€" => "유로",
            "£" => "파운드",
            _ => "원",
        });
        text = WrittenSymbols.ReadRanges(text, "에서 ", "약");
        text = WrittenSymbols.UnitAfterNumber.Replace(text, m =>
            m.Groups["space"].Value + WrittenSymbols.NameUnits(m, unit => unit.Korean, unit => unit.Korean, "퍼"));
        text = WrittenSymbols.ReadFractions(text, (whole, n, d) => (whole is null ? "" : $"{whole}과 ") + $"{d}분의 {n}");
        text = WrittenSymbols.SlashBeforeNumber.Replace(text, " 슬래시 ");
        text = WrittenSymbols.Power.Replace(text, m => (WrittenSymbols.PowerOf(m), m.Groups["minus"].Length > 0) switch
        {
            (2, false) => "제곱",
            (3, false) => "세제곱",
            (var power, false) => $"의 {power}승",
            (var power, true) => $"의 -{power}승",
        });
        return WrittenSymbols.ReadGreekLetters(text, korean: true);
    }

    /// <summary>The word a symbol is said as wherever it stands, or null when it has none.</summary>
    public static string? Name(char symbol) => symbol switch
    {
        '%' => "퍼센트",
        '‰' => "퍼밀",
        '°' => "도",
        '+' => "플러스",
        '±' => "플러스마이너스",
        '×' => "곱하기",
        '÷' => "나누기",
        '=' => "이퀄",
        '≈' or '≒' => "약",
        '&' => "앤드",
        '@' => "앳",
        _ => null,
    };
}
