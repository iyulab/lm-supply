using AwesomeAssertions;
using LMSupply.Synthesizer.Core;
using LMSupply.Synthesizer.Core.English;
using LMSupply.Synthesizer.Core.Korean;
using LMSupply.Synthesizer.Models;

namespace LMSupply.Synthesizer.Tests;

/// <summary>
/// Units, fractions, ranges and signs are said in words by both readers, and what a reader has no words for is reported
/// instead of being dropped in silence.
/// </summary>
public class WrittenSymbolsTests
{
    private static string Korean(string text) =>
        string.Join(" | ", KoreanText.Read(text).Select(sentence =>
            string.Join(' ', sentence.Select(token => token.IsPause ? token.Pause.ToString() : string.Concat(token.Word!)))));

    private static string English(string text) =>
        string.Join(" | ", EnglishText.Read(text).Select(s => string.Join(" ", s.Select(spoken => spoken.Text))));

    [Theory]
    // Units: μ in both its code points, one-character units, a space or none, a Hangul ending right after.
    [InlineData("100 μg", "백 마이크로그램")]
    [InlineData("100 µg", "백 마이크로그램")]
    [InlineData("100㎍을", "백마이크로그램을")]
    [InlineData("100 g", "백 그램")]
    [InlineData("5㎎, 3㎖", "오밀리그램 , 삼밀리리터")]
    [InlineData("10㎡", "십제곱미터")]
    [InlineData("37.5℃", "삼십칠점오도")]
    [InlineData("10 mg/kg/일", "십 밀리그램 퍼 킬로그램 퍼 일")]
    [InlineData("60 km/h", "육십 킬로미터 퍼 시간")]
    [InlineData("5G 3M", "오지 삼엠")]
    // Fractions, but not codes, dates or ratios.
    [InlineData("1/2정", "이분의 일정")]
    [InlineData("½정", "이분의 일정")]
    [InlineData("1⅓정", "일과 삼분의 일정")]
    [InlineData("1 1/2정", "일과 이분의 일정")]
    [InlineData("CYP3A4/5", "씨와이피삼에이사 슬래시 오")]
    [InlineData("120/80", "백이십 슬래시 팔십")]
    // Ranges and approximations.
    [InlineData("1~2회", "일에서 이회")]
    [InlineData("1 ～ 2회", "일에서 이회")]
    [InlineData("10 mg ~ 20 mg", "십 밀리그램에서 이십 밀리그램")]
    [InlineData("1-2회", "일에서 이회")]
    [InlineData("1 -2회", "일에서 이회")]
    [InlineData("2020–2024", "이천이십에서 이천이십사")]
    [InlineData("101-203호", "백일 이백삼호")]
    [InlineData("3–5 사이", "삼에서 오 사이")]
    [InlineData("하루 ~5회", "하루 약 오회")]
    [InlineData("온도 -5도", "온도 마이너스오도")]
    [InlineData("010-1234-5678", "영일영 천이백삼십사 오천육백칠십팔")]
    [InlineData("그림 1-2에서", "그림 일 이에서")]
    // Comparisons go after the amount.
    [InlineData("≥18세인 환자", "십팔세 이상인 환자")]
    [InlineData("≤ 5 mg/kg", "오 밀리그램 퍼 킬로그램 이하")]
    [InlineData("p<0.05", "피영점영오 미만")]
    [InlineData(">10%", "십퍼센트 초과")]
    [InlineData("50±5", "오십플러스마이너스오")]
    // Currencies, full-width and circled figures, Greek letters, powers.
    [InlineData("₩5,000", "오천원")]
    [InlineData("$5", "오달러")]
    [InlineData("１２３％", "백이십삼퍼센트")]
    [InlineData("①검사", "일 검사")]
    [InlineData("제Ⅱ상", "제이상")]
    [InlineData("TNFα", "티엔에프알파")]
    [InlineData("10⁻³", "십의 마이너스삼승")]
    [InlineData("10²", "십제곱")]
    public void Korean_SaysTheSymbol(string text, string read) => Korean(text).Should().Be(read);

    [Theory]
    [InlineData("Take 100 μg.", "take one hundred micrograms .")]
    [InlineData("Take 100㎍.", "take one hundred micrograms .")]
    [InlineData("1 mg or 2.5 mL", "one milligram or two point five milliliters")]
    [InlineData("10 mg/kg/day", "ten milligrams per kilogram per day")]
    [InlineData("It is 37.5 °C.", "it is thirty seven point five degrees celsius .")]
    [InlineData("a 5G phone", "a five g phone")]
    [InlineData("Take 1/2 tablet.", "take a half tablet .")]
    [InlineData("about ¾ cup, 1½ cups", "about three quarters cup , one and a half cups")]
    [InlineData("1/2 mg of it", "a half milligram of it")]
    [InlineData("on CYP3A4/5 it", "on cyp three a four slash five it")]
    [InlineData("open 24/7 here", "open twenty four seven here")]
    [InlineData("Take 1-2 tablets.", "take one to two tablets .")]
    [InlineData("5–10 mg daily", "five to ten milligrams daily")]
    [InlineData("from 2020-2024", "from twenty twenty to twenty twenty four")]
    [InlineData("call 555-1234 now", "call five hundred fifty five twelve thirty four now")]
    [InlineData("see Table 1-2 for it", "see table one two for it")]
    [InlineData("age ≥ 18", "age greater than or equal to eighteen")]
    [InlineData("p < 0.05", "p less than zero point zero five")]
    [InlineData("it costs €5 million", "it costs five million euros")]
    [InlineData("IFNγ rose", "ifn gamma rose")]
    [InlineData("about 10⁶ cells", "about ten to the power of six cells")]
    [InlineData("TAKE 1/2 TABLET OF IT", "take a half tablet of it")]
    public void English_SaysTheSymbol(string text, string read) => English(text).Should().Be(read);

    [Fact]
    public void AVeryLongRowOfDigitsOrSigns_IsReadInTime()
    {
        foreach (var text in new[] { new string('1', 200_000), string.Concat(Enumerable.Repeat("1~", 100_000)), string.Concat(Enumerable.Repeat("1/2 ", 50_000)), string.Concat(Enumerable.Repeat("1-", 100_000)) })
        {
            var clock = System.Diagnostics.Stopwatch.StartNew();
            KoreanSymbols.Expand(text);
            EnglishSymbols.Expand(text);
            clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(20), "the time grows with the length, not its square");
        }
    }

    private static string Unread(string text, bool korean)
    {
        var unread = new UnreadCharacters();
        if (korean)
            KoreanText.Read(text, unread);
        else
            EnglishText.Read(text, unread);
        return string.Join("|", unread.Sentences);
    }

    [Theory]
    [InlineData("이건 漢字예요 😀.", "漢字😀")]
    [InlineData("가. 漢字. 나.", "|漢字")]
    [InlineData("가. 漢字.", "漢字")]
    [InlineData("漢字와 漢文", "漢字文")]
    // Nobody reads these aloud.
    [InlineData("「인용」 (괄호) ‘따옴표’ — “말” · 그리고/또는 끝-", "")]
    [InlineData("100㎍ ½정 1~2회 ≥5% 37℃ café", "")]
    [InlineData("값 ＃ #", "＃#")]
    public void Korean_ReportsWhatItLeavesOut(string text, string unread) => Unread(text, korean: true).Should().Be(unread);

    [Theory]
    [InlineData("Hello 안녕 😀.", "안녕😀")]
    [InlineData("One. Two →. Three.", "|→|")]
    [InlineData("“Quoted” (bracketed) — it’s and/or well-known…", "")]
    [InlineData("100 μg, ½, 1-2 tablets, ≥ 5, café, a & b", "")]
    public void English_ReportsWhatItLeavesOut(string text, string unread) => Unread(text, korean: false).Should().Be(unread);

    [Theory]
    [InlineData("korean")]
    [InlineData("default")]
    public void APhonemizer_ReportsPerSentence(string alias)
    {
        var info = SynthesizerModels.All.Single(m => m.AliasName == alias);
        var phonemizer = (ITextReader)OnnxSynthesizerModel.ResolvePhonemizer(callers: null, VoiceFixture.Catalog(info), alias);

        var read = phonemizer.Read(alias == "korean" ? "하나 あ. 둘." : "One あ. Two.");

        read.Sentences.Should().HaveCount(2);
        read.Unread.Should().Equal("あ", "");
    }
}
